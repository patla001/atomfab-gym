"""Stress-test the planner: harder random mazes, stronger baselines and several training seeds.

    python robustness_study.py                 # full study, writes robustness.json and robustness.png
    python robustness_study.py --ppo-steps 0   # skip PPO (PPO needs: pip install "sb3-contrib>=2.4,<3")

Mazes are drawn at random from fixed seeds and none are dropped because of their results. Trials use the
fast simulator, which has the same outcome table as hybrid. A sample is repeated with JAX MD as a check.
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from itertools import permutations
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path

HERE = Path(__file__).resolve().parent
if not (HERE / "planning_agent.py").exists():  # The notebook writes this file when it runs
    cells = json.loads((HERE / "starter_optimized.ipynb").read_text(encoding="utf8"))["cells"]
    source = next("".join(c["source"]) for c in cells if c.get("id") == "agent-source")
    (HERE / "planning_agent.py").write_text(source.split("\n", 1)[1], encoding="utf8")

from atomfab_gym import FabricationEnv, RunSettings, StructureDesign, decode_action, silicon_sites
from atomfab_gym.agents.reference import ExposureAgent, baseline
from atomfab_gym.agents.tabular_agent import Agent
from atomfab_gym.environments.lattice import Lattice
from planning_agent import PlanningAgent, _fit, _Model

WEIGHT = dict(distance=1., completion=10., exposure=.15, action=.02, damage=5.)  # the submitted reward
# Training steps per learner, and base seeds for evaluation and tuning starts (far apart, so the starts differ).
TRAIN_STEPS, EVAL_SEED, TUNE_SEED = 1536, 777_000_000, 555_000_000
# The submitted task on a 4x3 sheet: 3 target sites, 1 locked site and 3 fragile sites.
RING = StructureDesign("Si-C ring", 4, 3, target=(15, 17, 29), protected=(16,), sensitive=(6, 14, 18))

# Tiers get harder in order. Except for ring, locked and fragile are counts of randomly placed sites.
# name: (description, settings, locked sites, fragile sites, sealed, nx, ny, target)
TIERS = {
    "ring": ("Submitted ring", RunSettings(4, 24, 36), 1, 3, False, 4, 3, RING.target),
    "walls": ("More walls", RunSettings(6, 24, 36), 10, 6, False, 4, 3, RING.target),
    "sealed": ("Sealed by fragile sites", RunSettings(6, 24, 36), 8, 10, True, 4, 3, RING.target),
    "tight": ("Sealed, tight budget", RunSettings(6, 14, 22), 8, 10, True, 4, 3, RING.target),
    "large": ("Larger sheet, 4 Si", RunSettings(6, 30, 45), 14, 12, False, 5, 4, None),
}


def shaped(t):
    """Per-step reward: progress toward the target, a completion bonus, and costs for exposure, actions and damage."""
    i, w = t.info, WEIGHT
    return (-w["distance"] * i["distance_delta"] + w["completion"] * i["success"] - w["exposure"] * i["step_exposure"]
            - w["action"] - w["damage"] * (i["event"] == "damage"))


# ---------------------------------------------------------------- mazes

def _component(neighbors, blocked, start):
    """Sites reachable from start without entering a blocked site."""
    seen, stack = {start}, [start]
    while stack:
        for j in map(int, neighbors[stack.pop()]):
            if j not in blocked and j not in seen:
                seen.add(j)
                stack.append(j)
    return seen


def make_maze(tier, number):
    """Redraw until the sheet is connected, starts exist and, for sealed tiers, every target sits behind fragile sites."""
    text, settings, locked, fragile, sealed, nx, ny, target = TIERS[tier]
    if tier == "ring":
        return RING, settings
    lattice = Lattice(nx, ny)
    neighbors, sites = lattice.neighbors, len(lattice.ids)
    if target is None:  # the same ring motif plus one silicon on the next ring
        target = (22, 37, 39, 53)
    family = "sealed" if tier == "tight" else tier  # tight reuses the sealed mazes with less budget
    rng = np.random.default_rng([list(TIERS).index(family), number, 2026])
    free = [i for i in range(sites) if i not in target]
    # Rejection sampling: draw fragile and locked sites until the maze passes every check below.
    for _ in range(200_000):
        if sealed:
            # Fragile gates first: the outside neighbors of the ring, then random extras.
            gates = sorted({int(j) for i in target for j in neighbors[i]} - set(target))
            keep = [g for g in gates if rng.random() < .8]
            rest = [i for i in free if i not in keep]
            # If more gates survive than the fragile count allows, keep only the first ones.
            sensitive = keep + list(rng.choice(rest, fragile - len(keep), replace=False)) if len(keep) <= fragile else keep[:fragile]
        else:
            sensitive = list(rng.choice(free, fragile, replace=False))
        protected = list(rng.choice([i for i in free if i not in sensitive], locked, replace=False))
        walls = set(map(int, protected))
        # Locked sites must not cut the sheet: every other site must be reachable from the target.
        if len(_component(neighbors, walls, target[0])) != sites - locked:
            continue
        # Sealed tiers: with fragile sites also counted as walls, each target site may reach at most 3 sites.
        if sealed and any(len(_component(neighbors, walls | set(map(int, sensitive)), t)) > 3 for t in target):
            continue
        design = StructureDesign(f"{tier}-{number}", nx, ny, target=target, protected=protected, sensitive=sensitive)
        # Reject the maze if any of five resets fails, for example when no valid start can be placed.
        try:
            with FabricationEnv(design, settings) as env:
                for seed in range(5):
                    env.reset(seed=seed)
        except ValueError:
            continue
        return design, settings
    raise RuntimeError(f"No maze found for {tier}-{number}")


# ---------------------------------------------------------------- baselines

class GraphPlanner:
    """The supplied graph planner, vectorized over layouts, with adjustable risk weights.

    overhead, damage and stray are the constants in exposure_cost(). The supplied values are .7, 22 and 2.
    """

    def __init__(self, obs, overhead=.7, damage=22., stray=2.):
        """Precompute travel costs from every site to every target site on the open graph."""
        self.neighbors = np.asarray(obs["neighbors"])
        self.rates = obs["site_rates"].astype(float)
        self.open = ~obs["protected"].astype(bool)
        target = np.flatnonzero(obs["target_si"][0])
        # site_rates[site, units-1, outcome] with outcomes swap, stray, damage, miss.
        # unit_cost[site, units-1]: exposure units plus overhead, plus risk terms for damage and stray swaps.
        self.unit_cost = np.arange(1, 4) + overhead + damage * self.rates[..., 2] + stray * self.rates[..., 1]
        # Cost to enter a site: lowest cost per successful swap over the three exposure levels.
        entry = (self.unit_cost / np.maximum(self.rates[..., 0], 1e-6)).min(axis=1)
        # Directed graph over pairs of open neighboring sites; costs[site, j] is the shortest path to target site j.
        origin = np.repeat(np.arange(len(self.neighbors)), 3)
        dest = self.neighbors.ravel()
        ok = self.open[origin] & self.open[dest]
        graph = csr_matrix((entry[dest[ok]], (origin[ok], dest[ok])), shape=(len(self.neighbors),) * 2)
        self.costs = shortest_path(graph)[:, target]
        self.perms = np.array(list(permutations(range(len(target)))))

    def _matching(self, layouts):
        """Lowest total cost from each layout to the target, over every assignment of silicons to target sites."""
        k = layouts.shape[-1]
        return sum(self.costs[layouts[..., i, None], self.perms[:, i]] for i in range(k)).min(axis=-1)

    def scores(self, layouts):
        """Score of every (layout, silicon, neighbor, units) command, -inf when illegal."""
        n, k = layouts.shape
        # dest[layout, silicon, neighbor]: the site each swap would move the silicon to.
        dest = self.neighbors[layouts]
        # A swap is legal if the destination is open and holds no other silicon.
        legal = self.open[dest] & ~(dest[..., None] == layouts[:, None, None]).any(axis=-1)
        # moved: the layout after each swap. gain: the drop in matching cost.
        moved = np.broadcast_to(layouts[:, None, None], (n, k, 3, k)).copy()
        for i in range(k):
            moved[:, i, :, i] = dest[:, i]
        with np.errstate(invalid="ignore"):
            gain = np.where(legal, self._matching(layouts)[:, None, None] - self._matching(moved), 0.)
        # mean: average gain of the other legal swaps, which is what a stray swap would give.
        others = legal.sum(axis=2, keepdims=True) - legal
        mean = (gain.sum(axis=2, keepdims=True) - gain) / np.maximum(others, 1)
        # Expected gain per unit cost for each exposure level. Rounding plus a tiny gain term breaks ties.
        r = self.rates[dest]
        score = (r[..., 0] * gain[..., None] + r[..., 1] * mean[..., None]) / self.unit_cost[dest]
        score = np.round(score, 10) + 1e-12 * gain[..., None]
        return np.where(legal[..., None], score, -np.inf)

    def __call__(self, obs):
        """Return the best scoring command that the action mask allows."""
        s = self.scores(np.array([silicon_sites(obs)]))[0]
        s = np.where(obs["action_mask"].reshape(s.shape).astype(bool), s, -np.inf)
        return int(s.argmax())


def stationary(planner, layouts):
    """Commands in the planner's 9*silicon + 3*neighbor + units code, for 1, 2 and 3 affordable units."""
    s = planner.scores(layouts)
    out = []
    # Row cap-1 holds the best command using at most cap units, for when less exposure is left.
    for cap in (1, 2, 3):
        s1 = np.where(np.arange(3) < cap, s, -np.inf)
        out.append(s1.reshape(len(s), -1).argmax(axis=1))
    return np.stack(out)


class TablePolicy:
    """Look up commands stored for sorted layouts, as PlanningAgent does."""

    def __init__(self, index, table, fallback):
        """Store the layout index, the command table and a policy to use when the table has no answer."""
        self.index, self.table, self.fallback = index, table, fallback

    def __call__(self, obs):
        """Return the stored command for this layout, or the fallback's command if none applies."""
        sites = silicon_sites(obs)
        ordered = tuple(sorted(sites))
        row = self.index.get(ordered)
        actions, exposure = map(int, obs["budget"])
        if row is not None:
            # 2-D tables are indexed by affordable units (1 to 3); 3-D tables by actions and exposure left.
            code = int(self.table[min(exposure, 3) - 1, row] if self.table.ndim == 2 else self.table[actions, exposure, row])
            # Codes refer to positions in the sorted layout, so map them back to the environment's silicon order.
            position, direction, units = code // 9, code % 9 // 3, code % 3
            command = 9 * sites.index(ordered[position]) + 3 * direction + units
            if obs["action_mask"][command]:
                return command
        return self.fallback(obs)


class Kernel:
    """Exact completion probabilities under the published outcome table, for planning and tuning baselines.

    strict=True changes the rule: a stray swap onto a fragile site is damaged as often as an aimed swap there.
    """

    def __init__(self, model, strict=False):
        """Build outcome arrays indexed by (layout, silicon, neighbor, units) from the layout model."""
        self.n, self.k = model.states.shape
        self.horizon, self.budget = model.horizon, model.budget
        self.legal = model.next >= 0
        self.succ = np.where(self.legal, model.next, self.n)
        # p[layout, silicon, neighbor, units, outcome]. Damage is not stored: it ends the trial as a failure.
        p = model.rates[model.dest]
        hit, slip, _, miss = (p[..., i] for i in range(4))
        # A stray swap goes to one of the other legal neighbors. With none, it is counted as a miss.
        others = self.legal.sum(axis=2, keepdims=True) - self.legal
        alone = (others == 0)[..., None]
        self.hit, self.slip, self.miss = hit, slip * ~alone, miss + slip * alone
        self.share = np.where(others > 0, 1 / np.maximum(others, 1), 0.)
        # survive: chance that a stray swap onto the site is undamaged. Always 1 under the simulator's rule.
        self.survive = survival(model.rates)[model.dest] if strict else np.ones_like(hit)

    def evaluate(self, table):
        """Completion probability of a stationary table from every layout with the full budget."""
        n, rows = self.n, np.arange(self.n)
        picks = []
        # For each budget cap, gather the chosen command's next layouts and outcome probabilities.
        for cap in range(3):
            i, d, u = table[cap] // 9, table[cap] % 9 // 3, table[cap] % 3
            others = [(d + o) % 3 for o in (1, 2)]
            stray = [(self.succ[rows, i, o], self.slip[rows, i, d, u] * self.share[rows, i, d]
                      * self.legal[rows, i, o] * self.survive[rows, i, o, u]) for o in others]
            picks.append((u + 1, self.succ[rows, i, d], self.hit[rows, i, d, u] * self.legal[rows, i, d],
                          self.miss[rows, i, d, u], stray))
        # value[exposure left, layout]: completion chance. Layout 0 is the target (1); column n is outside the plan (0).
        value = np.zeros((self.budget + 1, n + 1))
        value[:, 0] = 1
        # Backward induction, one action at a time.
        for _ in range(self.horizon):
            new = np.zeros_like(value)
            for cap, (spend, succ, hit, miss, stray) in enumerate(picks, 1):
                # The cap 1 and 2 tables serve exposure 1 and 2; the cap 3 table serves every level from 3 up.
                levels = np.arange(3, self.budget + 1) if cap == 3 else np.array([cap])
                left = levels[:, None] - spend
                new[levels, :n] = (hit * value[left, succ] + miss * value[left, rows]
                                   + sum(p * value[left, s] for s, p in stray))
            new[:, 0] = 1
            value = new
        return value[self.budget, :n]

    def improve(self, table=None):
        """One exact lookahead step over a stationary table, or the optimal completion plan when table is None."""
        import jax
        import jax.numpy as jnp
        n, size = self.n, 9 * self.k
        # Store commands in the smallest integer type that fits the 9*k command codes.
        dtype = jnp.uint8 if size <= 256 else jnp.uint16

        @jax.jit
        def backup(value, data, base):
            """One backward step over every exposure level; returns new values and the best command per layout."""
            hit, slip, miss, share, legal, succ, survive = data

            def one(e):
                """Value of every command with e exposure units left, and the best command for each layout."""
                q = []
                for u in range(3):
                    v = value[jnp.maximum(e - u - 1, 0)]
                    land = jnp.where(legal, v[succ], 0.)
                    risky = land * survive[..., u]
                    astray = (risky.sum(axis=2, keepdims=True) - risky) * share
                    out = hit[..., u] * land + slip[..., u] * astray + miss[..., u] * v[:n, None, None]
                    q.append(jnp.where(legal & (e > u), out, -jnp.inf))
                q = jnp.stack(q, axis=-1).reshape(n, -1)
                best = jnp.argmax(jnp.round(q, 9), axis=1)
                # With a base table, follow its command (one lookahead step); without one, take the best (optimal plan).
                pick = best if base is None else base[jnp.clip(e, 1, 3) - 1]
                v = jnp.take_along_axis(q, pick[:, None], axis=1)[:, 0]
                # Illegal picks give -inf, which becomes 0. The target layout (row 0) is always worth 1.
                v = jnp.where(jnp.isfinite(v), v, 0.).at[0].set(1.)
                return jnp.append(v, 0.), best.astype(dtype)

            return jax.lax.map(one, jnp.arange(self.budget + 1), batch_size=8)

        data = tuple(map(jnp.asarray, (self.hit, self.slip, self.miss, self.share, self.legal, self.succ, self.survive)))
        base = None if table is None else jnp.asarray(table)
        value = jnp.zeros((self.budget + 1, n + 1)).at[:, 0].set(1.)
        # tables[actions left, exposure left, layout]: best command code.
        tables = [np.zeros((self.budget + 1, n), dtype)]
        for _ in range(self.horizon):
            value, best = backup(value, data, base)
            tables.append(np.asarray(best))
        return np.stack(tables), np.asarray(value[self.budget, :n])


def survival(rates):
    """Chance that a swap into each site is undamaged, given that it swaps or damages. Ordinary sites count as safe."""
    out = rates[..., 0] / (rates[..., 0] + rates[..., 2])
    # Fragile sites are those whose one-unit damage rate is above 0.1.
    return np.where(rates[:, :1, 2] > .1, out, 1.)


def tune_graph_planner(obs, model, kernel, rows):
    """Choose the risk weights with the best exact completion on tuning starts."""
    best = None
    # Grid search over the damage and stray weights. The score is the mean exact completion chance.
    for damage in (10., 22., 45., 90., 180.):
        for stray in (-2., 0., 2., 6.):
            planner = GraphPlanner(obs, damage=damage, stray=stray)
            table = stationary(planner, model.states)
            score = kernel.evaluate(table)[rows].mean()
            if best is None or score > best[0] + 1e-12:
                best = score, planner, table, dict(damage=damage, stray=stray)
    return best


# ---------------------------------------------------------------- trials

def play(design, settings, policy, trials, *, strict=False, backend="fast", seed=EVAL_SEED):
    """Paired trials: the same trial number gives every controller the same start and random stream."""
    out = []
    with FabricationEnv(design, settings, backend=backend) as env:
        for trial in range(trials):
            obs, _ = env.reset(seed=seed + trial)
            start, events = silicon_sites(obs), []
            # Strict rule only: a stray swap onto a site is damaged with probability 1 - survival.
            risk = survival(obs["site_rates"].astype(float)) if strict else None
            # A separate random stream, so the strict rule does not change the simulator's own draws.
            draw = np.random.default_rng([seed + trial, 9])
            while True:
                action = policy(obs)
                obs, _, done, cut, info = env.step(action)
                event, landed = info["event"], info["actual_site"]
                roll = draw.random()
                if strict and event == "unintended" and roll > risk[landed, decode_action(action)[2] - 1]:
                    event, done = "damage", True
                events.append([int(action), event, None if landed is None else int(landed)])
                if done or cut:
                    break
            # Damage added by the strict rule counts as failure even if the target was reached.
            success = bool(info["success"]) and event != "damage"
            out.append(dict(start=list(map(int, start)), success=success, damaged=event == "damage",
                            exposure=int(settings.exposure - obs["budget"][1]), actions=len(events), events=events))
    return out


def slim(trials):
    """Keep only the per-trial numbers (success, damaged, exposure, actions) for the JSON report."""
    return {k: [int(t[k]) for t in trials] for k in ("success", "damaged", "exposure", "actions")}


def environment(tier, number, reward=None, backend="fast"):
    """Open a FabricationEnv on the given maze, with an optional reward function and backend."""
    design, settings = make_maze(tier, number)
    return FabricationEnv(design, settings, reward_fn=reward, backend=backend)


def run_maze(tier, number, trials):
    """Every controller on one maze."""
    began = perf_counter()
    design, settings = make_maze(tier, number)
    # Train the submitted planner with the shaped reward.
    with environment(tier, number, shaped) as env:
        mine = PlanningAgent.train(env, steps=TRAIN_STEPS, seed=17 + number)
    with environment(tier, number) as env:
        obs, _ = env.reset(seed=0)
        # 100 tuning starts, drawn from seeds separate from the evaluation trials.
        starts = [tuple(sorted(silicon_sites(env.reset(seed=TUNE_SEED + i)[0]))) for i in range(100)]
    # Exact layout model for the baselines. It must list layouts in the same order as the planner's.
    model = _Model(obs, 20_000, None)
    index = mine.index
    assert np.array_equal(model.states, mine.states)
    rows = [index[s] for s in starts]
    supplied = baseline("planner")
    policies, strict = {}, {}
    details = dict(layouts=len(model.states), every_layout=model.complete, weights=mine.weights.tolist())
    # 'blind' baseline: the planner's full-budget commands, capped to the exposure left, ignoring the rest.
    full = mine.table[settings.actions, settings.exposure]
    capped = np.stack([np.where(full % 3 < cap, full, full - full % 3 + cap - 1) for cap in (1, 2, 3)])
    # For each damage rule: tune the graph planner, add one lookahead step, and solve the best completion plan.
    for rule in (False, True):
        kernel = Kernel(model, strict=rule)
        score, tuned, table, chosen = tune_graph_planner(obs, model, kernel, rows)
        ahead, _ = kernel.improve(table)
        best, value = kernel.improve()
        found = dict(tuned=TablePolicy(index, table, tuned), lookahead=TablePolicy(index, ahead, tuned),
                     completion=TablePolicy(index, best, mine.fallback))
        details["strict" if rule else "normal"] = dict(chosen=chosen, predicted_tuned=float(score),
                                                       predicted_completion=float(value[rows].mean()))
        (strict if rule else policies).update(found)
    # Controllers for the simulator's rule. The strict rule also runs the planner and the supplied graph planner.
    policies = dict(mine=mine, **policies, blind=TablePolicy(index, capped, tuned), graph=supplied,
                    dose_aware=baseline("dose_aware"))
    strict.update(mine=mine, graph=supplied)
    results = {}
    # Same paired trials for every controller. For the planner, also count entries onto fragile sites.
    for name, policy in policies.items():
        runs = play(design, settings, policy, trials)
        results[name] = slim(runs)
        if name == "mine":
            fragile = set(design.sensitive)
            entries = [e for t in runs for e in t["events"] if e[1] in ("exchange", "unintended") and e[2] in fragile]
            details["fragile_entries"] = dict(total=len(entries), stray=sum(e[1] == "unintended" for e in entries))
    # Repeat with the stricter damage rule.
    rules = {name: slim(play(design, settings, policy, trials, strict=True)) for name, policy in strict.items()}
    return dict(tier=tier, maze=number, design=dict(target=design.target, protected=design.protected, sensitive=design.sensitive),
                details=details, results=results, strict=rules, seconds=perf_counter() - began)


# Reward functions to compare. Weights follow planning_agent.FEATURES: distance change, occupancy, geometry,
# completion, exposure, action, damage.
REWARDS = {
    "submitted": ("Submitted reward", (-1, 0, 0, 10, -.15, -.02, -5)),
    "completion": ("Completion only", (0, 0, 0, 1, 0, 0, 0)),
    "no_distance": ("No distance shaping", (0, 0, 0, 10, -.15, -.02, -5)),
    "no_damage": ("No damage penalty", (-1, 0, 0, 10, -.15, -.02, 0)),
    "damage_heavy": ("Damage penalty ×4", (-1, 0, 0, 10, -.15, -.02, -20)),
    "thrifty": ("Exposure penalty ×3", (-1, 0, 0, 10, -.45, -.02, -5)),
    "very_thrifty": ("Exposure penalty ×7", (-1, 0, 0, 10, -1.05, -.02, -5)),
    "progress": ("Progress only, no bonus", (-1, 0, 0, 0, -.15, -.02, -5)),
}


def run_rewards(tier, number, trials):
    """Plan for each reward on the same maze and trials. Only the reward differs."""
    design, settings = make_maze(tier, number)
    with environment(tier, number) as env:
        obs, _ = env.reset(seed=0)
    model = _Model(obs, 20_000, None)
    # Solve a plan directly for each weight vector; no training is involved.
    out = {name: slim(play(design, settings, model.solve(np.array(weights, float)), trials))
           for name, (_, weights) in REWARDS.items()}
    return dict(tier=tier, maze=number, results=out)


def train_learned_model(env, steps, seed):
    """Model-based RL without the published probabilities.

    Counts outcomes for fragile and ordinary sites at each exposure, fits the reward, then plans with both
    estimates. It is told which sites are fragile and how swaps move atoms, but not how likely each outcome is.
    """
    rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed)
    model = _Model(obs, 20_000, None)
    # fragile[site] is 1 for fragile sites. counts[fragile, units-1, outcome] are outcome counts.
    fragile = (obs["site_rates"][:, 0, 2] > .1).astype(int)
    counts = np.full((2, 3, 4), .5)  # weak prior: swap, stray, damage, miss
    order = {"exchange": 0, "unintended": 1, "damage": 2, "miss": 3}
    rows, rewards, agent, greedy = [], [], None, baseline("greedy")

    def plan():
        """Plan with the current outcome estimates and a reward fitted to the steps so far."""
        model.rates = (counts / counts.sum(axis=2, keepdims=True))[fragile]
        fitted = model.solve(_fit(rows, rewards)[0])
        fitted.fallback = greedy  # the usual fallback reads the published probabilities
        return fitted

    # Explore at random half the time until the midpoint plan exists, then 10% of the time.
    for step in range(steps):
        if step == steps // 2:
            agent = plan()
        legal = np.flatnonzero(obs["action_mask"])
        explore = rng.random() < (.5 if agent is None else .1)
        action = int(rng.choice(legal)) if explore else (agent or greedy)(obs)
        slot, direction, units = decode_action(action)
        # mask: which neighbors of the chosen silicon can take a swap.
        mask = obs["action_mask"].reshape(-1, 3, 3)[slot].any(axis=1)
        before = model.stats(silicon_sites(obs))
        obs, reward, done, cut, info = env.step(action)
        after = model.stats(silicon_sites(obs))
        if mask.sum() > 1:  # with no other open neighbor a stray swap shows up as a miss
            counts[fragile[info["requested_site"]], units - 1, order[info["event"]]] += 1
        # Features for the reward fit: layout stat changes, success, exposure, a constant and damage.
        rows.append([*(after[i] - before[i] for i in range(3)), info["success"], info["step_exposure"], 1.,
                     info["event"] == "damage"])
        rewards.append(reward)
        if done or cut:
            obs, _ = env.reset()
    return plan(), counts


class PPOPolicy:
    """Wrap a trained PPO model as a policy with masked, deterministic actions."""
    def __init__(self, model):
        """Keep the trained model."""
        self.model = model

    def __call__(self, obs):
        """Return the model's action for this observation, restricted to legal commands."""
        return int(self.model.predict(obs, action_masks=obs["action_mask"], deterministic=True)[0])


def run_seed(kind, tier, number, seed, steps, trials):
    """Train one learner with one seed, then run the shared evaluation trials."""
    began = perf_counter()
    design, settings = make_maze(tier, number)
    extra = {}
    with environment(tier, number, shaped) as env:
        # Every learner is trained on the same maze with the shaped reward.
        if kind == "mine":
            policy = PlanningAgent.train(env, steps=steps, seed=seed)
            extra = dict(weights=policy.weights.tolist(), plan=sha256(policy.table.tobytes()).hexdigest()[:16])
        elif kind == "learned":
            policy, counts = train_learned_model(env, steps, seed)
            extra = dict(rates=(counts / counts.sum(axis=2, keepdims=True)).round(3).tolist())
        elif kind == "exposure":
            policy = ExposureAgent.train(env, steps=steps, seed=seed)
        elif kind == "q_learner":
            policy = Agent.train(env, steps=steps, seed=seed, epsilon=.25, alpha=.2, gamma=.95)
        else:
            # Otherwise PPO. One torch thread per worker, so parallel jobs do not compete for cores.
            import torch
            from atomfab_gym.agents.reference import train_ppo
            torch.set_num_threads(1)
            policy = PPOPolicy(train_ppo(env, steps=steps, seed=seed, n_steps=512, gamma=.99, learning_rate=3e-4))
    return dict(kind=kind, tier=tier, maze=number, seed=seed, steps=steps, **extra,
                results=slim(play(design, settings, policy, trials)), seconds=perf_counter() - began)


def run_hybrid(tier, number, trials):
    """Repeat the same trials with JAX MD and compare every event."""
    design, settings = make_maze(tier, number)
    with environment(tier, number, shaped, "hybrid") as env:
        mine = PlanningAgent.train(env, steps=TRAIN_STEPS, seed=17 + number)
    out = {}
    for name, policy in (("mine", mine), ("graph", baseline("planner"))):
        fast, hybrid = (play(design, settings, policy, trials, backend=b) for b in ("fast", "hybrid"))
        # A trial is identical when its whole record (start, outcome, events) matches between backends.
        out[name] = dict(identical=sum(a == b for a, b in zip(fast, hybrid)), trials=trials,
                         success=sum(t["success"] for t in hybrid))
    return dict(tier=tier, maze=number, results=out)


# ---------------------------------------------------------------- analysis

# Display names for each controller in the tables and the figure.
NAMES = dict(mine="My planner", completion="My planner, completion-only", lookahead="Tuned graph planner + lookahead",
             tuned="Tuned graph planner", graph="Graph planner (supplied)", blind="My planner, ignoring the budget",
             dose_aware="Dose-aware")


def lead(rows, a, b, key="results", draws=4000):
    """Mean paired difference in completion (points) and a 95% interval that resamples mazes, then trials."""
    # d[maze, trial]: paired success difference in percentage points.
    d = np.array([np.subtract(r[key][a]["success"], r[key][b]["success"]) for r in rows]) * 100.
    rng = np.random.default_rng(0)
    # Two-level bootstrap: resample mazes, then trials within each chosen maze.
    pick = rng.integers(len(d), size=(draws, len(d)))
    trials = rng.integers(d.shape[1], size=(draws, len(d), d.shape[1]))
    boot = d[pick[..., None], trials].mean(axis=(1, 2))
    return d.mean(), *np.percentile(boot, [2.5, 97.5])


LABEL_AT = {"damage_heavy": (0, 14, "center")}  # figure label offsets: (dx, dy, alignment)


def pooled_lead(report, a, b, key, draws=4000):
    """Mean lead over every random maze. The tight tier reuses the sealed mazes, so those are resampled together."""
    groups = {}
    # Mean lead per maze and tier, grouped by the underlying maze.
    for r in report["mazes"]:
        if r["tier"] != "ring":
            maze = ("sealed" if r["tier"] == "tight" else r["tier"], r["maze"])
            groups.setdefault(maze, []).append(100 * np.mean(np.subtract(r[key][a]["success"], r[key][b]["success"])))
    values = list(groups.values())
    if not values:
        return (np.nan,) * 3
    rng = np.random.default_rng(0)
    # Bootstrap over maze groups, keeping each group's values together.
    boot = [np.concatenate([values[i] for i in rng.integers(len(values), size=len(values))]).mean() for _ in range(draws)]
    return np.concatenate(values).mean(), *np.percentile(boot, [2.5, 97.5])


def summarize(report):
    """Print the tables behind the figure."""
    # rate: mean of one per-trial field over every trial of the given rows, times 100.
    rate = lambda rows, name, key="results", field="success": 100 * np.mean([r[key][name][field] for r in rows])
    tiers = {t: [r for r in report["mazes"] if r["tier"] == t] for t in TIERS}
    tiers = {t: rows for t, rows in tiers.items() if rows}
    # Completion table, one column per tier.
    print("\nCompleted builds (%)")
    print(f"{'':34}" + "".join(f"{t:>9}" for t in tiers))
    for name, text in NAMES.items():
        print(f"{text:34}" + "".join(f"{rate(rows, name):9.1f}" for rows in tiers.values()))
    for field in ("damaged", "exposure"):
        print(f"\nMean {field}" + (" (%)" if field == "damaged" else " units"))
        for name in ("mine", "lookahead", "tuned", "graph"):
            scale = 1 if field == "damaged" else .01
            print(f"{NAMES[name]:34}" + "".join(f"{scale * rate(rows, name, field=field):9.1f}" for rows in tiers.values()))
    # Paired leads per tier, under both damage rules.
    for key, text, a in (("results", "My planner's lead", "mine"), ("results", "Completion-only planner's lead", "completion"),
                         ("strict", "Replanned completion-only lead when stray swaps onto fragile sites also cause damage", "completion")):
        print(f"\n{text}, points [95% interval]")
        for b in ("lookahead", "tuned", "graph"):
            print(f"  over {NAMES[b]:34}" + "  ".join("{}: {:+.1f} [{:+.1f}, {:+.1f}]".format(t, *lead(rows, a, b, key))
                                                          for t, rows in tiers.items()))
    print("\nAverage lead over all random mazes, points [95% interval, resampling mazes]")
    for key, name in (("results", "mine"), ("results", "completion"), ("strict", "mine"), ("strict", "completion")):
        print(f"  {NAMES[name]}" + (", stricter rule: " if key == "strict" else ": ") + "  ".join(
            "{} {:+.1f} [{:+.1f}, {:+.1f}]".format(b, *pooled_lead(report, name, b, key)) for b in ("lookahead", "tuned", "graph")))
    print("\nMy planner's entries onto fragile sites that were stray:")
    for t, rows in tiers.items():
        n, stray = (sum(r["details"]["fragile_entries"][k] for r in rows) for k in ("total", "stray"))
        print(f"  {t}: {stray} of {n}")
    # Spread across training seeds. The plan count shows whether the seed changes the planner's table.
    print("\nTraining seeds: completion (%) per seed")
    for key in sorted({(s["kind"], s["tier"], s["steps"]) for s in report["seeds"]}):
        runs = sorted((s for s in report["seeds"] if (s["kind"], s["tier"], s["steps"]) == key), key=lambda s: s["seed"])
        plans = f" · {len({s['plan'] for s in runs})} distinct plan(s)" if "plan" in runs[0] else ""
        print(" ", *key, [round(100 * np.mean(s["results"]["success"])) for s in runs], plans)
    # Reward comparison table.
    if report.get("rewards"):
        print("\nReward functions: completed % · damaged % · mean exposure")
        groups = {t: [r for r in report["rewards"] if r["tier"] == t] for t in TIERS}
        groups = {t: rows for t, rows in groups.items() if rows}
        print(f"{'':26}" + "".join(f"{t + f' ({len(rows)})':>24}" for t, rows in groups.items()))
        for name, (text, _) in REWARDS.items():
            cells = (f"{rate(rows, name):.1f} · {rate(rows, name, field='damaged'):.1f} · {rate(rows, name, field='exposure') / 100:.1f}"
                     for rows in groups.values())
            print(f"{text:26}" + "".join(f"{c:>24}" for c in cells))
    for r in report["hybrid"]:
        print("JAX MD check", r["tier"], r["results"])
    if report["failed"]:
        print("FAILED JOBS", report["failed"])


def figure(report, path):
    """Draw the four-panel summary figure and save it as a PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blue, orange, violet, gray, ink, muted, grid = "#257de0", "#f47230", "#6a4ce2", "#bdbdbd", "#191919", "#666666", "#e6e6e6"
    tiers = {t: [r for r in report["mazes"] if r["tier"] == t] for t in TIERS}
    tiers = {t: rows for t, rows in tiers.items() if rows}
    y = np.arange(len(tiers))[::-1]
    labels = [f"{TIERS[t][0]}\n({len(rows)} maze{'s' * (len(rows) > 1)})" for t, rows in tiers.items()]
    with plt.rc_context({"axes.edgecolor": grid, "xtick.color": muted, "ytick.color": ink, "axes.labelcolor": muted,
                         "text.color": ink, "font.size": 9.5}):
        fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(14, 11), layout="constrained", height_ratios=(1.15, 1))
        fig.get_layout_engine().set(hspace=.06, wspace=.04)
        legend = dict(loc="lower left", bbox_to_anchor=(-.02, 1.0), frameon=False, fontsize=9, handletextpad=.3)
        # Panel a: completion per tier for each controller.
        shown = (("mine", blue, "o", 75), ("lookahead", violet, "^", 70), ("tuned", orange, "D", 48),
                 ("graph", muted, "s", 48), ("dose_aware", gray, "v", 55))
        for (name, color, marker, size), shift in zip(shown, (.28, .14, 0, -.14, -.28)):
            a.scatter([100 * np.mean([r["results"][name]["success"] for r in rows]) for rows in tiers.values()], y + shift,
                      color=color, marker=marker, s=size, linewidth=0, label=NAMES[name], zorder=3)
        a.set_yticks(y, labels)
        a.set(xlim=(0, 100), xlabel="Completed builds (%)", ylim=(-.5, len(y) - .5))
        a.set_title("Harder mazes", loc="left", weight="bold", pad=52)
        a.legend(ncols=2, **legend)

        # Panel b: the completion-only planner's lead over the tuned graph planner, under both damage rules.
        for key, color, shift, text in (("results", blue, .13, "Simulator's rule: damage depends on where you aim"),
                                        ("strict", orange, -.13, "Stricter rule: stray swaps onto fragile sites can also damage")):
            stats = np.array([lead(rows, "completion", "tuned", key) for rows in tiers.values()])
            b.hlines(y + shift, stats[:, 1], stats[:, 2], color=color, linewidth=2)
            b.scatter(stats[:, 0], y + shift, color=color, s=60, edgecolor="white", linewidth=1.2, label=text, zorder=3)
        b.axvline(0, color=muted, linewidth=1.5, dashes=(6, 4))
        b.set_yticks(y, labels)
        b.set(xlabel="My completion-only planner's lead (percentage points, 95% interval)", ylim=(-.5, len(y) - .5))
        b.set_title("Lead over the tuned graph planner", loc="left", weight="bold", pad=52)
        b.legend(**legend)

        # Panel c: completion per training seed for each learner, on the ring and on the first sealed maze.
        kinds = [("mine", "My planner"), ("learned", "My planner, learning\nthe probabilities"), ("exposure", "Learned exposure"), ("ppo", "PPO network"), ("q_learner", "Q learner")]
        kinds = [k for k in kinds if any(s["kind"] == k[0] for s in report["seeds"])]
        ky = np.arange(len(kinds))[::-1]
        for tier, color, shift, marker in (("ring", blue, .14, "o"), ("sealed", orange, -.14, "D")):
            for (kind, _), at in zip(kinds, ky):
                v = [100 * np.mean(s["results"]["success"]) for s in report["seeds"] if (s["kind"], s["tier"]) == (kind, tier)
                     and s["steps"] >= TRAIN_STEPS]
                c.scatter(v, np.full(len(v), at + shift), color=color, marker=marker, s=48, alpha=.65, linewidth=0,
                          label=f"{TIERS[tier][0]}" + (" (first maze)" if tier != "ring" else "") if at == ky[0] else None, zorder=3)
        c.set_yticks(ky, [k[1] for k in kinds])
        c.set(xlim=(-3, 100), xlabel="Completed builds (%), one mark per training seed", ylim=(-.5, len(ky) - .5))
        c.set_title("Training seeds", loc="left", weight="bold", pad=40)
        c.legend(**legend)

        # Panel d: completion against exposure for each reward function, averaged over mazes.
        rows = report.get("rewards", [])
        for name, (text, _) in REWARDS.items() if rows else ():
            x, v = (np.mean([r["results"][name][f] for r in rows]) for f in ("exposure", "success"))
            d.scatter(x, 100 * v, color=blue if name == "submitted" else muted, s=70, edgecolor="white", linewidth=1.2, zorder=3)
            dx, dy, side = LABEL_AT.get(name, (8, 0, "left"))
            d.annotate(text, (x, 100 * v), xytext=(dx, dy), textcoords="offset points", ha=side, va="center", fontsize=9,
                       weight="bold" if name == "submitted" else "normal")
        d.set(xlabel="Mean exposure per trial (units)", ylabel="Completed builds (%)")
        d.set_title(f"Reward functions, averaged over {len(rows)} mazes", loc="left", weight="bold", pad=40)
        d.margins(x=.22, y=.12)
        # Shared axis styling.
        for ax in (a, b, c, d):
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="both" if ax is d else "x", color=grid, linewidth=.8)
            ax.set_axisbelow(True)
            ax.tick_params(length=0)
        fig.savefig(path, dpi=170, facecolor="white")
        plt.close(fig)


def main():
    """Parse options, run every job in parallel, save results as they arrive, then print tables and draw the figure."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mazes", type=int, default=8, help="random mazes per tier (the large tier uses at most 6)")
    parser.add_argument("--trials", type=int, default=150, help="paired trials per controller and maze")
    parser.add_argument("--seeds", type=int, default=8, help="training seeds for each learner")
    parser.add_argument("--ppo-steps", type=int, default=100_000, help="0 skips PPO")
    parser.add_argument("--hybrid-trials", type=int, default=48)
    parser.add_argument("--workers", type=int, default=min(7, os.cpu_count() or 1))
    parser.add_argument("--out", type=Path, default=HERE / "robustness.json")
    parser.add_argument("--report-only", action="store_true", help="rebuild the tables and figure from --out")
    parser.add_argument("--resume", action="store_true", help="keep results already in --out (use the same --trials)")
    args = parser.parse_args()
    if args.report_only:
        report = json.loads(args.out.read_text(encoding="utf8"))
        summarize(report)
        figure(report, args.out.with_suffix(".png"))
        return

    # Build the job list. Each job is (function, *arguments).
    jobs = []
    if args.ppo_steps:  # longest jobs first
        jobs += [(run_seed, "ppo", tier, 0, seed, args.ppo_steps, args.trials)
                 for tier in ("ring", "sealed") for seed in range(1, min(args.seeds, 5) + 1)]
    jobs += [(run_maze, tier, m, args.trials) for tier in reversed(TIERS)
             for m in range(1 if tier == "ring" else min(args.mazes, 6) if tier == "large" else args.mazes)]
    jobs += [(run_hybrid, tier, 0, args.hybrid_trials) for tier in TIERS]
    jobs += [(run_seed, kind, tier, 0, seed, TRAIN_STEPS, args.trials)
             for kind in ("mine", "exposure", "q_learner") for tier in ("ring", "walls", "sealed") for seed in range(1, args.seeds + 1)]
    jobs += [(run_seed, "learned", tier, 0, seed, steps, args.trials)
             for steps in (TRAIN_STEPS, TRAIN_STEPS // 4) for tier in ("ring", "walls", "sealed") for seed in range(1, args.seeds + 1)]
    jobs += [(run_rewards, tier, m, args.trials)
             for tier in ("ring", "walls", "sealed") for m in range(1 if tier == "ring" else min(args.mazes, 4))]
    report = dict(settings={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                  mazes=[], seeds=[], hybrid=[], rewards=[], failed=[])
    # --resume: skip jobs whose results are already in --out.
    if args.resume and args.out.exists():
        saved = json.loads(args.out.read_text(encoding="utf8"))
        report.update({k: saved.get(k, []) for k in ("mazes", "seeds", "hybrid", "rewards")})
        done = {("run_maze", r["tier"], r["maze"]) for r in report["mazes"]}
        done |= {("run_hybrid", r["tier"], r["maze"]) for r in report["hybrid"]}
        done |= {("run_rewards", r["tier"], r["maze"]) for r in report["rewards"]}
        done |= {("run_seed", r["kind"], r["tier"], r["maze"], r["seed"], r["steps"]) for r in report["seeds"]}
        jobs = [j for j in jobs if (j[0].__name__, *j[1:-1]) not in done]
    # Which report list each job's result goes into.
    place = {run_maze: "mazes", run_seed: "seeds", run_hybrid: "hybrid", run_rewards: "rewards"}
    began = perf_counter()
    # 'spawn' starts clean worker processes. The report is saved after every job, so a stop loses little.
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        waiting = {pool.submit(*job): job for job in jobs}
        for count, future in enumerate(as_completed(waiting), 1):
            job = waiting[future]
            label = " ".join(map(str, (job[0].__name__, *job[1:])))
            try:
                report[place[job[0]]].append(future.result())
            except Exception as error:  # keep the other results, and report the gap
                report["failed"].append(dict(job=label, error=repr(error)))
                label += f" FAILED {error!r}"
            args.out.write_text(json.dumps(report, default=int), encoding="utf8")
            print(f"[{count}/{len(jobs)} · {perf_counter() - began:.0f} s] {label}", flush=True)
    # Sort so the output order does not depend on when jobs finished.
    for key in ("mazes", "hybrid", "rewards"):
        report[key].sort(key=lambda r: (list(TIERS).index(r["tier"]), r["maze"]))
    args.out.write_text(json.dumps(report, default=int), encoding="utf8")
    summarize(report)
    figure(report, args.out.with_suffix(".png"))


if __name__ == "__main__":
    main()
