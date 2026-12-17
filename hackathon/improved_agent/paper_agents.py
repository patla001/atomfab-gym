"""Ideas from published agents, tested against the RL agent in the same simulator.

    python paper_agents.py                 # every part, writes paper_agents.json (about an hour)
    python paper_agents.py --parts exact   # a few minutes
    python paper_agents.py --report-only   # print the saved results

path        Learns the odds, then takes the shortest path, in the spirit of Schwarzer et al. (arXiv:2311.17894).
            A stand-in, not a copy: their agent moved one real atom with no damage to plan around.
once        The RL agent in fabrication.zip: learns the odds, then plans. No learning after training.
continuing  The RL agent, but it keeps learning from every shot while it builds, as Chen et al. did
            (Nature Communications 13, 7499).
saver       The RL agent planning with a price of 0.02 completions per beam unit.

Completion is exact unless stated. The weaker and harsher beams are made up for this test.
"""
import argparse
import json
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from zipfile import ZipFile

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import gammaln

from improved_agent import ORDER, exact, ring_setup, study
from atomfab_gym import FabricationEnv, RunSettings, StructureDesign, decode_action, encode_action, silicon_sites
from atomfab_gym.agents.reference import baseline
import planning_agent
from planning_agent import PlanningAgent, _Model

HERE = Path(__file__).resolve().parent
jax.config.update("jax_enable_x64", True)
# The saved RL agent and the submitted reports. OLD holds its learned odds, axes (ordinary or fragile site,
# units - 1, outcome: swap, stray swap, damage, miss).
with ZipFile(HERE.parent / "fabrication.zip") as archive, tempfile.TemporaryDirectory() as folder:
    AGENT = PlanningAgent.load(archive.extract("learned-agent.npz", folder))
    REPORT, TRANSFER = (json.loads(archive.read(n)) for n in ("report.json", "transfer.json"))
OLD = np.array(AGENT.info["learned_rates"])

# True odds of the four test beams, same axes as OLD. BASE and OTHER are the simulator's two tables
# (OTHER has no stray swaps on ordinary sites); weaker and harsher are made up from BASE.
BASE = np.array([[[.38,.17,.008,.442],[.80,.085,.016,.099],[.92,.035,.035,.01]],[[.22,.19,.23,.36],[.47,.12,.32,.09],[.52,.05,.42,.01]]])
OTHER = np.array([[[.55,0,.01,.44],[.70,0,.025,.275],[.80,0,.06,.14]], BASE[1]])
def weaker(p, f=.6):
    """Swaps and stray swaps scaled by f; the rest becomes misses."""
    q = p.copy(); q[...,0] *= f; q[...,1] *= f; q[...,3] = 1-q[...,:3].sum(-1); return q
def harsher(p, f=2.):
    """Damage scaled by f, taken from swaps (at most 80% of the swap odds)."""
    q = p.copy(); extra = np.minimum(q[...,2]*(f-1), q[...,0]*.8); q[...,2] += extra; q[...,0] -= extra; return q
WORLDS = {"same beam": BASE, "other beam table": OTHER, "weaker beam (x0.6)": weaker(BASE), "harsher beam (damage x2)": harsher(BASE)}

def kernel(model, fragile, odds):
    """Transition kernel of every layout with the given odds. The model's own odds are put back afterwards."""
    keep = model.rates; model.rates = odds[fragile]; k = study.Kernel(model); model.rates = keep; return k

# Backward induction in JAX, compiled once per horizon and budget.
# value[exposure left, layout]: chance of finishing. Layout 0 is the target (value 1); the extra
# last layout n is where illegal moves lead (value 0). Arrays hit, slip, miss are (layout, silicon,
# direction, units); share, legal, succ are (layout, silicon, direction).
@partial(jax.jit, static_argnums=(1, 2))
def _solve(data, horizon, budget, price):
    """For each number of shots left, the best action and value for every (exposure left, layout)."""
    hit, slip, miss, share, legal, succ = data; n = hit.shape[0]
    def one(value, e):
        """Best action for every layout with e exposure units left, given the value one shot later."""
        q = []
        for u in range(3):
            # Value of each action with u + 1 units: swap, stray swap to one of the other legal directions
            # (split evenly by share), miss (layout unchanged), minus the price of the exposure used.
            v = value[jnp.maximum(e-u-1, 0)]; land = jnp.where(legal, v[succ], 0.)
            out = hit[..., u]*land + slip[..., u]*(land.sum(2, keepdims=True)-land)*share + miss[..., u]*v[:n, None, None] - price*(u+1)
            q.append(jnp.where(legal & (e > u), out, -jnp.inf))
        # Flatten to actions numbered silicon * 9 + direction * 3 + units. Rounding makes ties pick the lowest number.
        q = jnp.stack(q, -1).reshape(n, -1); best = jnp.argmax(jnp.round(q, 9), 1)
        v = jnp.take_along_axis(q, best[:, None], 1)[:, 0]; v = jnp.where(jnp.isfinite(v), v, 0.).at[0].set(1.)
        return jnp.append(v, 0.), best.astype(jnp.uint8)
    def step(value, _):
        """One more shot left: solve every exposure level, 8 at a time."""
        return jax.lax.map(partial(one, value), jnp.arange(budget+1), batch_size=8)
    start = jnp.zeros((budget+1, n+1)).at[:, 0].set(1.)
    return jax.lax.scan(step, start, None, length=horizon)
def solve(k, price=0.):
    """Best plan table[shots left, exposure left, layout], and each layout's value with full budgets."""
    # Row 0 (no shots left) is padding so that table[a] is the action with a shots left
    value, t = _solve(tuple(map(jnp.asarray, (k.hit, k.slip, k.miss, k.share, k.legal, k.succ))), k.horizon, k.budget, price)
    t = np.asarray(t); return np.concatenate((np.zeros_like(t[:1]), t)), np.asarray(value)[-1, :-1]

def exact_all(k, table):
    """Exact completion, beam used and shots fired from every layout under the true odds."""
    # Same backward pass as exact() in improved_agent.py, with V[quantity, exposure left, layout] and
    # quantity 0 = completion, 1 = beam units used, 2 = shots fired. No stray-swap damage term here.
    n, r = k.n, np.arange(k.n); V = np.zeros((3, k.budget+1, n+1)); V[0, :, 0] = 1; e = np.arange(k.budget+1)[:, None]
    for a in range(1, k.horizon+1):
        t = (table[a] if table.ndim == 3 else table[np.clip(e[:, 0], 1, 3)-1]).astype(int); i, d, u = t//9, t%9//3, t%3
        left = np.maximum(e-u-1, 0); ok = k.legal[r, i, d] & (e > u)
        new = k.hit[r,i,d,u]*V[:, left, k.succ[r,i,d]] + k.miss[r,i,d,u]*V[:, left, r]
        for o in (1, 2):
            x = (d+o)%3; new = new + k.slip[r,i,d,u]*k.share[r,i,d]*k.legal[r,i,x]*V[:, left, k.succ[r,i,x]]
        new = np.where(ok, new + np.stack((0*u, u+1, 0*u+1)), 0.)  # this shot adds u + 1 units and 1 shot
        V = np.pad(new, ((0,0),(0,0),(0,1))); V[0, :, 0] = 1; V[1:, :, 0] = 0
    return V[:, k.budget, :n]

class Learner:
    """Old odds until the evidence says otherwise. Each (site type, units) cell weighs 'unchanged' against 'changed'."""
    def __init__(self, old, change=.1, strength=4.):
        """old: saved odds. change: prior chance a cell changed. alpha: Dirichlet prior centered on the old odds."""
        self.old, self.counts = old, np.zeros((2, 3, 4)); self.alpha = strength*old + .25; self.prior = np.log(change/(1-change))
    def odds(self):
        """Current odds: per cell, a mix of the old odds and the updated estimate, weighted by the evidence."""
        # Bayesian test per cell. 'new': log likelihood of the counts if the odds changed (Dirichlet-multinomial).
        # 'same': log likelihood if they are still the old odds. w is the posterior chance of 'unchanged'.
        c, a = self.counts, self.alpha
        new = gammaln(a.sum(-1)) - gammaln((a+c).sum(-1)) + (gammaln(a+c)-gammaln(a)).sum(-1)
        same = (c*np.log(np.maximum(self.old, 1e-4))).sum(-1)
        w = 1/(1+np.exp(np.clip(self.prior+new-same, -50, 50)))[..., None]
        return w*self.old + (1-w)*(a+c)/(a+c).sum(-1, keepdims=True)

def build(k, fragile, dest, table, row, rng, learner=None):
    """Play one build with a plan. Returns (completed, damaged, beam, shots)."""
    a, e, shots = k.horizon, k.budget, 0
    # Shoot until out of shots or exposure. Damage ends the build; layout 0 means it is done.
    while a and e:
        t = int(table[a, e, row] if table.ndim == 3 else table[min(e, 3)-1, row]); i, d, u = t//9, t%9//3, t%3
        if not k.legal[row, i, d] or e <= u: break
        others = [x for x in range(3) if x != d and k.legal[row, i, x]]
        p = np.array([k.hit[row,i,d,u], k.slip[row,i,d,u], 0, k.miss[row,i,d,u]]); p[2] = max(0, 1-p.sum()); event = rng.choice(4, p=p/p.sum())
        # The learner only counts shots where a stray swap was possible
        if learner is not None and others: learner.counts[fragile[dest[row, i, d]], u, event] += 1
        a -= 1; e -= u+1; shots += 1
        if event == 2: return False, True, k.budget-e, shots
        if event == 0: row = k.succ[row, i, d]
        if event == 1: row = k.succ[row, i, rng.choice(others)]
        if row == 0: return True, False, k.budget-e, shots
    return False, False, k.budget-e, shots

def greedy_table(model, odds, fragile, units):
    """Shortest path: the swap that most reduces the distance to the target. Equal moves go to the better odds."""
    # far: distance to the target after each swap (layout[:, 0]). Odds of a clean swap only break ties.
    # Units are fixed; when fewer are affordable it uses what is left (rows 1, 2, 3 units).
    legal = model.next >= 0; far = np.append(model.layout[:, 0], 1e9)[np.where(legal, model.next, len(model.states))]
    score = np.where(legal, -far + .01*odds[fragile][model.dest][..., units-1, 0], -np.inf).reshape(len(model.states), -1)
    move = score.argmax(1); return np.stack([3*move + min(units, cap)-1 for cap in (1, 2, 3)])


CHECK = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96)   # replan before these builds if the odds moved
def learning_job(job):
    """Learning while building: 128 builds under one beam, replanning when the learned odds move by more than 0.01."""
    world, seed = job
    obs, model, rows, _ = ring_setup(); fragile = (model.rates[:,0,2] > .1).astype(int)
    true = kernel(model, fragile, WORLDS[world]); rng = np.random.default_rng([seed, 77]); learner = Learner(OLD)
    used = OLD.copy(); table, _ = solve(kernel(model, fragile, used))
    score = lambda t: float(exact_all(true, t)[0][rows].mean())
    # curve[b]: exact completion of the plan in use before build b
    curve, log, plans = {0: score(table)}, [], 1
    for b in range(128):
        if b in CHECK:
            now = learner.odds()
            if np.abs(now-used).max() > .01:
                used, plans = now, plans+1; table, _ = solve(kernel(model, fragile, used)); curve[b] = score(table)
            else: curve[b] = curve[max(curve)]
        log.append(build(true, fragile, model.dest, table, int(rng.choice(rows)), rng, learner))
    now = learner.odds(); table, _ = solve(kernel(model, fragile, now)); curve[128] = score(table)
    return dict(world=world, seed=seed, curve=curve, built=[bool(x[0]) for x in log], shots=sum(x[3] for x in log), plans=plans, odds=now.tolist())


# The training target, and the price per beam unit used by the "saver"
RING = dict(name="Si-C ring", nx=4, ny=3, target=(15,17,29), protected=(16,), sensitive=(6,14,18))
SAVER = .02
class Table:
    """A plan table used as a policy in the simulator."""
    # Store the plan and a lookup from sorted silicon sites to layout row
    def __init__(self, model, table): self.index = {tuple(map(int, s)): i for i, s in enumerate(model.states)}; self.table = table
    def __call__(self, obs):
        """Look up the action for this layout and budgets, and turn it into the simulator's action number."""
        sites = silicon_sites(obs); order = tuple(sorted(sites)); row = self.index[order]; a, e = map(int, obs["budget"])
        t = int(self.table[a, e, row] if self.table.ndim == 3 else self.table[min(e, 3)-1, row])
        return encode_action(sites.index(order[t//9]), t%9//3, t%3+1)
def play(env, policy, seed, learner=None, fragile=None):
    """One build in the simulator. Returns [completed, damaged, beam used, shots]. Feeds the learner if given."""
    obs, _ = env.reset(seed=seed); budget = int(obs["budget"][1]); shots = 0
    while True:
        action = policy(obs); slot, _, units = decode_action(action)
        several = obs["action_mask"].reshape(-1, 3, 3)[slot].any(axis=1).sum() > 1
        obs, _, done, cut, info = env.step(action); shots += 1
        if learner is not None and several: learner.counts[fragile[info["requested_site"]], units-1, ORDER[info["event"]]] += 1
        if done or cut: return [bool(info["success"]), info["event"] == "damage", budget-int(obs["budget"][1]), shots]
def hybrid_job(kind, name, where):
    """One agent in hybrid JAX MD, on the ring (128 starts) or on one of the six unseen sheets (64 starts)."""
    # Ring: the submitted report's seeds for the usual beam, fixed seeds for the other beam table
    if kind == "ring":
        design, settings = StructureDesign(**RING), RunSettings(4, 24, 36, where)
        seeds = [t["episode_seed"] for t in REPORT["runs"]["learned"]] if where == "fabrication" else [777000+t for t in range(128)]
    else:
        s = TRANSFER["sheets"][where]; design = StructureDesign(s["name"], *s["size"], target=s["target"], protected=s["protected"], sensitive=s["sensitive"])
        settings, seeds = RunSettings(**s["settings"]), [555000+t for t in range(64)]
    env = FabricationEnv(design, settings, backend="hybrid"); obs, _ = env.reset(seed=0); learner = fragile = None
    # Pick the policy. On the sheets the saved agent plans with reward weights w; the saver adds the beam price
    # SAVER. On the ring: shortest path ("path1" to "path3" units), the RL plan, or the saver.
    if name == "graph": policy = baseline("planner")
    elif kind == "sheet":
        w = np.zeros(7); w[3] = 1; w[4] = -SAVER if name == "saver" else 0
        policy = planning_agent._plan_with(_Model(obs, 20_000, None), obs, w, AGENT.info)
    else:
        model = _Model(obs, 20_000, None); fragile = (model.rates[:,0,2] > .1).astype(int); plan = lambda odds, price=0: Table(model, solve(kernel(model, fragile, odds), price)[0])
        if name.startswith("path"): policy = Table(model, greedy_table(model, OLD, fragile, int(name[-1])))
        else: policy = plan(OLD, SAVER if name == "saver" else 0)
        if name == "continuing": learner, used = Learner(OLD), OLD.copy()
    # "continuing" replans at the CHECK builds if its odds moved by more than 0.01
    out = []
    for b, seed in enumerate(seeds):
        if learner is not None and b in CHECK:
            now = learner.odds()
            if np.abs(now-used).max() > .01: used = now; policy = plan(now)
        out.append(play(env, policy, seed, learner, fragile))
    return dict(kind=kind, name=name, where=where, trials=out)


def fresh_job(number, name, starts=1000):
    """One unseen sheet from fresh starts in the fast simulator, to check the notebook's 64 trials per sheet."""
    s = TRANSFER["sheets"][number]
    design = StructureDesign(s["name"], *s["size"], target=s["target"], protected=s["protected"], sensitive=s["sensitive"])
    env = FabricationEnv(design, RunSettings(**s["settings"]), backend="fast")
    obs, _ = env.reset(seed=0)
    policy = baseline("planner") if name == "graph" else AGENT.plan_for(obs)
    return [play(env, policy, 9_000_000 + t)[0] for t in range(starts)]


def exact_part():
    """Every plan on the training target, under four beams."""
    obs, model, rows, _ = ring_setup()
    fragile = (model.rates[:, 0, 2] > .1).astype(int)
    believed = kernel(model, fragile, OLD)
    once = solve(believed)[0]
    prices = {str(p): solve(believed, p)[0] for p in (.005, .01, .015, .02, .03)}
    # Plans made once from the saved odds, then scored under each beam's true odds. The graph planner is given
    # the true odds. Exposure prices are only scored under the same beam.
    out = {}
    for world, odds in WORLDS.items():
        true = kernel(model, fragile, odds)
        graph = study.stationary(study.GraphPlanner(dict(obs, site_rates=odds[fragile])), model.states)
        plans = {"best possible": solve(true)[0], "once": once, "graph, true odds": graph,
                 **{f"path, {u} units": greedy_table(model, OLD, fragile, u) for u in (1, 2, 3)},
                 **({f"price {p}": t for p, t in prices.items()} if world == "same beam" else {})}
        out[world] = {name: exact_all(true, t)[:, rows].mean(axis=1).tolist() for name, t in plans.items()}
    return out


def show(saved):
    """Print every saved part: exact tables, learning curves, fresh starts and hybrid trials."""
    for world, plans in saved.get("exact", {}).items():
        print(f"\n{world}: completion %, beam, shots (exact)")
        for name, (done, beam, shots) in plans.items():
            print(f"  {name:18s} {100 * done:5.1f} {beam:6.2f} {shots:6.2f}")
    for world in WORLDS if "learning" in saved else ():
        r = [x for x in saved["learning"] if x["world"] == world]
        print(f"\n{world}: keeps learning, mean exact completion of {len(r)} runs after N builds")
        print("  " + "  ".join(f"{n}: {100 * np.mean([x['curve'][str(n)] for x in r]):.1f}" for n in (0, 4, 8, 16, 32, 64, 128)))
    if "fresh" in saved:
        pairs = np.array([[saved["fresh"][f"{n}-{i}"] for i in range(6)] for n in ("once", "graph")], float)
        lead = (pairs[0] - pairs[1]).ravel()
        for i, s in enumerate(TRANSFER["sheets"]):
            print(f"{s['name']:26s} fresh starts: RL agent {100 * pairs[0, i].mean():.1f}, graph {100 * pairs[1, i].mean():.1f}")
        print(f"All six: {100 * pairs[0].mean():.1f} and {100 * pairs[1].mean():.1f}, lead {100 * lead.mean():.1f} +- {196 * lead.std() / len(lead) ** .5:.1f}")
    for d in saved.get("hybrid", []):
        t = np.array(d["trials"], float).mean(axis=0)
        where = TRANSFER["sheets"][d["where"]]["name"] if d["kind"] == "sheet" else f"ring, {d['where']}"
        print(f"{where:26s} {d['name']:11s} built {100 * t[0]:5.1f}  damaged {100 * t[1]:5.1f}  beam {t[2]:5.2f}  shots {t[3]:5.2f}")


def main():
    """Run the chosen parts, merge them into paper_agents.json, and print the results."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parts", nargs="+", default=["exact", "fresh", "learning", "hybrid"], choices=["exact", "fresh", "learning", "hybrid"])
    parser.add_argument("--runs", type=int, default=8, help="learning runs per beam")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", type=Path, default=HERE / "paper_agents.json")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    saved = json.loads(args.out.read_text()) if args.out.exists() else {}
    if not args.report_only:
        if "exact" in args.parts:
            saved["exact"] = exact_part()
        with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
            if "fresh" in args.parts:
                jobs = [(i, n) for i in range(6) for n in ("once", "graph")]
                saved["fresh"] = {f"{n}-{i}": r for (i, n), r in zip(jobs, pool.map(fresh_job, *zip(*jobs)))}
            if "learning" in args.parts:
                saved["learning"] = list(pool.map(learning_job, [(w, s) for s in range(args.runs) for w in WORLDS]))
            if "hybrid" in args.parts:
                jobs = [("ring", n, w) for w in ("fabrication", "stochastic") for n in ("once", "continuing", "saver", "path2", "path1", "path3", "graph")]
                jobs += [("sheet", n, i) for i in range(6) for n in ("once", "saver", "graph")]
                saved["hybrid"] = list(pool.map(hybrid_job, *zip(*jobs)))
        args.out.write_text(json.dumps(saved))
        saved = json.loads(args.out.read_text())
    show(saved)


if __name__ == "__main__":
    main()
