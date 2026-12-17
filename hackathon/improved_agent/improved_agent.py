"""Improved RL agent: directed exploration, a self-checked damage rule and transfer to unseen mazes.

    python improved_agent.py                  # run the experiments, write improved.json
    python improved_agent.py --report-only    # print the tables again

Changes from the first version of the RL agent ("submitted" in the code and results):
  1. Every training shot tests the (site type, exposure) pair tried least so far.
  2. It learns which damage rule holds. Under the "aim" rule (the simulator's) only the aimed site can be damaged.
     Under the "landing" rule a stray swap onto a fragile site can also damage it.
  3. It plans for completed builds only, so the same learned odds work on any target without new training.

Completion on the ring is exact (computed from the true odds, no trial noise). Mazes use paired trials.
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # robustness_study.py and planning_agent.py
import robustness_study as study
from atomfab_gym import FabricationEnv, decode_action, silicon_sites
from atomfab_gym.agents.reference import baseline
from planning_agent import PlanningAgent, _Model

HERE = Path(__file__).resolve().parent
# Outcome index in the count arrays: swap, stray swap (onto another neighbor), damage, miss
ORDER = {"exchange": 0, "unintended": 1, "damage": 2, "miss": 3}
CHECKPOINTS = (96, 192, 384, 768, 1536)
RULES = ("aim", "landing")


class LandingRule:
    """The simulator with one change: a stray swap onto a fragile site is damaged as often as an aimed one."""

    def __init__(self, env, seed):
        """Wrap an environment, with its own random numbers for the extra damage."""
        self.env, self.rng = env, np.random.default_rng([seed, 9])

    def reset(self, **options):
        """Reset, and store each site's chance of staying undamaged after a swap onto it."""
        obs, info = self.env.reset(**options)
        self.risk = study.survival(obs["site_rates"].astype(float))
        return obs, info

    def step(self, action):
        """Step, and turn a stray swap into damage with the landing site's damage odds."""
        obs, reward, done, cut, info = self.env.step(action)
        if info["event"] == "unintended" and self.rng.random() > self.risk[info["actual_site"], decode_action(action)[2] - 1]:
            info = {**info, "event": "damage", "success": False, "stray_damage": True}
            reward, done = study.shaped(SimpleNamespace(info=info)), True
        return obs, reward, done, cut, info


def ring_env(rule, seed):
    """Fast simulator on the training target (the ring), under the given damage rule."""
    design, settings = study.make_maze("ring", 0)
    env = FabricationEnv(design, settings, reward_fn=study.shaped)
    return env if rule == "aim" else LandingRule(env, seed)


def directed_training(env, steps, seed, checkpoints=()):
    """Shoot at the least-tried (site type, exposure) pair. Returns what was learned at each checkpoint."""
    rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed)
    fragile = (obs["site_rates"][:, 0, 2] > .1).astype(int)  # told which sites are fragile, not the odds
    # Outcome counts, axes (ordinary or fragile site, units - 1, outcome in ORDER), starting at 0.5 each
    counts = np.full((2, 3, 4), .5)
    strays = np.zeros((3, 2))  # stray swaps onto fragile sites: (units, safe or damaged)
    tried, learned = np.zeros((2, 3)), {}
    for step in range(1, steps + 1):
        # Actions are numbered slot * 9 + direction * 3 + (units - 1). Find the kind of site each legal shot aims at.
        sites = silicon_sites(obs)
        legal = np.flatnonzero(obs["action_mask"])
        slots, directions, units = legal // 9, legal % 9 // 3, legal % 3
        kind = fragile[obs["neighbors"][np.asarray(sites)[slots], directions]]
        need = tried[kind, units]
        action = int(rng.choice(legal[need == need.min()]))
        slot, _, spend = decode_action(action)
        several = obs["action_mask"].reshape(-1, 3, 3)[slot].any(axis=1).sum() > 1
        obs, _, done, cut, info = env.step(action)
        # Record the outcome. Stray swaps that land on fragile sites also feed the damage-rule test.
        stray = info["event"] == "unintended" or info.get("stray_damage", False)
        cell = fragile[info["requested_site"]], spend - 1
        tried[cell] += 1
        if several:  # with one open neighbor a stray swap is recorded as a miss
            counts[(*cell, 1 if stray else ORDER[info["event"]])] += 1
        if stray and fragile[info["actual_site"]]:
            strays[spend - 1, int(info["event"] == "damage")] += 1
        if done or cut:
            obs, _ = env.reset()
        if step in checkpoints or step == steps:
            learned[step] = belief(counts, strays)
    return learned


def belief(counts, strays):
    """Estimated odds, and the probability that damage follows the landing site."""
    rates = counts / counts.sum(axis=2, keepdims=True)
    # Chance a fragile site survives, per units: swap / (swap + damage)
    survive = rates[1, :, 0] / (rates[1, :, 0] + rates[1, :, 2])
    # Log likelihood of the stray-swap results under each rule. The landing_rule value is the chance of
    # the landing rule, with both rules equally likely beforehand.
    landing = (strays[:, 0] * np.log(survive) + strays[:, 1] * np.log(1 - survive)).sum()
    aim = strays[:, 1].sum() * np.log(1e-3)  # damage at a stray landing is almost impossible under this rule
    return dict(rates=rates.tolist(), survive=survive.tolist(), strays=strays.astype(int).tolist(),
                landing_rule=float(1 / (1 + np.exp(np.clip(aim - landing, -50, 50)))))


def plan(model, learned):
    """Best plan for completed builds under the learned odds and the more likely damage rule."""
    # Swap the learned odds into the model for a moment, build the transition kernel, then put the true odds back
    true = model.rates
    fragile = (true[:, 0, 2] > .1).astype(int)
    model.rates = np.asarray(learned["rates"])[fragile]
    kernel = study.Kernel(model)
    if learned["landing_rule"] > .5:
        kernel.survive = np.where(fragile[:, None], np.asarray(learned["survive"]), 1.)[model.dest]
    model.rates = true
    return kernel.improve()[0]  # backward induction over every layout


def exact(kernel, table):
    """Exact completion probability of a plan, from every layout with the full budget, under the true odds."""
    # value[exposure left, layout]. Layout 0 is the finished target (value 1). The extra last column is the
    # "no move" layout n, worth 0. Loop over shots left, from 1 up to the horizon.
    n, rows = kernel.n, np.arange(kernel.n)
    value = np.zeros((kernel.budget + 1, n + 1))
    value[:, 0] = 1
    e = np.arange(kernel.budget + 1)[:, None]
    for a in range(1, kernel.horizon + 1):
        # The plan's action for every (exposure left, layout). A 3-D table also depends on shots left;
        # a 2-D table only on the units still affordable (1 to 3).
        t = (table[a] if table.ndim == 3 else table[np.clip(e[:, 0], 1, 3) - 1]).astype(int)
        i, d, u = t // 9, t % 9 // 3, t % 3
        left = np.maximum(e - u - 1, 0)
        # Kernel arrays are (layout, silicon, direction, units). Swap, miss, then stray swaps to the two
        # other directions, split evenly among the legal ones and kept only if the landing site survives.
        new = kernel.hit[rows, i, d, u] * value[left, kernel.succ[rows, i, d]] + kernel.miss[rows, i, d, u] * value[left, rows]
        for o in (1, 2):
            other = (d + o) % 3
            new += (kernel.slip[rows, i, d, u] * kernel.share[rows, i, d] * kernel.legal[rows, i, other]
                    * kernel.survive[rows, i, other, u] * value[left, kernel.succ[rows, i, other]])
        new = np.where(kernel.legal[rows, i, d] & (e > u), new, 0.)  # illegal or unaffordable: build fails
        value = np.pad(new, ((0, 0), (0, 1)))
        value[:, 0] = 1
    return value[kernel.budget, :n]


def ring_setup():
    """Ring model of every layout, 400 evaluation start layouts as rows, and a true-odds kernel for each damage rule."""
    with ring_env("aim", 0) as env:
        obs, _ = env.reset(seed=0)
        starts = [tuple(sorted(silicon_sites(env.reset(seed=990_000 + i)[0]))) for i in range(400)]
    model = _Model(obs, 20_000, None)
    index = {tuple(map(int, s)): i for i, s in enumerate(model.states)}
    rows = np.array([index[s] for s in starts])
    return obs, model, rows, {rule: study.Kernel(model, strict=rule == "landing") for rule in RULES}


def run_ceiling():
    """Best possible completion, and the fixed controllers, under both damage rules."""
    obs, model, rows, kernels = ring_setup()
    tables = {"graph": study.stationary(study.GraphPlanner(obs), model.states)}
    with ring_env("aim", 17) as env:
        tables["planner"] = PlanningAgent.train(env, steps=1536, seed=17).table
    out = {}
    for rule, kernel in kernels.items():
        best, value = kernel.improve()
        tuned = study.tune_graph_planner(obs, model, kernel, rows)[2]
        out[rule] = dict(ceiling=float(value[rows].mean()), tuned=float(exact(kernel, tuned)[rows].mean()),
                         **{k: float(exact(kernel, t)[rows].mean()) for k, t in tables.items()})
        # Self-check: exact() must agree with the solver's own value for the best plan
        assert abs(exact(kernel, best)[rows].mean() - value[rows].mean()) < 1e-9
    return dict(kind="ceiling", results=out)


def run_learner(rule, seed):
    """First and improved versions trained from the same seed. Exact completion at each training size."""
    _, model, rows, kernels = ring_setup()
    kernel, old, plain = kernels[rule], {}, {}
    for steps in CHECKPOINTS if rule == "aim" else (1536,):
        agent, counts = study.train_learned_model(ring_env(rule, seed), steps, seed)
        old[steps] = float(exact(kernel, agent.table)[rows].mean())
        if steps == 1536:  # same shots, but planned for completed builds only
            guess = dict(rates=(counts / counts.sum(axis=2, keepdims=True)).tolist(), landing_rule=0.)
            plain[steps] = float(exact(kernel, plan(model, guess))[rows].mean())
    learned = directed_training(ring_env(rule, seed), max(CHECKPOINTS), seed, CHECKPOINTS)
    new = {s: float(exact(kernel, plan(model, b))[rows].mean()) for s, b in learned.items()}
    return dict(kind="learner", rule=rule, seed=seed, submitted=old, submitted_completion_reward=plain, improved=new, learned=learned)


def run_transfer(tier, number, trials):
    """Train on the ring only, then plan for an unseen maze with no new shots."""
    design, settings = study.make_maze(tier, number)
    seed = 1000 + 100 * list(study.TIERS).index(tier) + number  # a different training run for every maze
    with FabricationEnv(design, settings) as env:
        obs, _ = env.reset(seed=0)
    model = _Model(obs, 20_000, None)
    index = {tuple(map(int, s)): i for i, s in enumerate(model.states)}
    out = {}
    for rule in RULES:
        learned = directed_training(ring_env(rule, seed), 1536, seed)[1536]
        policy = study.TablePolicy(index, plan(model, learned), baseline("greedy"))
        out[rule] = dict(learned=learned, **study.slim(study.play(design, settings, policy, trials, strict=rule == "landing")))
    return dict(kind="transfer", tier=tier, maze=number, results=out)


def main():
    """Run every job in parallel and save improved.json, or with --report-only just print the saved tables."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--trials", type=int, default=150)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", type=Path, default=HERE / "improved.json")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if not args.report_only:
        # Unseen mazes: 8 per tier, 6 for the large tier. Learners: 10 seeds per rule. Plus the ceiling job.
        mazes = [(t, m) for t in study.TIERS if t != "ring" for m in range(6 if t == "large" else 8)]
        jobs = [(run_learner, rule, s) for rule in RULES for s in range(1, args.seeds + 1)]
        jobs += [(run_transfer, t, m, args.trials) for t, m in reversed(mazes)] + [(run_ceiling,)]
        rows, began = [], perf_counter()
        with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
            waiting = {pool.submit(*job): job for job in jobs}
            for count, future in enumerate(as_completed(waiting), 1):
                rows.append(future.result())
                print(f"[{count}/{len(jobs)} · {perf_counter() - began:.0f} s]", waiting[future][0].__name__, *waiting[future][1:], flush=True)
        args.out.write_text(json.dumps(rows, default=int), encoding="utf8")
    summarize(json.loads(args.out.read_text(encoding="utf8")))


def lead(transfer, saved, rule, other, draws=4000):
    """Mean lead in points over the mazes, with a bootstrap over mazes and trials."""
    gaps = []
    for row in transfer:
        base = next(m for m in saved["mazes"] if (m["tier"], m["maze"]) == (row["tier"], row["maze"]))
        theirs = base["results" if rule == "aim" else "strict"][other]["success"]
        gaps.append(100 * (np.array(row["results"][rule]["success"], float) - np.array(theirs, float)))
    # gaps[maze, trial]. Each draw resamples mazes, then trials within each maze.
    gaps, rng = np.array(gaps), np.random.default_rng(0)
    m, t = gaps.shape
    boot = [gaps[rng.integers(m, size=m)[:, None], rng.integers(t, size=(m, t))].mean() for _ in range(draws)]
    return gaps.mean(), *np.percentile(boot, (2.5, 97.5))


def summarize(rows):
    """Print ring results per rule and training size, then the lead on the unseen mazes over the saved controllers."""
    ceiling = next(r for r in rows if r["kind"] == "ceiling")["results"]
    learners = [r for r in rows if r["kind"] == "learner"]
    print("\nRing, exact completion (%)")
    for rule in RULES:
        print(f"  {rule} rule:", {k: round(100 * v, 1) for k, v in ceiling[rule].items()})
        group = [r for r in learners if r["rule"] == rule]
        for name in ("submitted", "submitted_completion_reward", "improved"):
            for steps in group[0][name]:
                v = 100 * np.array([r[name][steps] for r in group])
                print(f"    {name:28s} {steps:>5s} shots: mean {v.mean():5.1f}  range {v.min():5.1f} to {v.max():5.1f}")
        for steps in group[0]["learned"]:
            p = [r["learned"][steps]["landing_rule"] for r in group]
            print(f"    chose the landing rule after {steps} shots: {sum(x > .5 for x in p)}/{len(p)}")
    transfer = [r for r in rows if r["kind"] == "transfer"]
    saved = json.loads((HERE.parent / "robustness.json").read_text(encoding="utf8"))
    print(f"\n{len(transfer)} unseen mazes, no new training: lead in points (95% interval)")
    for rule in RULES:
        right = sum((r["results"][rule]["learned"]["landing_rule"] > .5) == (rule == "landing") for r in transfer)
        print(f"  {rule} rule (picked correctly in {right}/{len(transfer)} training runs): completes "
              f"{100 * np.mean([r['results'][rule]['success'] for r in transfer]):.1f}%")
        for other in saved["mazes"][0]["results" if rule == "aim" else "strict"]:
            print("    vs {:11s} {:+.1f} ({:+.1f} to {:+.1f})".format(other, *lead(transfer, saved, rule, other)))


if __name__ == "__main__":
    main()
