"""How many test shots does the agent need, and how should it recover when the beam's odds change?

    python few_shots.py                 # writes few_shots.json
    python few_shots.py --report-only

scratch  Forgets everything and learns from N test shots (fires the least-tried kind of shot). Alami et al.
         (arXiv:2304.00232) also drop all older data once they detect a change. Here the agent is told when to test.
recal    Keeps its old odds, fires the same N test shots, and updates only the odds that look changed.
psrl     No test shots. While building, plans with odds drawn from its belief instead of the average
         (posterior sampling, Osband et al., arXiv:1306.0940).

Shots are drawn from the simulator's odds tables. Completion is exact, averaged over every start.
"""
import argparse, json, time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from paper_agents import CHECK, OLD, WORLDS, Learner, build, exact_all, kernel, ring_setup, solve

SIZES = (96, 384, 1536)
REAL = ("same beam", "other beam table")   # the simulator's own tables; the other two beams are made up

def setup(world):
    """Ring model, start layouts, fragile sites, true-odds kernel, and a scorer: odds -> exact completion."""
    # A site is fragile if its damage odds at 1 unit are above 10%
    obs, model, rows, _ = ring_setup(); fragile = (model.rates[:, 0, 2] > .1).astype(int)
    true = kernel(model, fragile, WORLDS[world])
    # Plan with the given odds, then score that plan under the true odds, averaged over the start layouts
    value = lambda odds: exact_all(true, solve(kernel(model, fragile, odds))[0])[0][rows].mean().item()
    return model, rows, fragile, true, value

def directed(k, fragile, dest, rows, rng, shots, weight=np.ones((2, 3))):
    """Counts after each size in SIZES. A damaged or finished sheet is replaced by a fresh start."""
    # counts axes: (ordinary or fragile site, units - 1, outcome: swap, stray swap, damage, miss)
    counts, saved, row, damaged = np.zeros((2, 3, 4)), {}, int(rng.choice(rows)), 0
    for n in range(1, shots + 1):
        # Kernel arrays are indexed (layout, silicon, direction, units). Only shots with another open
        # direction are allowed, so a stray swap is possible. Pick the kind with the fewest weighted counts.
        options = []
        for i in range(k.legal.shape[1]):
            for d in range(3):
                others = [x for x in range(3) if x != d and k.legal[row, i, x]]
                if k.legal[row, i, d] and others:
                    kind = fragile[dest[row, i, d]]
                    options += [((counts[kind, u].sum() + 1) / weight[kind, u], rng.random(), i, d, u, kind, others) for u in range(3)]
        _, _, i, d, u, kind, others = min(options, key=lambda o: o[:2])
        # Draw the outcome from the true odds; damage gets whatever probability is left
        p = np.array([k.hit[row, i, d, u], k.slip[row, i, d, u], 0, k.miss[row, i, d, u]]); p[2] = max(0, 1 - p.sum())
        event = rng.choice(4, p=p / p.sum()); counts[kind, u, event] += 1
        # Move to the new layout. Layout 0 is the finished target.
        if event == 0: row = k.succ[row, i, d]
        if event == 1: row = k.succ[row, i, rng.choice(others)]
        if event == 2 or row == 0: damaged += event == 2; row = int(rng.choice(rows))
        if n in SIZES: saved[n] = (counts.copy(), int(damaged))
    return saved

def test_job(world, seed, sizes):
    """Score 'recal' (keep old odds, update changed ones) and 'scratch' (forget) after each number of test shots."""
    model, rows, fragile, true, value = setup(world); out = []
    for n, (c, damaged) in directed(true, fragile, model.dest, rows, np.random.default_rng([seed, 88]), max(sizes)).items():
        if n not in sizes: continue
        learner = Learner(OLD); learner.counts = c
        out.append(dict(world=world, seed=seed, shots=n, damaged=damaged, counts=c.tolist(), recal=value(learner.odds())))
        # Forget: odds from the counts alone, with 0.25 added to each outcome
        if world in REAL: out[-1]["scratch"] = value((c + .25) / (c + .25).sum(-1, keepdims=True))
    return out

def draw(learner, rng):
    """One sample from the belief: each kind of shot is either unchanged or a Dirichlet draw."""
    c, a, mean = learner.counts, learner.alpha, learner.odds()
    new = (a + c) / (a + c).sum(-1, keepdims=True)
    # The learner's mean is w * old + (1 - w) * new, so w (chance of 'unchanged') is recovered from the distances
    gap = np.abs(learner.old - new).sum(-1); w = np.where(gap > 1e-9, np.abs(mean - new).sum(-1) / np.maximum(gap, 1e-9), .5)
    fresh = np.array([[rng.dirichlet(x) for x in y] for y in a + c])
    return np.where((rng.random((2, 3)) < w)[..., None], learner.old, fresh)

def psrl_job(world, seed):
    """Posterior sampling: 128 builds, replanning at the CHECK builds with odds drawn from the belief."""
    model, rows, fragile, true, value = setup(world); rng = np.random.default_rng([seed, 77]); learner = Learner(OLD)
    table, built = solve(kernel(model, fragile, OLD))[0], []
    # Every shot fired while building is added to the learner's counts
    for b in range(128):
        if b in CHECK: table = solve(kernel(model, fragile, draw(learner, rng)))[0]
        built.append(build(true, fragile, model.dest, table, int(rng.choice(rows)), rng, learner)[0])
    return dict(world=world, seed=seed, final=value(learner.odds()), built=sum(map(bool, built)))

def show(s):
    """Print mean and worst completion for each beam, number of test shots and method."""
    for world in WORLDS:
        for n in SIZES:
            r = [x for x in s["tests"] if x["world"] == world and x["shots"] == n]
            if r: print(f"{world:25s} {n:5d} shots, {np.mean([x['damaged'] for x in r]):5.0f} damaged | " + " | ".join(f"{m} {100*np.mean([x[m] for x in r]):.1f} (worst {100*min(x[m] for x in r):.1f})" for m in ("scratch", "recal") if m in r[0]))
        r = [x for x in s["psrl"] if x["world"] == world]
        if r: print(f"{world:25s} psrl after 128 builds {100*np.mean([x['final'] for x in r]):.1f} (worst {100*min(x['final'] for x in r):.1f}), built on the way {np.mean([x['built'] for x in r])/1.28:.1f}%")

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--report-only", action="store_true"); p.add_argument("--runs", type=int, default=8)
    p.add_argument("--workers", type=int, default=6); p.add_argument("--time", action="store_true"); a = p.parse_args()
    path = Path(__file__).with_suffix(".json")
    if a.time:  # time the setup and one scoring call, then stop
        t = time.time(); m = setup("same beam"); print("setup", time.time()-t)
        for _ in range(2): t = time.time(); print(m[4](OLD), time.time()-t)
        raise SystemExit
    if not a.report_only:
        # Made-up beams stop at 384 shots. Posterior sampling runs only under the other beam table.
        with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as pool:
            tests = [pool.submit(test_job, w, s, SIZES if w in REAL else SIZES[:2]) for s in range(a.runs) for w in WORLDS]
            psrl = [pool.submit(psrl_job, w, s) for s in range(a.runs) for w in ("other beam table",)]
            path.write_text(json.dumps(dict(tests=[x for f in tests for x in f.result()], psrl=[f.result() for f in psrl])))
    show(json.loads(path.read_text()))
