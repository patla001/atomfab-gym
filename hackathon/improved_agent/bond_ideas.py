"""Second half of the study: which test shots to fire, checked in hybrid JAX MD.

    python bond_ideas.py                # writes bond_ideas.json
    python bond_ideas.py --report-only

aware   Spends test shots on the kinds of shot the agent's current plan fires most, with a 5% floor for the rest.
        A simple stand-in for Mehta et al. (arXiv:2210.04642), who maximize information about the best trajectory.
even    Fires the least-tried kind of shot, as in the original training.

Both then update only the odds that look changed (see few_shots.py) and plan again.
"""
import argparse, json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from atomfab_gym import FabricationEnv, RunSettings, StructureDesign, decode_action, silicon_sites
from few_shots import directed, setup
from improved_agent import ORDER
from paper_agents import OLD, RING, Learner, Table, _Model, build, kernel, play, solve

# Test-shot budgets compared
SHOTS = (96, 384)

def usage(model, rows, fragile):
    """Share of shots of each kind that the current plan fires, from 3,000 imagined builds."""
    # Imagined builds with the old odds and plan. The Learner only serves as a shot counter here.
    k = kernel(model, fragile, OLD); table = solve(k)[0]; log = Learner(OLD); rng = np.random.default_rng(5)
    for _ in range(3000): build(k, fragile, model.dest, table, int(rng.choice(rows)), rng, log)
    # Shots per (ordinary or fragile site, units), as shares. 95% follows the plan, 5% is spread over all 6 kinds.
    share = log.counts.sum(-1); share /= share.sum()
    return .95 * share + .05 / 6

def test_shots(env, fragile, weight, shots, seed):
    """Fire test shots in the simulator. Returns outcome counts (site kind, units, outcome) and how many were damage."""
    rng = np.random.default_rng([seed, 99]); counts, tried, damaged = np.zeros((2, 3, 4)), np.zeros((2, 3)), 0
    obs, _ = env.reset(seed=880000 + seed)
    for _ in range(shots):
        # Actions are numbered slot * 9 + direction * 3 + (units - 1).
        # Prefer silicon with more than one open neighbor, so a stray swap can be told apart from a miss.
        sites, legal = np.asarray(silicon_sites(obs)), np.flatnonzero(obs["action_mask"])
        open_ = obs["action_mask"].reshape(-1, 3, 3).any(axis=2).sum(axis=1)
        useful = legal[open_[legal // 9] > 1]; legal = useful if len(useful) else legal
        # Pick the kind of shot furthest behind its target share (weight), ties at random
        kind, units = fragile[obs["neighbors"][sites[legal // 9], legal % 9 // 3]], legal % 3
        need = (tried[kind, units] + 1) / weight[kind, units]
        action = int(rng.choice(legal[need <= need.min() + 1e-9]))
        # Count the outcome only when a stray swap was possible; restart after the build ends
        obs, _, done, cut, info = env.step(action); cell = fragile[info["requested_site"]], decode_action(action)[2] - 1
        tried[cell] += 1
        if len(useful): counts[(*cell, ORDER[info["event"]])] += 1
        damaged += info["event"] == "damage"
        if done or cut: obs, _ = env.reset()
    return counts, int(damaged)

def exact_job(world, way, shots, seed):
    """Same shots in the fast simulator, then exact completion under the true odds."""
    model, rows, fragile, _, value = setup(world)
    # "stochastic" is the simulator's other beam table, "fabrication" its usual one
    env = FabricationEnv(StructureDesign(**RING), RunSettings(4, 24, 36, "stochastic" if world == "other beam table" else "fabrication"), backend="fast")
    weight = usage(model, rows, fragile) if way == "aware" else np.ones((2, 3))
    learner = Learner(OLD); learner.counts, damaged = test_shots(env, fragile, weight, shots, seed)
    return dict(world=world, way=way, shots=shots, seed=seed, damaged=damaged, done=value(learner.odds()))

def made_up_job(world, way, shots, seed):
    """The two made-up beams are not in the simulator, so these test shots are drawn from the odds table."""
    model, rows, fragile, true, value = setup(world); weight = usage(model, rows, fragile) if way == "aware" else np.ones((2, 3))
    learner = Learner(OLD); learner.counts, damaged = directed(true, fragile, model.dest, rows, np.random.default_rng([seed, 88]), shots, weight)[shots]
    return dict(world=world, way=way, shots=shots, seed=seed, damaged=damaged, done=value(learner.odds()))

def confirm_job(way, seed):
    """Seeds not used when choosing between the setups."""
    return exact_job("other beam table", way, 384, seed)

def hybrid_job(way, shots, seed):
    """Test shots and 128 builds in hybrid JAX MD with the other beam table. Same starts as in paper_agents.py."""
    model, rows, fragile, _, _ = setup("other beam table")
    env = FabricationEnv(StructureDesign(**RING), RunSettings(4, 24, 36, "stochastic"), backend="hybrid")
    weight = usage(model, rows, fragile) if way == "aware" else np.ones((2, 3))
    learner = Learner(OLD); learner.counts, damaged = test_shots(env, fragile, weight, shots, 1000 + seed)
    # Plan again with the updated odds, then build from the same 128 starts as paper_agents.py
    policy = Table(model, solve(kernel(model, fragile, learner.odds()))[0])
    return dict(way=way, shots=shots, seed=seed, damaged=damaged, odds=learner.odds().tolist(), trials=[play(env, policy, 777000 + t) for t in range(128)])

def show(s):
    """Print the saved results: exact completion, the check with new seeds, made-up beams and hybrid builds."""
    for world in ("other beam table", "same beam"):
        for n in SHOTS:
            for way in ("even", "aware"):
                r = [x for x in s["exact"] if (x["world"], x["way"], x["shots"]) == (world, way, n)]
                if r: print(f"exact  {world:17s} {way:6s} {n:4d} shots ({np.mean([x['damaged'] for x in r]):.0f} damaged): {100*np.mean([x['done'] for x in r]):.1f}  worst {100*min(x['done'] for x in r):.1f}")
    # Paired gap between the two ways on the 16 new seeds. 2.13 is the t value for 15 degrees of freedom, 4 is sqrt(16).
    pair = np.array([[x["done"] for x in s["confirm"] if x["way"] == w] for w in ("even", "aware")]) * 100; gap = pair[1] - pair[0]
    print(f"confirm, 16 new seeds, 384 shots: even {pair[0].mean():.1f} (worst {pair[0].min():.1f}), aware {pair[1].mean():.1f} (worst {pair[1].min():.1f}), gap {gap.mean():.1f} +- {2.13*gap.std(ddof=1)/4:.1f}, damaged {[float(np.mean([x['damaged'] for x in s['confirm'] if x['way'] == w])) for w in ('even', 'aware')]}")
    for b in ("weaker beam (x0.6)", "harsher beam (damage x2)"):
        for w in ("even", "aware"):
            r = [x for x in s["made_up"] if (x["world"], x["way"]) == (b, w)]; print(f"made up {b} {w}: {100*np.mean([x['done'] for x in r]):.1f} worst {100*min(x['done'] for x in r):.1f}")
    # Hybrid builds, trial columns (completed, damaged, beam used, shots), against the agents in paper_agents.py
    old = {x["name"]: np.array(x["trials"], float) for x in json.loads((Path(__file__).parent / "paper_agents.json").read_text())["hybrid"] if x["kind"] == "ring" and x["where"] == "stochastic"}
    for n in ("once", "continuing", "graph"): print(f"hybrid {n:24s} {100*old[n][:,0].mean():.1f}  beam {old[n][:,2].mean():.1f}")
    for n in SHOTS:
        for way in ("even", "aware"):
            r = np.array([x["trials"] for x in s["hybrid"] if (x["way"], x["shots"]) == (way, n)], float)
            gain = r[..., 0].mean(0) - old["once"][:, 0]
            print(f"hybrid {way:6s} {n:4d} shots, {len(r)} runs: {100*r[...,0].mean():.1f}  runs {np.round(100*r[...,0].mean(1),1)}  beam {r[...,2].mean():.1f}  gain over once {100*gain.mean():.1f} +- {196*gain.std(ddof=1)/128**.5:.1f}")

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--report-only", action="store_true"); p.add_argument("--workers", type=int, default=6); a = p.parse_args()
    path = Path(__file__).with_suffix(".json")
    if not a.report_only:
        # In parallel: hybrid (4 seeds), exact (8 seeds), new-seed check (16 seeds), made-up beams (8 seeds)
        with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as pool:
            h = [pool.submit(hybrid_job, w, n, s) for s in range(4) for n in SHOTS for w in ("even", "aware")]
            e = [pool.submit(exact_job, b, w, n, s) for s in range(8) for n in SHOTS for w in ("even", "aware") for b in ("other beam table", "same beam")]
            c = [pool.submit(confirm_job, w, s) for s in range(100, 116) for w in ("even", "aware")]
            m = [pool.submit(made_up_job, b, w, 384, s) for s in range(8) for w in ("even", "aware") for b in ("weaker beam (x0.6)", "harsher beam (damage x2)")]
            path.write_text(json.dumps(dict(hybrid=[f.result() for f in h], exact=[f.result() for f in e], confirm=[f.result() for f in c], made_up=[f.result() for f in m])))
    show(json.loads(path.read_text()))
