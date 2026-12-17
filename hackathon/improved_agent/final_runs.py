"""Runs for the final agent, which uses 12,288 training shots.

    python final_runs.py      # writes final.json (rewritten after every finished job)

Jobs, under both damage rules:
  hybrid    directed training in hybrid JAX MD on the ring (used later by hybrid_final.py)
  transfer  train on the ring, then 150 trials on each unseen maze and on the ring itself, with no new shots
  old       the first version with the same 12,288 shots, 10 seeds, exact completion on the ring
Run after improved_agent.py and longer.py.
"""
import json, sys
import hybrid_ring
from improved_agent import *
from improved_agent import _Model
SHOTS = 12288

def old(rule, seed):
    """First version trained with 12,288 shots. Exact completion on the ring."""
    _, model, rows, kernels = ring_setup()
    agent, _ = study.train_learned_model(ring_env(rule, seed), SHOTS, seed)
    return dict(kind="old", rule=rule, seed=seed, value=float(exact(kernels[rule], agent.table)[rows].mean()))

def transfer(tier, number, trials):
    """Train on the ring, then play one maze with no new shots. Like run_transfer, with 12,288 shots."""
    design, settings = study.make_maze(tier, number)
    seed = 1000 + 100 * list(study.TIERS).index(tier) + number  # a different training run for every maze
    with FabricationEnv(design, settings) as env:
        obs, _ = env.reset(seed=0)
    # Model of every silicon layout of this maze, and a lookup from layout to row
    model = _Model(obs, 20_000, None)
    index = {tuple(map(int, s)): i for i, s in enumerate(model.states)}
    out, shown = {}, None
    # The plan is a lookup table; layouts outside it fall back to the greedy baseline.
    # The first 20 trials of maze 0 of each tier under the "aim" rule are kept in full.
    for rule in RULES:
        learned = directed_training(ring_env(rule, seed), SHOTS, seed)[SHOTS]
        policy = study.TablePolicy(index, plan(model, learned), baseline("greedy"))
        runs = study.play(design, settings, policy, trials, strict=rule == "landing")
        if rule == "aim" and number == 0:
            shown = runs[:20]
        out[rule] = dict(learned=learned, **study.slim(runs))
    return dict(kind="transfer", tier=tier, maze=number, results=out, shown=shown)

def hybrid(rule):
    """Directed training with 12,288 shots in hybrid JAX MD on the ring. Records the learned odds and the time taken."""
    design, settings = study.make_maze("ring", 0)
    env = FabricationEnv(design, settings, reward_fn=study.shaped, backend="hybrid")
    env = env if rule == "aim" else LandingRule(env, 17)
    began = perf_counter()
    learned = directed_training(env, SHOTS, 17)[SHOTS]
    return dict(kind="hybrid_training", rule=rule, seconds=perf_counter() - began, learned=learned)

if __name__ == "__main__":
    mazes = [(t, m) for t in study.TIERS if t != "ring" for m in range(6 if t == "large" else 8)]
    jobs = [(hybrid, r) for r in RULES] + [(transfer, t, m, 150) for t, m in reversed(mazes)] + [(transfer, "ring", 0, 150)]
    jobs += [(old, r, s) for r in RULES for s in range(1, 11)]
    # Results are saved as each job finishes, so a stopped run keeps what it has done
    rows, began = [], perf_counter()
    with ProcessPoolExecutor(6, mp_context=get_context("spawn")) as pool:
        waiting = {pool.submit(*j): j for j in jobs}
        for n, f in enumerate(as_completed(waiting), 1):
            rows.append(f.result()); (HERE / "final.json").write_text(json.dumps(rows, default=int))
            print(f"[{n}/{len(jobs)} {perf_counter()-began:.0f}s]", waiting[f][0].__name__, *waiting[f][1:], flush=True)
    print("ALL DONE")
