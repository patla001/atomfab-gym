import json, sys
import hybrid_ring
from improved_agent import *
from improved_agent import _Model
SHOTS = 12288

def old(rule, seed):
    _, model, rows, kernels = ring_setup()
    agent, _ = study.train_learned_model(ring_env(rule, seed), SHOTS, seed)
    return dict(kind="old", rule=rule, seed=seed, value=float(exact(kernels[rule], agent.table)[rows].mean()))

def transfer(tier, number, trials):
    design, settings = study.make_maze(tier, number)
    seed = 1000 + 100 * list(study.TIERS).index(tier) + number
    with FabricationEnv(design, settings) as env:
        obs, _ = env.reset(seed=0)
    model = _Model(obs, 20_000, None)
    index = {tuple(map(int, s)): i for i, s in enumerate(model.states)}
    out, shown = {}, None
    for rule in RULES:
        learned = directed_training(ring_env(rule, seed), SHOTS, seed)[SHOTS]
        policy = study.TablePolicy(index, plan(model, learned), baseline("greedy"))
        runs = study.play(design, settings, policy, trials, strict=rule == "landing")
        if rule == "aim" and number == 0:
            shown = runs[:20]
        out[rule] = dict(learned=learned, **study.slim(runs))
    return dict(kind="transfer", tier=tier, maze=number, results=out, shown=shown)

def hybrid(rule):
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
    rows, began = [], perf_counter()
    with ProcessPoolExecutor(6, mp_context=get_context("spawn")) as pool:
        waiting = {pool.submit(*j): j for j in jobs}
        for n, f in enumerate(as_completed(waiting), 1):
            rows.append(f.result()); (HERE / "final.json").write_text(json.dumps(rows, default=int))
            print(f"[{n}/{len(jobs)} {perf_counter()-began:.0f}s]", waiting[f][0].__name__, *waiting[f][1:], flush=True)
    print("ALL DONE")
