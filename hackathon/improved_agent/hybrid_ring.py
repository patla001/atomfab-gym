"""First ("submitted") and improved agents in hybrid JAX MD, on the 128 starts of the submission, under both damage rules."""
import json, sys, zipfile
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from improved_agent import *

REPORT = json.loads(zipfile.ZipFile(HERE.parent / "fabrication.zip").read("report.json"))
SEEDS = [t["episode_seed"] for t in REPORT["runs"]["policy"]]


def trials(policy, rule, design, settings):
    out = []
    env = FabricationEnv(design, settings, backend="hybrid")
    for trial, seed in enumerate(SEEDS):
        obs, _ = env.reset(seed=seed)
        risk, draw = study.survival(obs["site_rates"].astype(float)), np.random.default_rng([trial, 9])
        start, events = silicon_sites(obs), []
        while True:
            action = policy(obs)
            obs, _, done, cut, info = env.step(action)
            event, roll = info["event"], draw.random()
            stray = rule == "landing" and event == "unintended" and roll > risk[info["actual_site"], decode_action(action)[2] - 1]
            if stray:
                event, done = "damage", True
            events.append([int(action), event, int(info["requested_site"]), int(info["actual_site"]) if info["actual_site"] is not None and (stray or event in ("exchange", "unintended")) else None,
                           decode_action(action)[2], list(map(int, silicon_sites(obs)))])
            if done or cut:
                break
        out.append(dict(start=list(map(int, start)), success=bool(info["success"]) and event != "damage", damaged=event == "damage",
                        exposure=int(settings.exposure - obs["budget"][1]), actions=len(events), events=events))
    return out


def job(name, rule):
    design, settings = study.make_maze("ring", 0)
    def make():
        env = FabricationEnv(design, settings, reward_fn=study.shaped, backend="hybrid")
        return env if rule == "aim" else LandingRule(env, 17)
    obs, model, rows, kernels = ring_setup()
    index = {tuple(map(int, s)): i for i, s in enumerate(model.states)}
    extra = {}
    if name == "graph":
        policy = baseline("planner")
    elif name == "submitted":
        policy = study.train_learned_model(make(), 1536, 17)[0]
    else:
        learned = directed_training(make(), 1536, 17)[1536]
        extra, policy = learned, study.TablePolicy(index, plan(model, learned), baseline("greedy"))
    out = trials(policy, rule, design, settings)
    return dict(name=name, rule=rule, learned=extra, trials=out)


if __name__ == "__main__":
    jobs = [(n, r) for r in RULES for n in ("graph", "submitted", "improved")]
    with ProcessPoolExecutor(6, mp_context=get_context("spawn")) as pool:
        done = list(pool.map(job, *zip(*jobs)))
    (HERE / "hybrid_ring.json").write_text(json.dumps(done))
    for d in done:
        t = d["trials"]
        print(f"{d['rule']:8s}{d['name']:10s} built {sum(x['success'] for x in t)} damaged {sum(x['damaged'] for x in t)} "
              f"exposure {np.mean([x['exposure'] for x in t]):.2f} actions {np.mean([x['actions'] for x in t]):.2f} landing_rule {d['learned'].get('landing_rule')}")
    for mine, theirs in (("graph", "planner"),):
        a = next(d for d in done if d["name"] == mine and d["rule"] == "aim")["trials"]
        b = REPORT["runs"][theirs]
        print(mine, "matches submission:", sum(x["start"] == y["initial"] and x["success"] == (y["metrics"]["termination"] == "complete") and x["exposure"] == y["metrics"]["exposure"] for x, y in zip(a, b)), "/ 128")
