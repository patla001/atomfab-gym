"""Edge cases for silicon patterns in carbon, with the RL agent saved in fabrication.zip and no new training.

    python edge_cases.py      # writes edge_cases.json

128 paired trials per case in hybrid JAX MD. "rl" is the saved agent, "known" the same planning with the published
odds, "graph" the supplied graph planner. For the other beam table, "retrained" fires 12,288 new shots under it.
"""
import json, sys, time
import tempfile
from pathlib import Path
from zipfile import ZipFile
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np
from atomfab_gym import StructureDesign, RunSettings, FabricationEnv, legal_actions, silicon_sites
from atomfab_gym.environments.lattice import Lattice
from atomfab_gym.agents.reference import baseline

HERE = Path(__file__).resolve().parent
# Unpack the saved agent code and learned odds from fabrication.zip into a temporary folder and import them
SAVED = tempfile.TemporaryDirectory()
with ZipFile(HERE.parent / "fabrication.zip") as archive:
    for item in ("planning_agent.py", "learned-agent.npz"):
        archive.extract(item, SAVED.name)
sys.path.insert(0, SAVED.name)
from planning_agent import PlanningAgent, plan_rewards

# Neighbor lists on the 4 x 3 sheet. nb(i, ...) gives the neighbors of site i, leaving out the listed sites.
N = [list(map(int, r)) for r in Lattice(4, 3).neighbors]
nb = lambda i, *no: [j for j in N[i] if j not in no]
RS = RunSettings
a, b = 29, N[29][0]
ring = dict(target=(15, 17, 29), protected=(16,))
# Each case: (pattern, run settings). StructureDesign(name, nx, ny, target sites, protected=locked sites,
# sensitive=fragile sites). RunSettings(...) holds the run limits; "stochastic" selects the other beam table.
CASES = {
 "One Si": (StructureDesign("c", 4, 3, (17,), protected=(16,), sensitive=tuple(nb(17, 16))), RS(4, 24, 36)),
 "Two bonded Si": (StructureDesign("c", 4, 3, (a, b), protected=(nb(b, a)[0],), sensitive=tuple(nb(a, b))), RS(4, 24, 36)),
 "Filled cluster, 4 Si": (StructureDesign("c", 4, 3, (a, *N[a])), RS(4, 24, 36)),
 "Full hexagon, 6 Si (preset)": (StructureDesign("c", 5, 4, (22, 23, 37, 38, 39, 40), protected=(2, 3), sensitive=(16, 21)), RS(4, 32, 55)),
 "Wraps around the edge (preset)": (StructureDesign("c", 3, 2, (0, 1, 7), protected=(6,), sensitive=(3, 4)), RS(2, 18, 32)),
 "Bent trimer (preset)": (StructureDesign("c", 3, 2, (2, 3, 12), protected=(6,), sensitive=(4, 11)), RS(2, 18, 32)),
 "Target sites are fragile": (StructureDesign("c", 4, 3, **ring, sensitive=(15, 17, 29)), RS(4, 24, 36)),
 "Other beam table, my ring": (StructureDesign("c", 4, 3, **ring, sensitive=(6, 14, 18)), RS(4, 24, 36, "stochastic")),
 "Other beam table, two islands (preset)": (StructureDesign("c", 3, 3, (4, 5, 24, 25), protected=(8, 9), sensitive=(20, 21)), RS(3, 20, 35, "stochastic")),
}
TRIALS = 128

def run(policy, design, settings, backend="hybrid"):
    """Play TRIALS builds from fixed seeds. Each: (completed, last event, shots, exposure used)."""
    env, out = FabricationEnv(design, settings, backend=backend), []
    for t in range(TRIALS):
        obs, _ = env.reset(seed=777000 + t); seen = []
        while True:
            obs, _, done, cut, info = env.step(policy(obs)); seen.append(info["event"])
            if done or cut: break
        out.append((bool(info["success"]), seen[-1], len(seen), int(settings.exposure - obs["budget"][1])))
    return out

def job(name):
    """Plan for one case with the saved odds and with the published odds, then play all agents in hybrid JAX MD."""
    t0 = time.time(); design, settings = CASES[name]
    obs, _ = FabricationEnv(design, settings, backend="fast").reset(seed=1)
    # The saved agent plans for this new pattern with no new shots
    old = PlanningAgent.load(Path(SAVED.name) / "learned-agent.npz"); rl = old.plan_for(obs)
    # Same planning and reward weights, but with the odds given in the observation
    known, = plan_rewards(obs, [rl.weights])
    agents = {"rl": rl, "known": known, "graph": baseline("planner")}
    extra = {}
    if settings.scenario == "stochastic":  # 12,288 new shots on the ring with the other beam table
        d, s = CASES["Other beam table, my ring"]
        new = PlanningAgent.learn(FabricationEnv(d, s, backend="fast"), steps=12288, seed=17)
        agents["retrained"] = new.plan_for(obs)
        extra = dict(learned=np.round(new.info["learned_rates"], 3).tolist(), rule=new.info["landing_rule"])
    res = {k: run(p, design, settings) for k, p in agents.items()}
    return dict(name=name, layouts=rl.info["layouts"], every=rl.info["every_layout"], res=res, sec=time.time() - t0, **extra)

if __name__ == "__main__":
    # One job per case. A failed case is reported and skipped. Each line prints completions, damage and mean exposure.
    with ProcessPoolExecutor(5, mp_context=get_context("spawn")) as pool:
        futs = {n: pool.submit(job, n) for n in CASES}
        done = []
        for n, f in futs.items():
            try: r = f.result(); done.append(r)
            except Exception as e: print(n, "FAILED", type(e).__name__, e); continue
            print(f"{n:40s} layouts {r['layouts']:6d} all={r['every']} " + "  ".join(
                f"{k} {sum(x[0] for x in v)}/{TRIALS} dmg {sum(x[1]=='damage' for x in v)} exp {np.mean([x[3] for x in v]):.1f}" for k, v in r["res"].items()), f"{r['sec']:.0f}s",
                "odd events:", sorted({x[1] for v in r["res"].values() for x in v} - {"exchange", "unintended", "damage", "miss"}), flush=True)
            if "learned" in r: print("   learned", r["learned"], "rule", r["rule"])
    (HERE / "edge_cases.json").write_text(json.dumps(done))
