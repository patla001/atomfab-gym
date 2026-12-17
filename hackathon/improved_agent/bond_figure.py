"""Draws bond_ideas.png from the saved results of paper_agents.py, few_shots.py and bond_ideas.py."""
import json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
# Saved results of the three studies
HERE = Path(__file__).resolve().parent
load = lambda n: json.loads((HERE / n).read_text())
paper, few, bond = load("paper_agents.json"), load("few_shots.json"), load("bond_ideas.json")
BLUE, GRAY, INK = "#257DE0", "#A9B2BE", "#171C24"
# Left panel: exact completion under the other beam table, one value per learning run
learn = [x["curve"]["128"] for x in paper["learning"] if x["world"] == "other beam table"]
exact = paper["exact"]["other beam table"]
pick = lambda way: [x["done"] for x in bond["confirm"] if x["way"] == way]
left = [("No new learning", [exact["once"][0]]), ("Learns while building", learn),
        ("Posterior sampling", [x["final"] for x in few["psrl"] if x["world"] == "other beam table"]),
        ("Forget, 384 even test shots", [x["scratch"] for x in few["tests"] if x["world"] == "other beam table" and x["shots"] == 384]),
        ("Keep, 384 even test shots", pick("even")), ("Keep, 384 task-aware test shots", pick("aware"))]
# Right panel: share of 128 hybrid builds completed (trial column 0 is 'completed').
# 'old' holds the agents from paper_agents.py, 'hyb' the four runs per setup from bond_ideas.py.
old = {x["name"]: 100 * np.array(x["trials"], float)[:, 0].mean() for x in paper["hybrid"] if x["kind"] == "ring" and x["where"] == "stochastic"}
hyb = lambda way: [100 * np.array(x["trials"], float)[:, 0].mean() for x in bond["hybrid"] if (x["way"], x["shots"]) == (way, 384)]
right = [("No new learning", [old["once"]]), ("Learns while building", [old["continuing"]]), ("Graph planner, true odds", [old["graph"]]),
         ("Keep, 384 even test shots", hyb("even")), ("Keep, 384 task-aware test shots", hyb("aware"))]
# One horizontal bar per setup at its mean, with a dot per run. The task-aware setup is drawn in blue.
fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.6), layout="constrained")
for ax, rows, scale, title in ((axes[0], left, 100, "Exact average (dot: one learning run)"), (axes[1], right, 1, "Hybrid JAX MD (dot: 128 builds)")):
    for i, (name, values) in enumerate(rows):
        v = scale * np.array(values); best = "task-aware" in name
        ax.barh(i, v.mean(), height=.6, color=BLUE if best else GRAY, zorder=2)
        if len(v) > 1: ax.scatter(v, np.full(len(v), i) + np.linspace(-.16, .16, len(v)), s=13, color=INK, zorder=3)
        ax.text(max(v.max(), v.mean()) + .6, i, f"{v.mean():.1f}", va="center", fontsize=12, weight="bold" if best else "normal", color=INK)
    ax.set(yticks=range(len(rows)), xlim=(50, 92)); ax.set_yticklabels([r[0] for r in rows], fontsize=11.5); ax.invert_yaxis()
    ax.set_title(title, fontsize=13, weight="bold", loc="left", color=INK); ax.spines[:].set_visible(False); ax.tick_params(length=0); ax.grid(axis="x", color="#E3E7EC", zorder=0)
    ax.set_xlabel("Completed builds (%), axis starts at 50", fontsize=11)
# Dashed line: the best completion possible with the true odds
best = 100 * exact["best possible"][0]; axes[0].axvline(best, color=INK, ls="--", lw=1.2, zorder=4); axes[0].text(best + .5, -.25, f"best possible {best:.1f}", fontsize=10, color=INK)
fig.savefig(HERE / "bond_ideas.png", dpi=150)
