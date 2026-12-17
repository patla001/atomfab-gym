"""Figures from improved.json and hybrid_ring.json: improved.png and beam_map.png."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

from improved_agent import HERE, RULES
from atomfab_gym.environments.lattice import Lattice
from atomfab_gym.visualization.report_html import lattice_projection

BLUE, GREEN, RED, AMBER, ORANGE, VIOLET = "#257de0", "#008a17", "#d03b3b", "#f2a600", "#f47230", "#6a4ce2"
INK, MUTED, GRID, CARBON = "#1a1a1a", "#6b6b6b", "#e4e4e4", "#c9c9c9"
plt.rcParams.update({"font.size": 14, "axes.spines.top": False, "axes.spines.right": False, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": CARBON, "figure.facecolor": "white"})
RULE_TEXT = {"aim": "Simulator's rule", "landing": "Stricter rule"}


def spread(gaps, draws=4000):
    """Mean of gaps[maze, trial] and a 95% bootstrap interval, resampling mazes and then trials."""
    g, rng = np.array(gaps), np.random.default_rng(0)
    boot = [g[rng.integers(len(g), size=len(g))[:, None], rng.integers(g.shape[1], size=g.shape)].mean() for _ in range(draws)]
    return g.mean(), *np.percentile(boot, (2.5, 97.5))


def improved():
    """Three panels: completion against training shots, both damage rules, and the lead on unseen mazes."""
    load = lambda name: json.loads((HERE / name).read_text())
    rows, final, longer, saved = map(load, ("improved.json", "final.json", "longer.json", "../robustness.json"))
    ceiling = next(r for r in rows if r["kind"] == "ceiling")["results"]
    learners = [r for r in rows if r["kind"] == "learner"]
    transfer = [r for r in final if r["kind"] == "transfer" and r["tier"] != "ring"]
    # curve[rule, version, shots] = exact completion (%) of each seed, joined from the three result files
    curve = {}
    for rule in RULES:
        group = [r for r in learners if r["rule"] == rule]
        for name in ("submitted", "improved"):
            for s in group[0][name]:
                curve[rule, name, int(s)] = [100 * r[name][s] for r in group]
        curve[rule, "submitted", 12288] = [100 * r["value"] for r in final if r["kind"] == "old" and r["rule"] == rule]
        for s in ("4096", "12288"):
            curve[rule, "improved", int(s)] = [100 * r["improved"][s] for r in longer if r["rule"] == rule]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(20, 7))
    fig.subplots_adjust(left=.045, right=.985, top=.86, bottom=.2, wspace=.28)
    caption = lambda ax, text: ax.text(0, -.235, text, transform=ax.transAxes, color=MUTED, fontsize=13)

    # Panel a: mean line and seed range for each version, under the simulator's rule
    best = 100 * ceiling["aim"]["ceiling"]
    for name, color, text, marker in (("submitted", MUTED, "RL agent, first version", "s"), ("improved", BLUE, "RL agent, final", "o")):
        steps = sorted(s for r, n, s in curve if r == "aim" and n == name)
        v = [curve["aim", name, s] for s in steps]
        a.fill_between(steps, [min(x) for x in v], [max(x) for x in v], color=color, alpha=.16, linewidth=0)
        a.plot(steps, [np.mean(x) for x in v], color=color, linewidth=2.2, marker=marker, markersize=9, markeredgecolor="white", label=text)
    a.axhline(best, color=GREEN, linestyle="--", linewidth=1.8)
    a.text(96, best + .8, f"Best any controller can do: {best:.1f}%", color=GREEN, va="bottom", fontsize=14)
    a.set_xscale("log", base=2)
    a.set_xticks((96, 384, 1536, 12288), ("96", "384", "1,536", "12,288"))
    a.minorticks_off()
    a.set(ylim=(50, 90), xlabel="Training shots", ylabel="Completed builds (%)")
    a.set_title("More training shots reach the ceiling", loc="left", weight="bold", fontsize=18, pad=14)
    a.legend(loc="lower right", frameon=False, fontsize=14)
    caption(a, "Ring. Mean and range of 10 seeds. Axis starts at 50%.")

    # Panel b: one group of bars per damage rule. The best possible is a hollow dashed bar.
    names = (("graph", "Graph planner", CARBON), ("submitted", "First version", MUTED), ("improved", "Final RL agent", BLUE), ("ceiling", "Best possible", GREEN))
    for j, rule in enumerate(RULES):
        for i, (key, text, color) in enumerate(names):
            v = [100 * ceiling[rule][key]] if key in ("graph", "ceiling") else curve[rule, key, 1536 if key == "submitted" else 12288]
            x, hollow = j * 4.7 + i, key == "ceiling"
            b.bar(x, np.mean(v), width=.84, color="white" if hollow else color, edgecolor=color, linewidth=1.8 if hollow else 0,
                  linestyle="--" if hollow else "-", label=text if j == 0 else None)
            if len(v) > 1:
                b.vlines(x, min(v), max(v), color=INK, linewidth=1.6)
            b.text(x, max(v) + 1.5, f"{np.mean(v):.0f}", ha="center", weight="bold" if key == "improved" else "normal", fontsize=14)
    b.set_xticks([1.5, 6.2], ["Simulator's rule:\ndamage where it aims", "Stricter rule:\ndamage where it lands too"], fontsize=13)
    b.tick_params(axis="x", length=0)
    b.set(ylim=(0, 116), yticks=range(0, 101, 20), ylabel="Completed builds (%)")
    b.set_title("It adapts when the loophole closes", loc="left", weight="bold", fontsize=18, pad=14)
    b.legend(loc="upper left", frameon=False, ncols=2, fontsize=13, columnspacing=1, handlelength=1.2)
    caption(b, "Ring. First version: 1,536 shots. Final: 12,288. Lines: 10 seeds.")

    # Panel c: lead over the tuned graph planner on the unseen mazes, paired by trial. The planner given the
    # true odds ("mine" in robustness.json) and the RL agent trained on the ring only.
    for rule, y in (("aim", 1), ("landing", 0)):
        find = lambda row: next(m for m in saved["mazes"] if (m["tier"], m["maze"]) == (row["tier"], row["maze"]))["results" if rule == "aim" else "strict"]
        done = lambda m, name: 100 * np.array(m[name]["success"], float)
        planner = spread([done(find(r), "mine") - done(find(r), "tuned") for r in transfer])
        agent = spread([100 * np.array(r["results"][rule]["success"], float) - done(find(r), "tuned") for r in transfer])
        print(rule, "planner", np.round(planner, 1), "agent", np.round(agent, 1))
        for (mean, lo, hi), color, marker, dy, text in ((planner, MUTED, "s", -.14, "Planner: given the true odds"), (agent, BLUE, "o", .14, "RL agent: trained on the ring only")):
            c.hlines(y + dy, lo, hi, color=color, linewidth=2.6)
            c.scatter(mean, y + dy, color=color, marker=marker, s=120, edgecolor="white", linewidth=1.2, zorder=3, label=text if y else None)
            c.text(hi + .25, y + dy, f"{mean:+.1f}".replace("-", "−"), va="center", fontsize=14, weight="bold" if color == BLUE else "normal")
    c.axvline(0, ymax=.82, color=INK, linewidth=1)
    c.set_yticks([1, 0], [RULE_TEXT[r].replace(" ", "\n") for r in RULES], fontsize=13)
    c.tick_params(axis="y", length=0)
    c.set(ylim=(-.5, 1.9), xlim=(-8, 9), xlabel="Lead over a tuned graph planner (points)")
    c.grid(axis="x", color=GRID, linewidth=.8)
    c.set_axisbelow(True)
    c.set_title(f"It works on {len(transfer)} mazes it never saw", loc="left", weight="bold", fontsize=18, pad=14)
    handles, texts = c.get_legend_handles_labels()
    c.legend(handles[::-1], texts[::-1], loc="upper left", frameon=False, fontsize=13, handletextpad=.3, borderaxespad=0)
    caption(c, "150 paired trials per maze, 95% intervals.")
    fig.savefig(HERE / "improved.png", dpi=110)


def beam_map(rule="aim"):
    """Where each agent fires on the ring in the hybrid trials: exposure per site and where sheets were damaged."""
    load = lambda name: json.loads((HERE / name).read_text())
    data = {d["name"]: d for d in load("hybrid_ring.json") + load("hybrid_final.json") if d["rule"] == rule}
    xy, edges = lattice_projection(Lattice(4, 3))
    fig, axes = plt.subplots(1, 3, figsize=(15, 8.44))
    fig.subplots_adjust(left=.01, right=.99, top=.93, bottom=.19, wspace=.04)
    for ax, (key, text) in zip(axes, (("graph", "Graph planner"), ("submitted", "RL agent, first version"), ("final", "RL agent, final"))):
        trials = data[key]["trials"]
        # 48 sites on the 4 x 3 sheet. shots: mean exposure units aimed at each site per trial. hurt: damage count
        # at the landing site, or the aimed site when there was no stray swap.
        shots, hurt = np.zeros(48), np.zeros(48, int)
        for t in trials:
            for action, event, aimed, landed, units, _ in t["events"]:
                shots[aimed] += units / len(trials)
                if event == "damage":
                    hurt[landed if landed is not None else aimed] += 1
        ax.add_collection(LineCollection(xy[edges], colors=GRID, linewidths=2.5, zorder=0))
        ax.scatter(*xy.T, s=45, color=CARBON, zorder=1)
        ax.scatter(*xy.T, s=1500 * shots, color=AMBER, alpha=.55, linewidth=0, zorder=2)
        # Ring markers: target sites 15, 17, 29; fragile sites 6, 14, 18; locked site 16
        ax.scatter(*xy[[15, 17, 29]].T, s=260, facecolor="none", edgecolor=GREEN, linewidth=2.4, zorder=3)
        ax.scatter(*xy[[6, 14, 18]].T, s=230, marker="D", facecolor="none", edgecolor=ORANGE, linewidth=2.2, zorder=3)
        ax.scatter(*xy[[16]].T, s=210, marker="s", facecolor="none", edgecolor=VIOLET, linewidth=2.2, zorder=3)
        for s in np.flatnonzero(hurt >= 3):
            ax.annotate(str(hurt[s]), xy[s], xytext=(13, 11), textcoords="offset points", color=RED, weight="bold", fontsize=15, zorder=5)
        built, damaged = (sum(t[k] for t in trials) for k in ("success", "damaged"))
        ax.set_title(text, weight="bold", fontsize=17)
        ax.text(.5, -.02, f"{100 * built / len(trials):.0f}% built, {100 * damaged / len(trials):.0f}% damaged\n{np.mean([t['exposure'] for t in trials]):.1f} exposure units per trial", transform=ax.transAxes, ha="center", va="top", fontsize=14)
        ax.set_aspect("equal"); ax.margins(.07); ax.axis("off")
    mark = lambda **k: plt.Line2D([], [], linestyle="", **k)
    fig.legend(handles=[mark(marker="o", color=AMBER, alpha=.55, markersize=17, label="Beam exposure (bigger = more)"),
                        mark(marker="$12$", color=RED, markersize=15, label="Sheets damaged here (3 or more)"),
                        mark(marker="o", markerfacecolor="none", color=GREEN, markersize=13, markeredgewidth=2.2, label="Target"),
                        mark(marker="D", markerfacecolor="none", color=ORANGE, markersize=11, markeredgewidth=2, label="Fragile"),
                        mark(marker="s", markerfacecolor="none", color=VIOLET, markersize=11, markeredgewidth=2, label="Locked")],
               loc="lower center", ncols=5, frameon=False, fontsize=14, bbox_to_anchor=(.5, 0))
    fig.savefig(HERE / "beam_map.png", dpi=130)


if __name__ == "__main__":
    improved()
    beam_map("aim")
