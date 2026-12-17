"""Animate recorded trials side by side: random, the graph planner, the learning agent and the optimal planner.

    python animate_results.py path/to/report.json --trials 2 6 1
    python animate_results.py hard.json --maze sealed-0 --trials 0 1 2 --out comparison_hard

The first form replays the exact recorded frames, with no new simulation. `report.json` is in the downloaded ZIP.
The second trains and evaluates on a maze from robustness_study.py, saves the report, then animates it.
Add --list to print how each trial ended. Writes a GIF, plus a MOV when ffmpeg is installed.
"""
import argparse
import json
import shutil
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from PIL import Image

from atomfab_gym.environments.lattice import Lattice
from atomfab_gym.visualization.report_html import lattice_projection

PANELS = (("random", "Worst", "Random"), ("planner", "Better", "Graph planner"),
          ("learned", "Learned", "My RL agent"), ("policy", "Optimal", "My planner"))
MINE = ("learned", "policy")
BLUE, GREEN, RED, AMBER, ORANGE, VIOLET = "#257de0", "#008a17", "#d03b3b", "#f2a600", "#f47230", "#6a4ce2"
CARBON, INK, MUTED, GRID = "#c9c9c9", "#191919", "#666666", "#e6e6e6"
FPS, STEP, SIZE = 20, 16, (1280, 720)  # frames per second, frames per beam action, pixels


def shown(report):
    """Panels with recorded runs. Reports made before the learning agent was added have three."""
    return [p for p in PANELS if p[0] in report["runs"]]


def outcome(run):
    m = run["metrics"]
    if m["exact_completion"]:
        return "✓ Built", GREEN
    return ("✗ Damaged", RED) if m["damage_events"] else ("✗ Out of budget", MUTED)


def describe(frame, fragile):
    event = frame["event"]
    if event == "unintended":
        return "Stray swap" + (" onto a fragile site" if frame["landing"] in fragile else "")
    return {"initial": "Start", "exchange": "Swapped as aimed", "miss": "Missed", "damage": "Damage"}.get(event, event)


class Panel:
    def __init__(self, ax, name, rank, label, report, xy, edges):
        self.ax, self.name, self.rank, self.label, self.report, self.xy = ax, name, rank, label, report, xy
        s = report["declaration"]["structure"]
        self.fragile = set(s["sensitive"])
        self.bond = np.linalg.norm(xy[edges[0, 0]] - xy[edges[0, 1]])
        ax.add_collection(LineCollection(xy[edges], colors=GRID, linewidths=2, zorder=0))
        ax.scatter(*xy.T, s=75, color=CARBON, zorder=1)
        ax.scatter(*xy[s["target"]].T, s=330, facecolor="none", edgecolor=GREEN, linewidth=2.2, zorder=2)
        ax.scatter(*xy[s["sensitive"]].T, s=230, marker="D", facecolor="none", edgecolor=ORANGE, linewidth=1.8, zorder=2)
        ax.scatter(*xy[s["protected"]].T, s=210, marker="s", facecolor="none", edgecolor=VIOLET, linewidth=1.8, zorder=2)
        self.beam = ax.scatter([], [], color=AMBER, zorder=3, linewidths=0)
        self.silicon = ax.scatter([], [], s=150, color=BLUE, edgecolor="white", linewidth=1.5, zorder=4)
        self.cross = ax.scatter([], [], s=330, marker="x", color=RED, linewidth=4, zorder=5)
        ax.set(aspect="equal")
        ax.margins(.08)
        ax.axis("off")
        ax.set_title(f"{rank}\n{label}", fontsize=15, weight="bold", color=INK, pad=8)
        self.event = ax.text(.5, -.05, "", transform=ax.transAxes, ha="center", va="top", fontsize=13, color=INK)
        self.cost = ax.text(.5, -.14, "", transform=ax.transAxes, ha="center", va="top", fontsize=11.5, color=MUTED)

    def load(self, trial):
        self.run = self.report["runs"][self.name][trial]

    def draw(self, step, phase):
        """Show beam action `step`; `phase` runs from 0 (aiming) to 1 (settled)."""
        frames = self.run["frames"]
        last = len(frames) - 1
        if step > last:
            step, phase = last, 1.
        now, before = frames[step], frames[max(step - 1, 0)]
        move = np.clip((phase - .4) / .4, 0, 1)
        move = move * move * (3 - 2 * move)
        a, b = (self.xy[f["sites_by_slot"]] for f in (before, now))
        # The sheet is periodic, so a swap across its edge jumps to the other side.
        wraps = np.linalg.norm(b - a, axis=1) > 1.5 * self.bond
        self.silicon.set_offsets(np.where(wraps[:, None], b if move >= .5 else a, a + (b - a) * move))
        hidden = np.empty((0, 2))
        aiming = step > 0 and phase < .8
        self.beam.set_offsets(self.xy[[now["requested_site"]]] if aiming else hidden)
        if aiming:
            self.beam.set_sizes([350 + 300 * now["step_exposure"]])
            self.beam.set_alpha(.55 * min(1, phase / .2) * min(1, (.8 - phase) / .2))
        damaged = now["event"] == "damage" and phase >= .4
        self.cross.set_offsets(self.xy[[now["requested_site"]]] if damaged else hidden)
        done = step == last and phase >= .8
        text, color = outcome(self.run) if done else (describe(now, self.fragile), INK) if phase >= .4 else ("Aiming", MUTED)
        if wraps.any() and not done and phase >= .4:
            text = text.split(" ")[0].replace("Stray", "Stray swap") + " around the edge"
        self.event.set(text=text, color=color, weight="bold" if done else "normal", fontsize=16 if done else 12)
        current = now if phase >= .4 else before
        budget = self.report["declaration"]["settings"]
        self.cost.set_text(f"Action {step}/{budget['actions']} · exposure {current['exposure']}/{budget['exposure']}")


def scenes(report, trials, note):
    """Yield RGB frames."""
    s = report["declaration"]["structure"]
    xy, edges = lattice_projection(Lattice(s["nx"], s["ny"]))
    controllers = shown(report)
    fig, axes = plt.subplots(1, len(controllers), figsize=(SIZE[0] / 100, SIZE[1] / 100), dpi=100)
    fig.subplots_adjust(left=.02, right=.98, top=.78, bottom=.24, wspace=.06)
    heading = fig.text(.5, .94, "", ha="center", va="center", fontsize=19, weight="bold", color=INK)
    handles = [plt.Line2D([], [], ls="", marker=m, ms=ms, mfc=face, mec=edge, mew=1.8, label=text) for m, ms, face, edge, text in (
        ("o", 11, BLUE, "white", "Silicon"), ("o", 13, "none", GREEN, "Target"), ("D", 10, "none", ORANGE, "Fragile"),
        ("s", 11, "none", VIOLET, "Locked"), ("o", 15, "#fadb99", "none", "Beam aim (bigger = stronger)"))]
    fig.legend(handles=handles, loc="lower center", ncols=5, frameon=False, fontsize=12, bbox_to_anchor=(.5, .015))
    panels = [Panel(ax, *info, report, xy, edges) for ax, info in zip(axes, controllers)]

    def grab():
        fig.canvas.draw()
        return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()

    for number, trial in enumerate(trials, 1):
        heading.set_text(f"{s['name']} · example {number} of {len(trials)} · same start for all")
        for p in panels:
            p.load(trial)
            p.draw(0, 1.)
        still = grab()
        yield from [still] * FPS
        for step in range(1, max(len(p.run["frames"]) for p in panels)):
            for tick in range(1, STEP + 1):
                for p in panels:
                    p.draw(step, tick / STEP)
                yield grab()
        yield from [grab()] * (2 * FPS)
    plt.close(fig)
    yield from [summary(report, note)] * (5 * FPS)


def summary(report, note):
    from atomfab_gym.evaluation.beam_experiment import probability_summary
    fig, ax = plt.subplots(figsize=(SIZE[0] / 100, SIZE[1] / 100), dpi=100)
    fig.subplots_adjust(left=.27, right=.90, top=.78, bottom=.22)
    n = len(report["runs"]["policy"])
    for y, (name, rank, label) in enumerate(shown(report)[::-1]):
        stats = probability_summary([r["metrics"]["exact_completion"] if r["metrics"]["valid"] else None
                                     for r in report["runs"][name]])
        low, high = (100 * v for v in stats["wilson95"])
        rate = 100 * stats["probability"]
        ax.barh(y, rate, height=.45, color=BLUE if name in MINE else CARBON)
        ax.plot([low, high], [y, y], color=INK, linewidth=2)
        ax.text(high + 1.5, y, f"{rate:.0f}%", va="center", fontsize=22, weight="bold", color=INK)
        ax.text(-2, y, f"{rank} · {label}", ha="right", va="center", fontsize=16, color=INK)
    ax.set(xlim=(0, 100), yticks=[], xlabel="Builds completed (%)")
    ax.xaxis.label.set(size=13, color=MUTED)
    ax.tick_params(length=0, colors=MUTED, labelsize=12)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    fig.text(.5, .90, f"{report['declaration']['structure']['name']} · all {n} trials", ha="center", fontsize=24, weight="bold", color=INK)
    fig.text(.5, .04, f"Lines show 95% intervals. Where they overlap, the order can be chance.\n{note}",
             ha="center", fontsize=13, color=MUTED)
    fig.canvas.draw()
    image = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return image


def maze_report(name, path, episodes):
    """Evaluate on one study maze with hybrid JAX MD and save the report in the notebook's format.

    The RL agent comes from fabrication.zip beside this script. It never trained on the maze. The planner
    reads the published probabilities and trains on the maze to fit the reward.
    """
    import os
    from io import BytesIO
    from zipfile import ZipFile
    from robustness_study import TRAIN_STEPS, TIERS, environment, make_maze, shaped
    from planning_agent import PlanningAgent, evaluate_parallel
    from atomfab_gym.evaluation.policy import EvaluationPlan
    tier, number = name.rsplit("-", 1)
    design, settings = make_maze(tier, int(number))
    with environment(tier, int(number), shaped, "hybrid") as env:
        planner = PlanningAgent.train(env, steps=TRAIN_STEPS, seed=17)
        obs, _ = env.reset(seed=17)
    saved = BytesIO(ZipFile(Path(__file__).resolve().parent / "fabrication.zip").read("learned-agent.npz"))
    learner = PlanningAgent.load(saved).plan_for(obs)
    report = evaluate_parallel(EvaluationPlan(design, settings, episodes=episodes, manual=False, backend="hybrid"),
                               planner, comparators={"learned": learner}, seed=20261216,
                               baselines=("random", "planner"), workers=min(4, os.cpu_count() or 1))
    report["declaration"]["structure"]["name"] = f"{TIERS[tier][0]}, maze {int(number) + 1}"
    path.write_text(json.dumps(report), encoding="utf8")
    return report


def gif_palette():
    """Ramps from white to each color in the figure, so the GIF keeps every color distinct."""
    colors = np.array([matplotlib.colors.to_rgb(c) for c in
                       (BLUE, GREEN, RED, AMBER, ORANGE, VIOLET, CARBON, INK, MUTED, GRID)])
    ramps = 1 + (colors[:, None] - 1) * np.linspace(0, 1, 25)[None, :, None]
    image = Image.new("P", (1, 1))
    image.putpalette((255 * ramps.reshape(-1, 3)).round().astype(np.uint8).tobytes())
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("report", type=Path)
    parser.add_argument("--trials", type=int, nargs="+", help="trial numbers, counted from 0 (default: the first three)")
    parser.add_argument("--out", type=Path, default=Path("comparison"), help="output name without an extension")
    parser.add_argument("--maze", help="create the report from a study maze such as sealed-0, unless it exists")
    parser.add_argument("--episodes", type=int, default=128, help="trials to run with --maze")
    parser.add_argument("--list", action="store_true", help="print how each trial ended, then stop")
    args = parser.parse_args()
    if args.maze and not args.report.exists():
        maze_report(args.maze, args.report, args.episodes)
    report = json.loads(args.report.read_text(encoding="utf8"))
    if len(shown(report)) < 2:
        parser.error("the report has no controllers to compare")
    if args.list:
        for trial in range(len(report["runs"]["policy"])):
            print(trial, *(f"{name}: {outcome(report['runs'][name][trial])[0]} in {report['runs'][name][trial]['metrics']['actions']}"
                           for name, *_ in shown(report)), sep="  ")
        return
    count = len(report["runs"]["policy"])
    note = ("The examples were hand-picked to show different outcomes." if args.trials
            else "The examples are the first trials in the report.")
    args.trials = args.trials or list(range(min(3, count)))
    if not all(0 <= t < count for t in args.trials):
        parser.error(f"trials must be between 0 and {count - 1}")

    movie = None
    if shutil.which("ffmpeg"):
        movie = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                  "-s", f"{SIZE[0]}x{SIZE[1]}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "18",
                                  "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.out.with_suffix(".mov"))],
                                 stdin=subprocess.PIPE)
    small, palette = [], gif_palette()
    for i, frame in enumerate(scenes(report, args.trials, note)):
        if movie:
            movie.stdin.write(frame.tobytes())
        if i % 2 == 0:  # the GIF plays at half the frame rate and 75% of the size
            image = Image.fromarray(frame).resize((960, 540), Image.LANCZOS)
            small.append(image.quantize(palette=palette, dither=Image.Dither.NONE))
    small[0].save(args.out.with_suffix(".gif"), save_all=True, append_images=small[1:],
                  duration=2000 // FPS, loop=0, optimize=False)
    print("Wrote", args.out.with_suffix(".gif"))
    if movie:
        movie.stdin.close()
        if movie.wait():
            raise SystemExit("ffmpeg failed")
        print("Wrote", args.out.with_suffix(".mov"))
    else:
        print("Install ffmpeg to get the .mov too")


if __name__ == "__main__":
    main()
