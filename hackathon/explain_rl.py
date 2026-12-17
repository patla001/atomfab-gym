"""Explain the RL agent in one animation: how it learns, why simulation helps, what it does better and what it costs.

    python explain_rl.py                       # reads fabrication.zip, writes explainer.gif, .mov and .png
    python explain_rl.py --scenes 3 5 --out duel
    python explain_rl.py --slide --out learning  # scene 1 alone, sized for a slide

Scene 1 repeats the agent's real training shots and checks that they give the odds stored in fabrication.zip.
The other scenes show trials recorded by the notebook. Completion
rates on new sheets come from 1,000 fresh starts per sheet, saved by improved_agent/paper_agents.py. Scenes 3 and 5 were picked to show one win and one loss.
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# Colors, frame rate, the Sheet panel and the GIF palette come from animate_transfer.py.
from animate_transfer import AMBER, BLUE, CARBON, FPS, GREEN, GRID, INK, MUTED, ORANGE, RED, VIOLET, Sheet, gif_palette
from atomfab_gym import FabricationEnv, RunSettings, StructureDesign, silicon_sites

WIN, LOSS = 6, 1  # evaluation trials shown in scenes 3 and 5
NAMES = {"exchange": "Swap", "unintended": "Stray swap", "miss": "Miss", "damage": "Damage"}


class Recorder:
    """Pass-through environment that keeps each training shot."""

    def __init__(self, env):
        self.env, self.shots = env, []

    def reset(self, **options):
        """Reset the wrapped environment and remember the observation."""
        self.obs, info = self.env.reset(**options)
        return self.obs, info

    def step(self, action):
        """Take one step and record the shot: action, event, aimed site, and silicon sites before and after."""
        before, sites = self.obs, silicon_sites(self.obs)
        result = self.env.step(action)
        self.obs, info = result[0], result[4]
        # `several`: the action mask allows more than one choice in this action's group of nine.
        several = before["action_mask"].reshape(-1, 3, 3)[action // 9].any(axis=1).sum() > 1
        # `fragile`: the aimed site's damage chance at the lowest dose is above 10%. `units` is the dose, 0 to 2.
        site = info["requested_site"]
        self.shots.append(dict(action=int(action), event=info["event"], requested_site=int(site), before=list(map(int, sites)),
                               sites_by_slot=list(map(int, silicon_sites(self.obs))), several=bool(several),
                               fragile=int(before["site_rates"][site, 0, 2] > .1), units=action % 3))
        return result


def load(path):
    """Unpack the agent code and weights from the ZIP, and read the report, transfer and training files."""
    with ZipFile(path) as archive, TemporaryDirectory() as folder:
        for name in ("planning_agent.py", "learned-agent.npz"):
            archive.extract(name, folder)
        sys.path.insert(0, folder)
        import planning_agent
        sys.path.pop(0)
        agent = planning_agent.PlanningAgent.load(Path(folder) / "learned-agent.npz")
        report, transfer, training = (json.loads(archive.read(n)) for n in ("report.json", "transfer.json", "training.json"))
    return planning_agent, agent, report, transfer, training


def environment(report):
    """Rebuild the fast environment from the report. Returns (environment, structure)."""
    s, r = report["declaration"]["structure"], report["declaration"]["settings"]
    design = StructureDesign(**{k: s[k] for k in ("name", "nx", "ny", "target", "protected", "sensitive")})
    return FabricationEnv(design, RunSettings(**r), backend="fast"), s


def training_shots(module, agent, report, training):
    """Repeat the agent's training with a Recorder, check that it matches the saved agent, and return the shots."""
    env = Recorder(environment(report)[0])
    again = module.PlanningAgent.learn(env, steps=training["learner"]["steps"], seed=training["seed"])
    if not np.allclose(again.info["learned_rates"], agent.info["learned_rates"]):
        raise RuntimeError("The repeated training does not match the saved agent")
    return env.shots


def chances(module, agent, report, trial):
    """The agent's own estimate of finishing, before the first shot and after each one."""
    obs, _ = environment(report)[0].reset(seed=0)
    model, out = module._Model(obs, 20_000, None), []
    for frame in report["runs"]["learned"][trial]["frames"]:
        # Damage scores 0 and the finished layout 1; otherwise plan again with the actions and beam left.
        layout = tuple(sorted(frame["sites_by_slot"]))
        if frame.get("event") == "damage":
            out.append(0.)
        elif layout == tuple(sorted(model.target)):
            out.append(1.)
        else:
            model.horizon, model.budget = (int(frame.get(k, full)) for k, full in (("remaining_actions", 24), ("remaining_exposure", 36)))
            plan = module._plan_with(model, obs, agent.weights, agent.info)
            out.append(float(plan.completion[plan.index[layout]]))
    return out


class Panel(Sheet):
    """One sheet with the outcome of its current shot below it."""

    def __init__(self, ax, title, structure, frames, scale=1., color=INK, ending=None, size=17):
        super().__init__(ax, title, structure, frames, 0., 1, scale, False)
        ax.set_title(title, fontsize=size, weight="bold", color=color, pad=8)
        self.cross = ax.scatter([], [], marker="X", s=420 * self.size, color=RED, edgecolor="white", linewidth=1.5, zorder=6)
        self.ending, self.note_size = ending, 14
        self.event.set(fontsize=16)
        self.note.set(fontsize=14)

    def draw(self, step, x):
        """Like Sheet.draw, but also marks damage and labels each shot with its number and event."""
        if step >= len(self.frames):
            return self.beam.set_sizes([0])
        super().draw(step, x)
        now, last = self.frames[step], step == len(self.frames) - 1
        hurt, shown = now["event"] == "damage", x > .55
        if hurt and shown:
            self.cross.set_offsets(self.xy[[now["requested_site"]]])
        text, color = f"Shot {step}: {NAMES[now['event']]}" if shown else f"Shot {step}", RED if hurt and shown else INK
        if last and x > .8:
            text, color = ("✗ Damaged", RED) if hurt else ("✓ Built", GREEN)
        self.event.set(text=text, color=color, fontsize=20 if last and x > .8 else 16, weight="bold" if last and x > .8 else "normal")
        self.note.set_text(self.ending if self.ending and last and x > .8 else "")


def canvas(number, kind, color, title):
    """Blank 1280x720 figure with a numbered scene tag and a title. Returns (figure, caption text)."""
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    fig.text(.035, .935, f"{number}  {kind}", fontsize=17, weight="bold", color="white", va="center",
             bbox=dict(boxstyle="round,pad=.45", facecolor=color, edgecolor="none"))
    fig.text(.195, .935, title, fontsize=25, weight="bold", color=INK, va="center")
    return fig, fig.text(.035, .855, "", fontsize=18, color=INK, va="center")


def legend(fig, column=False):
    """Add the marker legend: a row at the bottom, or a column when `column` is true."""
    marks = (("o", 11, BLUE, "white", "Silicon"), ("o", 14, "none", GREEN, "Target"), ("D", 11, "none", ORANGE, "Fragile"),
             ("s", 12, "none", VIOLET, "Locked"), ("o", 17, "#fadb99", "none", "Beam aim (bigger = stronger)"))
    handles = [plt.Line2D([], [], ls="", marker=m, ms=ms, mfc=f, mec=e, mew=2, label=t) for m, ms, f, e, t in marks]
    if column:
        handles[-1].set_label("Beam aim")
        fig.legend(handles=handles, loc="center left", frameon=False, fontsize=16, labelspacing=.9, bbox_to_anchor=(.30, .5))
        return
    fig.legend(handles=handles, loc="lower center", ncols=5, frameon=False, fontsize=14, handletextpad=.2, columnspacing=1.6, bbox_to_anchor=(.5, .0))


def grab(fig):
    """Render the figure and return it as an RGB array."""
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()


def scene_learn(shots, agent, report, slide=False):
    """Scene 1: replay the first training episode, then fast-forward, while bars show the odds learned so far."""
    env, structure = environment(report)
    obs, _ = env.reset(seed=0)
    # One ordinary and one fragile site; `truth` holds their true swap odds at 1, 2 and 3 units.
    fragile, ordinary = structure["sensitive"][0], next(i for i in range(len(obs["protected"])) if i not in structure["sensitive"])
    truth = 100 * np.concatenate((obs["site_rates"][ordinary, :, 0], obs["site_rates"][fragile, :, 0]))
    # Slide mode is a short, wide figure without the scene heading.
    if slide:
        fig = plt.figure(figsize=(12.3, 4.1), dpi=100)
        caption = fig.text(.15, .955, "", fontsize=18, weight="bold", color=INK, ha="center", va="center")
    else:
        fig, caption = canvas(1, "LEARN", BLUE, "It fires test shots and counts what happens")
    slow = next(i for i, s in enumerate(shots) if s["event"] == "damage") + 1  # the first training episode
    first = [dict(sites_by_slot=shots[0]["before"]), *shots[:slow]]
    panel = Panel(fig.add_axes((.0, .12, .30, .78) if slide else (.03, .16, .40, .62)), "", structure, first)
    ax = fig.add_axes((.625, .09, .355, .72) if slide else (.625, .2, .335, .52))
    bars = ax.barh(range(6), np.full(6, 25.), height=.62, color=BLUE, zorder=2)
    ax.scatter(truth, range(6), marker="|", s=620, color=INK, linewidth=3, zorder=3)
    ax.set(yticks=range(6), xlim=(0, 100), ylim=(5.6, -.6), xticks=(0, 25, 50, 75, 100))
    ax.set_yticklabels([f"{kind}, {u} unit{'s' * (u > 1)}" for kind in ("Ordinary", "Fragile") for u in (1, 2, 3)], fontsize=14)
    ax.tick_params(axis="x", labelsize=13, colors=MUTED)
    ax.tick_params(length=0)
    ax.grid(axis="x", color=GRID, zorder=0)
    ax.spines[:].set_visible(False)
    fig.text(.49, .94 if slide else .785, "Chance that a shot swaps as aimed (%)", fontsize=18 if slide else 16, weight="bold", color=INK)
    fig.text(.49, .865 if slide else .742, "Blue: learned so far.  Black: true odds, hidden from the agent." if slide else
             "Blue bar: learned so far.  Black line: true odds, hidden from the agent.", fontsize=14 if slide else 13, color=MUTED)
    legend(fig, slide)
    # Count outcomes per (fragile, units, event), starting at 0.5 each. The bars show the share of swaps.
    count = np.full((2, 3, 4), .5)
    running = []
    for s in shots:
        if s["several"]:
            count[s["fragile"], s["units"], ("exchange", "unintended", "damage", "miss").index(s["event"])] += 1
        running.append(100 * count[..., 0] / count.sum(axis=2))

    def bar(n):
        """Set the bars and caption to the odds learned after `n` training shots."""
        for rect, value in zip(bars, (np.full(6, 25.) if n == 0 else running[n - 1].ravel())):
            rect.set_width(value)
        caption.set_text(f"Training shots: {n:,}")

    bar(0)
    yield from [grab(fig)] * 10
    # Play the first episode shot by shot; the bars update partway through each shot.
    for step in range(1, slow + 1):
        for tick in range(1, 13):
            panel.draw(step, tick / 12)
            if tick == 8:
                bar(step)
            yield grab(fig)
    panel.cross.remove()
    panel.beam.set_sizes([0])
    panel.event.set(text="Faster from here", color=MUTED, fontsize=16, weight="normal")
    # Then jump through the remaining shots on a log scale in 80 frames.
    for i, n in enumerate(np.geomspace(slow + 1, len(shots), 80).astype(int)):
        bar(n)
        if i % 4 == 0:  # change the sheet five times a second, so it does not flicker
            panel.atoms.set_offsets(panel.xy[shots[n - 1]["sites_by_slot"]])
        yield grab(fig)
    bar(len(shots))
    panel.event.set(text="Done. Now it can plan", color=BLUE, weight="bold")
    yield from [grab(fig)] * 34
    plt.close(fig)


def scene_why(shots, report):
    """Three short answers, counted from this run."""
    fig, _ = canvas(2, "SIMULATE", BLUE, "Why practice in a simulation first?")
    damaged, trials = sum(s["event"] == "damage" for s in shots), len(report["runs"]["learned"])
    rows = ((len(shots), BLUE, "Practice is cheap", "test shots, and no microscope time"),
            (damaged, RED, "Mistakes are safe", "damaged sheets in training, none of them real"),
            (trials, GREEN, "Tests are fair", "trials, with the same starts for every controller"))
    texts = []
    for i, (total, color, head, detail) in enumerate(rows):
        y = .72 - .205 * i
        number = fig.text(.33, y, "", fontsize=50, weight="bold", color=color, ha="right", va="center")
        texts.append((number, fig.text(.375, y + .038, "", fontsize=25, weight="bold", color=INK, va="center"),
                      fig.text(.375, y - .032, "", fontsize=19, color=MUTED, va="center")))
    note = fig.text(.5, .085, "", fontsize=17, color=INK, ha="center", va="center")
    # Reveal one row at a time: the number counts up over 15 frames, then holds.
    for (total, color, head, detail), (number, title, line) in zip(rows, texts):
        title.set_text(head)
        line.set_text(detail)
        for x in np.linspace(0, 1, 16)[1:]:
            number.set_text(f"{round(total * (1 - (1 - x) ** 3)):,}")
            yield grab(fig)
        yield from [grab(fig)] * 12
    note.set_text("It is only as good as its physics. A real microscope still has to confirm the results.")
    yield from [grab(fig)] * 50
    plt.close(fig)


def scene_duel(number, kind, color, title, report, trial, estimate, captions, pace, hold):
    """The RL agent and the graph planner from the same start."""
    structure, budget = report["declaration"]["structure"], report["declaration"]["settings"]["exposure"]
    fig, caption = canvas(number, kind, color, title)
    runs = [report["runs"][k][trial]["frames"] for k in ("learned", "planner")]
    panels, meters = [], []
    # Left: the RL agent; right: the graph planner. Each has a beam-used meter below it.
    for left, name, tint, frames in ((.04, "RL agent", BLUE, runs[0]), (.53, "Graph planner", INK, runs[1])):
        panels.append(Panel(fig.add_axes((left, .285, .43, .475)), name, structure, frames, color=tint))
        ax = fig.add_axes((left + .165, .105, .20, .032))
        ax.set(xlim=(0, budget), ylim=(0, 1))
        ax.axis("off")
        ax.barh(.5, budget, height=1, color=GRID)
        meters.append((ax.barh(.5, 0, height=1, color=AMBER)[0], fig.text(left + .372, .121, "", fontsize=15, va="center", color=INK)))
        fig.text(left + .155, .121, "Beam used", fontsize=15, va="center", ha="right", color=INK)
    belief = fig.text(.255, .175, "", fontsize=15, color=BLUE, weight="bold", va="center", ha="center")
    legend(fig)

    def update(step, landed=True):
        """Set the beam meters, the agent's estimate and the caption. `landed` is true once the shot has landed."""
        for (rect, text), frames in zip(meters, runs):
            used = frames[min(step, len(frames) - 1)].get("exposure", 0) if step else 0
            rect.set_width(used)
            text.set_text(f"{used} of {budget}")
        belief.set_text(f"Its own estimate: {100 * estimate[min(step if landed else step - 1, len(estimate) - 1)]:.0f}% chance of finishing")
        caption.set_text(next(t for s, t in reversed(captions) if step + landed / 2 >= s))  # x.5: once the shot has landed

    update(0)
    yield from [grab(fig)] * 34
    # Play each action over `pace` frames, then hold the end for `hold` frames.
    for step in range(1, max(map(len, runs))):
        for tick in range(1, pace + 1):
            update(step, tick / pace > .55)
            for p in panels:
                p.draw(step, tick / pace)
            yield grab(fig)
    yield from [grab(fig)] * hold
    plt.close(fig)


def scene_new(transfer, fresh):
    """Scene 4: the RL agent on three new sheets, with completion rates from fresh starts."""
    fig, caption = canvas(4, "BENEFIT", GREEN, "It builds on new sheets with no new training")
    caption.set_text("Rates are for two sheets of each kind, with 1,000 fresh starts on each.")
    panels = []
    for left, width, title, prefix in ((.02, .30, "More locked sites", "More walls"), (.35, .30, "Target sealed by fragile sites", "Sealed"),
                                       (.67, .31, "Bigger sheet, 4 silicon", "Larger")):
        # Show the first sheet of each kind with an example; the rate averages all sheets of that kind.
        same = [i for i, t in enumerate(transfer["sheets"]) if t["name"].startswith(prefix)]
        s = next(transfer["sheets"][i] for i in same if transfer["sheets"][i]["example"])
        share = [100 * np.mean([fresh[f"{k}-{i}"] for i in same]) for k in ("once", "graph")]
        panels.append(Panel(fig.add_axes((left, .25, width, .5)), title, dict(s, nx=s["size"][0], ny=s["size"][1]), s["example"], size=16,
                            ending=f"Builds {share[0]:.0f}%, graph planner {share[1]:.0f}%"))
    legend(fig)
    yield from [grab(fig)] * 16
    for step in range(1, max(len(p.frames) for p in panels)):
        for tick in range(1, 8):
            for p in panels:
                p.draw(step, tick / 7)
            yield grab(fig)
    yield from [grab(fig)] * 40
    plt.close(fig)


def scene_summary(transfer, fresh, training):
    """Scene 6: a still of benefits and costs, computed from the saved results and held for 6 s."""
    total = {k: 100 * np.mean([fresh[f"{k}-{i}"] for i in range(len(transfer["sheets"]))]) for k in ("once", "graph")}
    beam = {k: np.mean([s["summary"][k]["exposure"] for s in transfer["sheets"]]) for k in ("policy", "planner")}
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    fig.text(.5, .915, "Reinforcement learning for atomic fabrication", fontsize=27, weight="bold", color=INK, ha="center", va="center")
    columns = ((.05, "Benefits", GREEN, "✓", (f"Builds more: {total['once']:.1f}% on six new\nsheets, graph planner {total['graph']:.1f}%",
                                              "Learns the beam's odds\nfrom its own shots", "Plans a new sheet\nwith no new training")),
               (.53, "Costs", RED, "✗", (f"Uses {100 * (beam['policy'] / beam['planner'] - 1):.0f}% more beam\non the new sheets",
                                         f"Needs {training['learner']['steps']:,} test shots first,\nand again if the beam's odds change",
                                         "Relies on a gap in the\nsimulator's damage model")))
    for left, name, color, mark, rows in columns:
        fig.text(left, .785, name, fontsize=25, weight="bold", color=color, va="center")
        for i, row in enumerate(rows):
            y = .64 - .185 * i
            fig.text(left, y, mark, fontsize=26, weight="bold", color=color, va="center")
            fig.text(left + .045, y, row, fontsize=20, color=INK, va="center", linespacing=1.35)
    fig.text(.5, .055, "Everything shown is simulated. Examples were picked to show one win and one loss.", fontsize=14, color=MUTED, ha="center")
    yield from [grab(fig)] * (6 * FPS)
    plt.close(fig)


def main():
    """Parse the arguments, build the chosen scenes, and write the GIF, a PNG of final frames, and the MOV."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--zip", type=Path, default=Path(__file__).resolve().parent / "fabrication.zip")
    parser.add_argument("--out", type=Path, default=Path("explainer"), help="output name without an extension")
    parser.add_argument("--slide", action="store_true", help="only scene 1, without its heading")
    parser.add_argument("--scenes", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6], choices=range(1, 7))
    args = parser.parse_args()
    if args.slide:
        args.scenes = [1]
    module, agent, report, transfer, training = load(args.zip)
    # Completion rates from fresh starts, saved by improved_agent/paper_agents.py.
    fresh = json.loads((Path(__file__).resolve().parent / "improved_agent/paper_agents.json").read_text())["fresh"]
    # Training is repeated only when scene 1 or 2 needs the shots.
    shots = training_shots(module, agent, report, training) if {1, 2} & set(args.scenes) else None
    # Scenes are built only when called. Scenes 3 and 5 get timed captions as (step, text) pairs.
    make = {
        1: lambda: scene_learn(shots, agent, report, args.slide),
        2: lambda: scene_why(shots, report),
        3: lambda: scene_duel(3, "BENEFIT", GREEN, "It finds a safer way in", report, WIN, chances(module, agent, report, WIN), (
            (0, "Same start for both. The last corner can only be reached through a fragile site."),
            (2, "The graph planner aims at a fragile site."),
            (2.5, "The graph planner aims at a fragile site, and the sheet is damaged."),
            (4, "The RL agent takes a longer route."),
            (6, "It aims at a safe carbon next to the fragile site, and waits for a stray swap."),
            (9.5, "A stray swap puts the silicon on the fragile site without damage."),
            (10.5, "The RL agent builds it in 10 shots. The graph planner damaged the sheet on shot 2.")), 13, 40),
        4: lambda: scene_new(transfer, fresh),
        5: lambda: scene_duel(5, "COST", RED, "Waiting uses more beam, and it can still fail", report, LOSS, chances(module, agent, report, LOSS), (
            (0, "Another start. Both controllers begin with the same layout."),
            (4.5, "The graph planner goes through the fragile site and finishes in 4 shots."),
            (7, "The RL agent moves silicon back and forth, waiting for a stray swap."),
            (15.5, "The stray swap comes. Two more shots to go."),
            (17.5, "The RL agent damages the sheet on shot 17. The graph planner built it in 4.")), 8, 44),
        6: lambda: scene_summary(transfer, fresh, training),
    }
    parts = [list(make[n]()) for n in args.scenes]
    frames = [f for part in parts for f in part]
    if args.slide:  # start on the finished picture, which is what a PDF or a printed slide shows
        frames = [frames[-1]] * 2 + frames
    palette = gif_palette()
    small = [Image.fromarray(f).quantize(palette=palette, dither=Image.Dither.NONE) for f in frames[::2]]
    small[0].save(args.out.with_suffix(".gif"), save_all=True, append_images=small[1:], duration=2000 // FPS, loop=0, optimize=False)
    print("Wrote", args.out.with_suffix(".gif"), f"· {len(frames) / FPS:.0f} s")
    stills = [Image.fromarray(p[-1]) for p in parts]  # the last frame of each scene, for print
    width, height = stills[0].size
    # Arrange the final frames two per row on a grey board.
    board = Image.new("RGB", (2 * width + 20, (len(stills) + 1) // 2 * (height + 20) - 20), "#bbbbbb")
    for i, still in enumerate(stills):
        board.paste(still, (i % 2 * (width + 20), i // 2 * (height + 20)))
    board.save(args.out.with_suffix(".png"))
    print("Wrote", args.out.with_suffix(".png"))
    if not shutil.which("ffmpeg"):
        print("Install ffmpeg to get the .mov too")
        return
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(FPS),
                    "-i", "-", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    str(args.out.with_suffix(".mov"))], input=b"".join(f.tobytes() for f in frames), check=True)
    print("Wrote", args.out.with_suffix(".mov"))


if __name__ == "__main__":
    main()
