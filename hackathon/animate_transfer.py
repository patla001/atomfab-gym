"""Animate the RL agent on the sheet it trained on and on sheets it has never seen.

    python animate_transfer.py                      # reads fabrication.zip, writes new_sheets.gif and new_sheets.mov
    python animate_transfer.py --zip other.zip --out clip

Each panel shows the first completed trial recorded by the notebook, so the choice does not depend on how it looks.
Writes a GIF, plus a MOV when ffmpeg is installed.
"""
import argparse
import json
import shutil
import subprocess
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from PIL import Image

from atomfab_gym import decode_action
from atomfab_gym.environments.lattice import Lattice
from atomfab_gym.visualization.report_html import lattice_projection

BLUE, GREEN, RED, AMBER, ORANGE, VIOLET = "#257de0", "#008a17", "#d03b3b", "#f2a600", "#f47230", "#6a4ce2"
CARBON, INK, MUTED, GRID = "#c9c9c9", "#191919", "#666666", "#e6e6e6"
FPS, STEP = 20, 14  # frames per second, frames per beam action
# Short captions for each recorded event type.
EVENT = {"exchange": "Swap", "unintended": "Stray swap", "miss": "Miss", "damage": "Damage"}


def load(path):
    """The training sheet and one new sheet of each type: (title, structure, frames, completed share, trials)."""
    with ZipFile(path) as archive:
        report, transfer = (json.loads(archive.read(n)) for n in ("report.json", "transfer.json"))
    # Training sheet: the RL agent's first completed trial and its completion rate.
    runs = report["runs"]["learned"]
    built = [r for r in runs if r["metrics"]["exact_completion"]]
    out = [("Trained here", report["declaration"]["structure"], built[0]["frames"], len(built) / len(runs), len(runs))]
    # New sheets: the first sheet of each kind that has a recorded example, and its completion rate.
    for title, prefix in (("New: more walls", "More walls"), ("New: sealed target", "Sealed"), ("New: bigger, 4 atoms", "Larger")):
        sheet = next(s for s in transfer["sheets"] if s["name"].startswith(prefix) and s["example"])
        structure = dict(sheet, nx=sheet["size"][0], ny=sheet["size"][1])
        out.append((title, structure, sheet["example"], np.mean(sheet["completed"]["policy"]), transfer["trials_per_sheet"]))
    return out


class Sheet:
    """One lattice panel that replays a list of recorded frames."""
    def __init__(self, ax, title, s, frames, share, trials, scale, first):
        """Draw the fixed lattice and site rings. Sheets 5 or more sites wide get smaller markers."""
        self.xy, edges = lattice_projection(Lattice(s["nx"], s["ny"]))
        self.frames, self.size = frames, (1. if s["nx"] < 5 else .72) * scale
        self.share = f"{100 * share:.0f}% of {trials} trials"
        self.bond = np.linalg.norm(self.xy[edges[0, 0]] - self.xy[edges[0, 1]])
        ax.add_collection(LineCollection(self.xy[edges], colors=GRID, linewidths=2, zorder=0))
        ax.scatter(*self.xy.T, s=55 * self.size, color=CARBON, linewidth=0, zorder=1)
        # Rings for target (green), fragile (orange) and locked (violet) sites.
        for key, marker, size, color in (("target", "o", 300, GREEN), ("sensitive", "D", 190, ORANGE), ("protected", "s", 180, VIOLET)):
            ax.scatter(*self.xy[list(s[key])].T, s=size * self.size, marker=marker, facecolor="none", edgecolor=color, linewidth=2, zorder=3)
        self.beam = ax.scatter([], [], color="#fadb99", linewidth=0, zorder=2)
        self.atoms = ax.scatter(*self.xy[frames[0]["sites_by_slot"]].T, s=130 * self.size, color=BLUE, edgecolor="white", linewidth=1.2, zorder=4)
        ax.set_aspect("equal")
        ax.margins(.06)
        ax.axis("off")
        ax.set_title(title, fontsize=15 * scale ** .5, weight="bold", color=BLUE if first else INK, pad=8)
        self.event = ax.text(.5, -.035, "Start", transform=ax.transAxes, ha="center", va="top", fontsize=15 * scale ** .5, color=INK)
        self.note = ax.text(.5, -.125, "", transform=ax.transAxes, ha="center", va="top", fontsize=13 * scale ** .5, color=MUTED)
        self.big = 18 * scale ** .5

    def draw(self, step, x):
        """x runs from 0 to 1 within one beam action."""
        # A sheet with fewer actions hides its beam and keeps its last frame.
        if step >= len(self.frames):
            self.beam.set_sizes([0])
            return
        before, now = self.frames[step - 1], self.frames[step]
        a, b = self.xy[before["sites_by_slot"]], self.xy[now["sites_by_slot"]]
        # Atoms slide with smooth easing between x = 0.35 and 0.8.
        move = np.clip((x - .35) / .45, 0, 1)
        move = move * move * (3 - 2 * move)
        wraps = np.linalg.norm(a - b, axis=1) > 1.5 * self.bond  # across the periodic edge
        here = a + (b - a) * move
        here[wraps] = (b if move > .5 else a)[wraps]
        self.atoms.set_offsets(here)
        # The beam spot grows with the dose units in the action, and swells and shrinks over the first 70%.
        units = decode_action(now["action"])[2]
        self.beam.set_offsets(self.xy[[now["requested_site"]]])
        self.beam.set_sizes([(350 + 350 * units) * self.size * np.sin(np.pi * min(x / .7, 1))])
        # After the last action, show the result and the completion rate.
        finished = step == len(self.frames) - 1 and x > .8
        self.event.set(text="✓ Built" if finished else EVENT.get(now["event"], now["event"]), color=GREEN if finished else INK)
        if finished:
            self.event.set(weight="bold", fontsize=self.big)
        self.note.set_text(f"Builds {self.share}" if finished else f"Shot {step}")


def scenes(sheets, plain):
    """Yield RGB frames of all sheets playing together. `plain` drops the heading and caption, for slides."""
    # Plain mode is wider and shorter, with larger text.
    size, scale = ((1230, 540), 1.15) if plain else ((1280, 720), 1.)
    fig, axes = plt.subplots(1, len(sheets), figsize=(size[0] / 100, size[1] / 100), dpi=100, width_ratios=(1, 1, 1, 1.18))
    fig.subplots_adjust(left=.015, right=.985, top=.92 if plain else .80, bottom=.24, wspace=.06)
    if not plain:
        fig.text(.5, .945, "Trained on one sheet, builds on sheets it has never seen", ha="center", fontsize=21, weight="bold", color=INK)
        fig.text(.5, .025, "The same RL agent in every panel, with no training shots on the new sheets. First completed trial of each.", ha="center", color=MUTED, fontsize=12)
    handles = [plt.Line2D([], [], ls="", marker=m, ms=ms, mfc=face, mec=edge, mew=2, label=text) for m, ms, face, edge, text in (
        ("o", 11, BLUE, "white", "Silicon"), ("o", 14, "none", GREEN, "Target"), ("D", 11, "none", ORANGE, "Fragile"),
        ("s", 12, "none", VIOLET, "Locked"), ("o", 17, "#fadb99", "none", "Beam aim (bigger = stronger)"))]
    fig.legend(handles=handles, loc="lower center", ncols=5, frameon=False, fontsize=15 if plain else 14, handletextpad=.2,
               columnspacing=1.6, bbox_to_anchor=(.5, -.015 if plain else .045))
    panels = [Sheet(ax, *sheet, scale, i == 0) for i, (ax, sheet) in enumerate(zip(axes, sheets))]

    def grab():
        """Render the figure and return it as an RGB array."""
        fig.canvas.draw()
        return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()

    # Hold the start for 1 s, play each action over STEP frames, then hold the end for 4 s.
    yield from [grab()] * FPS
    for step in range(1, max(len(p.frames) for p in panels)):
        for tick in range(1, STEP + 1):
            for p in panels:
                p.draw(step, tick / STEP)
            yield grab()
    yield from [grab()] * (4 * FPS)
    plt.close(fig)


def gif_palette():
    """Ramps from white to each color in the figure, so the GIF keeps every color distinct."""
    colors = np.array([matplotlib.colors.to_rgb(c) for c in (BLUE, GREEN, RED, AMBER, ORANGE, VIOLET, CARBON, INK, MUTED, GRID)])
    ramps = 1 + (colors[:, None] - 1) * np.linspace(0, 1, 25)[None, :, None]
    values = (255 * ramps.reshape(-1, 3)).round().astype(np.uint8)
    values[(values >= 250).all(axis=1)] = 255  # keep the background pure white
    image = Image.new("P", (1, 1))
    image.putpalette(values.tobytes())
    return image


def main():
    """Parse the arguments, render all frames, and write the GIF and, with ffmpeg, the MOV."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--zip", type=Path, default=Path(__file__).resolve().parent / "fabrication.zip")
    parser.add_argument("--out", type=Path, default=Path("new_sheets"), help="output name without an extension")
    parser.add_argument("--plain", action="store_true", help="no heading or caption, for use on a slide")
    args = parser.parse_args()
    frames = list(scenes(load(args.zip), args.plain))
    palette = gif_palette()
    # The GIF keeps every second frame and shows each for 100 ms.
    small = [Image.fromarray(f).quantize(palette=palette, dither=Image.Dither.NONE) for f in frames[::2]]
    small[0].save(args.out.with_suffix(".gif"), save_all=True, append_images=small[1:], duration=2000 // FPS, loop=0, optimize=False)
    print("Wrote", args.out.with_suffix(".gif"), f"· {len(frames) / FPS:.0f} s")
    if not shutil.which("ffmpeg"):
        print("Install ffmpeg to get the .mov too")
        return
    height, width = frames[0].shape[:2]
    # ffmpeg receives all raw RGB frames on stdin and writes the MOV.
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(FPS),
                    "-i", "-", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    str(args.out.with_suffix(".mov"))], input=b"".join(f.tobytes() for f in frames), check=True)
    print("Wrote", args.out.with_suffix(".mov"))


if __name__ == "__main__":
    main()
