"""Diagram figures for the 11-slide main talk (slides/build_slides.py). Drawn with matplotlib from results/ and from the project's own code (report/walkthrough.py), written to results/figures/slide_*.png.

    python slides/slide_figures.py

slide_problem.png   slide 2  a sensor row with one known-missing sensor and what the supervisor needs
slide_idea.png      slide 3  the idea before the equations: working sensors -> associative memory -> proposal + ACCEPT/FLAG -> supervisor
slide_arch.png      slide 4  the complete architecture: what is STORED in the module and what is AVAILABLE AT RUN TIME
slide_cue.png       slide 6  a worked cue (TS3): the mask, the 28 coordinates, and the nine mixture coefficients c
slide_decision.png  slide 7  the decision: score against threshold, then the validity policy, then ACCEPT or FLAG
slide_protocol.png  slide 8  the simulation protocol: measured cycles, splits, simulated outage, baselines
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "report"))
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "results" / "figures"
INK, MUTED, GRID = "#1f2933", "#6b7280", "#d9dde3"
BLUE, ORANGE, GREY, LIGHT, PALE, GREEN = "#1f5fa8", "#c2570c", "#8b95a1", "#cfe0f3", "#eef0f3", "#2f7d4f"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.edgecolor": MUTED})


def _canvas(w, h, xmax=100, ymax=None):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax if ymax else xmax * h / w)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text, fc="white", ec=BLUE, size=12, bold=False, color=INK, ls="-", lw=1.4):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=1.2", fc=fc, ec=ec, lw=lw, ls=ls))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, fontweight="bold" if bold else "normal", color=color, linespacing=1.25)


def arrow(ax, x0, y0, x1, y1, color=INK, ls="-", lw=1.6):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=lw, color=color, ls=ls, shrinkA=0, shrinkB=0, mutation_scale=14))


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ slide 2
def problem():
    fig, ax = _canvas(12.3, 2.9, xmax=100, ymax=29)
    sensors = ["PS1", "PS2", "PS3", "PS4", "PS5", "PS6", "EPS1", "FS1", "FS2", "TS1", "TS2", "TS3", "TS4", "VS1"]
    x0, step = 2.0, 7.0
    for i, s in enumerate(sensors):
        cx = x0 + i * step + 2.6
        miss = s == "TS3"
        ax.add_patch(plt.Circle((cx, 19.5), 2.9, fc="white" if miss else LIGHT, ec=ORANGE if miss else BLUE, lw=2.4 if miss else 1.2, ls="--" if miss else "-"))
        ax.text(cx, 19.5, s, ha="center", va="center", fontsize=8.6, fontweight="bold", color=ORANGE if miss else INK)
        if miss:
            ax.plot([cx - 2.0, cx + 2.0], [17.6, 21.4], color=ORANGE, lw=2.0, alpha=0.55)
            ax.plot([cx - 2.0, cx + 2.0], [21.4, 17.6], color=ORANGE, lw=2.0, alpha=0.55)
    ax.text(x0, 26.5, "14 measured sensors, one 60 s cycle: 13 still report, TS3 does not, and we know it is TS3", fontsize=12.5, fontweight="bold", va="center")
    box(ax, 2, 0.8, 52, 11.2, "A supervisory / control workflow needs\neither a value it can trust,\nor an explicit warning: never a silent guess", fc=PALE, ec=MUTED, size=12.5)
    box(ax, 66, 0.8, 32, 11.2, "Our module: a proposed value\n+ ACCEPT or FLAG", fc=LIGHT, ec=BLUE, size=12.5, bold=True)
    arrow(ax, 54.3, 6.4, 65.7, 6.4)
    save(fig, "slide_problem.png")


# ------------------------------------------------------------------------------------------------ slide 3
def idea():
    fig, ax = _canvas(12.3, 4.3, xmax=100, ymax=43)
    box(ax, 1, 24, 19, 14, "13 working\nsensors\n(this cycle)", fc="white", ec=MUTED, size=14)
    box(ax, 27, 20, 25, 22, "Associative memory:\nstored typical patterns\nof the machine", fc=LIGHT, ec=BLUE, size=14)
    box(ax, 59, 24, 18, 14, "proposed value\nfor the missing\nsensor", fc="white", ec=BLUE, size=14)
    box(ax, 83, 24, 16, 14, "ACCEPT\nor FLAG", fc=BLUE, ec=BLUE, size=15, bold=True, color="white")
    arrow(ax, 20.3, 31, 26.7, 31)
    arrow(ax, 52.3, 31, 58.7, 31)
    arrow(ax, 77.3, 31, 82.7, 31)
    box(ax, 55, 3, 44, 11, "supervisory system: uses the value\nonly on ACCEPT (proposed, not built here)", fc="white", ec=MUTED, ls="--", size=11.5)
    arrow(ax, 91, 23.7, 91, 14.4, color=MUTED, ls="--")
    box(ax, 1, 3, 51, 11, "Idea: the other sensors respond to the same\nmachine state, so the stored pattern that matches\nthem tells what the missing sensor usually reads", fc=PALE, ec=PALE, size=11.5)
    save(fig, "slide_idea.png")


# ------------------------------------------------------------------------------------------------ slide 4
def arch(cal):
    fig, ax = _canvas(12.4, 6.2, xmax=100, ymax=66)
    ax.add_patch(FancyBboxPatch((0.5, 40.0), 99, 25.0, boxstyle="round,pad=0,rounding_size=1.5", fc="#f5f9fd", ec=BLUE, lw=1.4))
    ax.text(2, 62.3, "STORED IN THE MODULE: fitted before use, fixed at run time", fontsize=12.5, fontweight="bold", color=BLUE, va="center")
    box(ax, 2, 42.5, 29, 15.5, "Scaler: mean μ and std σ\nof the 28 features\n(1,323 training cycles)", fc=LIGHT, size=11.5)
    box(ax, 34, 42.5, 33, 15.5, "Nine stored patterns P, keys A\n(k-means of training cycles,\n3 per pump state)\n+ ridge λ = 0.1 (validation)", fc=LIGHT, size=11.5)
    box(ax, 70, 42.5, 28, 15.5, f"Gate threshold τ = {cal:.3f}\n(validation cycles)\n+ validity policy", fc=LIGHT, size=11.5)
    ax.add_patch(FancyBboxPatch((0.5, 0.5), 99, 31.0, boxstyle="round,pad=0,rounding_size=1.5", fc="white", ec=ORANGE, lw=1.4))
    ax.text(2, 29.0, "AVAILABLE AT RUN TIME: one 60 s cycle with a known missing sensor", fontsize=12.5, fontweight="bold", color=ORANGE, va="center")
    xs = [2, 18, 34, 50, 66, 83]
    ws = [14, 14, 14, 14, 15, 15.5]
    labels = ["1  Features\n28 numbers\n(mean, std)", "2  Outage mask\nsensor S known\nmissing: NaN", "3  Standardize\nobserved\ncoordinates", "4  Reconstruct\nmissing values\n(observed only)", "5  Decide\nscore s vs τ\n+ validity", "6  Output\nproposal +\nACCEPT / FLAG"]
    for i, (x, w, t) in enumerate(zip(xs, ws, labels)):
        last = i == 5
        box(ax, x, 9.5, w, 15.0, t, fc=BLUE if last else "white", ec=BLUE if last else ORANGE, size=11.2, bold=last, color="white" if last else INK)
    for i in range(5):
        arrow(ax, xs[i] + ws[i] + 0.1, 17.0, xs[i + 1] - 0.1, 17.0, lw=1.8)
    arrow(ax, 16.5, 42.3, 40.5, 24.7, color=BLUE, lw=1.4)
    arrow(ax, 50.5, 42.3, 57.0, 24.7, color=BLUE, lw=1.4)
    arrow(ax, 84.0, 42.3, 73.5, 24.7, color=BLUE, lw=1.4)
    arrow(ax, 42.0, 42.3, 70.5, 24.7, color=BLUE, lw=1.0, ls="--")
    ax.text(2, 4.4, "Evaluation only, not part of the module: the outage is simulated and the measured\nvalue is revealed after the decision", fontsize=10.5, color=ORANGE, va="center", style="italic", linespacing=1.2)
    box(ax, 66, 1.6, 32, 5.2, "supervisory system: proposed, not built", fc="white", ec=MUTED, ls="--", size=10.2, color=MUTED)
    save(fig, "slide_arch.png")


# ------------------------------------------------------------------------------------------------ slide 6
def cue(tr):
    fig = plt.figure(figsize=(12.3, 4.3))
    ax = fig.add_axes([0.0, 0.0, 0.60, 1.0])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 60)
    ax.axis("off")
    h = set(int(i) for i in tr["h"])
    x0, cw = 25.0, 74.0 / 28
    ax.text(x0, 57, "28 coordinates of the cue: 26 observed (blue), 2 hidden (orange)", fontsize=11.5, fontweight="bold", va="center")
    for row_y, mark in ((41, "0"), (28, "×")):
        for i in range(28):
            hid = i in h
            ax.add_patch(plt.Rectangle((x0 + i * cw, row_y), cw * 0.92, 8, fc=ORANGE if hid else LIGHT, ec="white"))
            if hid:
                ax.text(x0 + i * cw + cw * 0.46, row_y + 4, mark, ha="center", va="center", fontsize=12, color="white", fontweight="bold")
    ax.text(x0 - 1, 45, "fixed memory M\nsees 0 there", ha="right", va="center", fontsize=11)
    ax.text(x0 - 1, 32, "mask-aware ridge\nignores them", ha="right", va="center", fontsize=11)
    steps = [("26 observed\ncoordinates z_O", LIGHT), ("solve for the\nmixture c", LIGHT), ("read hidden\nẑ_H = A_H c", LIGHT), (f"estimate\n{tr['est'][0]:.2f} °C", BLUE)]
    for x, (t, fc) in zip([1, 26, 51, 76], steps):
        box(ax, x, 6, 22, 15, t, fc=fc, ec=BLUE, size=11, bold=(fc == BLUE), color="white" if fc == BLUE else INK)
    for x in (23.1, 48.1, 73.1):
        arrow(ax, x, 13.5, x + 2.8, 13.5, lw=1.6)
    ax.text(1, 1.6, "cycle 405, TS3 missing. The measured value stays hidden until the demo.", fontsize=10.5, color=MUTED, style="italic")
    ax2 = fig.add_axes([0.68, 0.17, 0.30, 0.66])
    c = tr["c"]
    ax2.bar(np.arange(1, 10), c, color=[BLUE if abs(v) < 1.0 else ORANGE for v in c], width=0.62)
    ax2.axhline(0, color=MUTED, lw=0.8)
    ax2.set_xticks(range(1, 10))
    ax2.set_xlabel("stored pattern #", fontsize=11)
    ax2.set_ylabel("coefficient c_j", fontsize=11)
    fig.text(0.68, 0.90, f"how much of each stored pattern the cue contains (‖c‖ = {tr['c_norm']:.2f})", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", color=GRID, lw=0.5)
    ax2.set_axisbelow(True)
    for s_ in ("top", "right"):
        ax2.spines[s_].set_visible(False)
    ax2.tick_params(labelsize=10)
    save(fig, "slide_cue.png")


# ------------------------------------------------------------------------------------------------ slide 7
def decision(cal):
    fig, ax = _canvas(6.2, 4.7, xmax=100, ymax=76)
    box(ax, 2, 62, 62, 12, "score s: RMS distance of the OBSERVED\nreadings to the nearest stored pattern", fc=LIGHT, size=10)
    box(ax, 2, 41, 62, 12, f"1  familiar?   s ≤ τ  (τ = {cal:.3f})", fc="white", size=11.5)
    box(ax, 2, 20, 62, 14, "2  validity policy v2 passes?\nfinite, std ≥ 0, ≤ 2 missing,\nassumed pressure floor", fc="white", size=10)
    box(ax, 2, 1, 62, 12, "ACCEPT\nproposal offered to the supervisor", fc=BLUE, ec=BLUE, size=10.2, color="white", bold=True)
    box(ax, 70.5, 24, 29, 28, "FLAG\nwith the reasons;\nestimate shown,\nnot accepted", fc="white", ec=ORANGE, size=10.5, color=ORANGE, bold=True)
    arrow(ax, 33, 61.7, 33, 53.3)
    arrow(ax, 33, 40.7, 33, 34.3, color=BLUE)
    arrow(ax, 33, 19.7, 33, 13.3, color=BLUE)
    ax.text(34.5, 36.2, "yes", fontsize=10.5, color=BLUE, fontweight="bold", va="center")
    ax.text(34.5, 16.2, "yes", fontsize=10.5, color=BLUE, fontweight="bold", va="center")
    arrow(ax, 64.3, 47, 71.7, 42.0, color=ORANGE)
    arrow(ax, 64.3, 27, 71.7, 31.0, color=ORANGE)
    ax.text(66, 49.5, "no", fontsize=10.5, color=ORANGE, fontweight="bold")
    ax.text(66, 22.0, "no", fontsize=10.5, color=ORANGE, fontweight="bold")
    save(fig, "slide_decision.png")


# ------------------------------------------------------------------------------------------------ slide 8
def protocol(counts):
    fig, ax = _canvas(12.3, 3.5, xmax=100, ymax=28)
    box(ax, 1, 17, 19, 9.5, "2,205 measured\n60 s cycles\n(UCI dataset 447)", fc="white", ec=MUTED, size=11.5)
    arrow(ax, 20.3, 21.7, 25.7, 21.7)
    ax.text(26, 27.0, "split BEFORE anything is fitted: 60 / 20 / 20, stratified by pump state (seed 0)", fontsize=11.2, fontweight="bold", va="center")
    w = [counts["train"], counts["val"], counts["test"]]
    tot = sum(w)
    x, span = 26.0, 73.0
    names = [("TRAIN", LIGHT, BLUE), ("VAL", "#e6efe8", GREEN), ("TEST", "#fbe9dc", ORANGE)]
    for (nm, fc, ec), n in zip(names, w):
        ww = span * n / tot
        box(ax, x, 17, ww - 0.6, 7.5, f"{nm}  {n:,}", fc=fc, ec=ec, size=11, bold=True)
        x += ww
    ax.text(26, 14.2, "TRAIN: scaler and the nine patterns      VAL: λ and the gate threshold τ      TEST: only evaluates", fontsize=10.8, va="center", color=INK)
    box(ax, 1, 1, 47, 10.5, "On TEST cycles the outage is SIMULATED: the known sensor's\nmean and std are withheld; the measured value is the answer key", fc="white", ec=ORANGE, size=9.2, ls="--")
    box(ax, 51, 1, 48, 10.5, "Same cue for every method: zero fill, nearest pattern,\ncorrelation, pseudo-inverse, error correction, mask-aware ridge\n5 seeds; ordinary split + grouped (whole conditions held out)", fc="white", ec=BLUE, size=10.2)
    save(fig, "slide_protocol.png")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    import walkthrough as W
    model, X, ids, prof = W.load()
    tr = W.trace(model, X, 405, "TS3")
    gcal = json.loads((ROOT / "results" / "gate_calibration.json").read_text(encoding="utf-8"))
    row = next(r for r in gcal["rows"] if r["split"] == "random" and r["seed"] == 0)
    assert abs(row["tau"] - model.tau) < 1e-12
    problem()
    idea()
    arch(model.tau)
    cue(tr)
    decision(model.tau)
    protocol({"train": row["n_train"], "val": row["n_val"], "test": row["n_test"]})
    print("wrote", ", ".join(sorted(p.name for p in OUT.glob("slide_*.png"))))


if __name__ == "__main__":
    main()
