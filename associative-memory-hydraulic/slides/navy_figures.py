"""Navy-theme diagrams and charts for the 11-slide main talk (slides/build_slides.py). Drawn with matplotlib from results/ and from the project's own code, written to results/figures/navy_*.png.

    python slides/navy_figures.py

Each figure is drawn at the size it has on the slide (1 pt in the figure = 1 pt on the slide) on the same navy as the slide background, so there are no white rectangles on the dark slides.
Colour roles: cyan = the recovery path (stored memory, reconstruction, ACCEPT); amber = FLAG, simulated outages and evaluation-only steps; slate = context and baselines.
The light-theme figures (slide_*.png, ieee_*.png) are untouched; the report and the backup deck still use them.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "report"))
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "results" / "figures"

BG, PANEL, PANEL_HI, DEEP = "#0B1D3A", "#13305A", "#17406F", "#0F2547"
INK, MUTED, GRID, SLATE = "#EAF2FF", "#9DB2CF", "#2B4268", "#6F86A8"
CYAN, AMBER = "#4CC9F0", "#FFA62B"
FS = 1.12      # Calibri (the slides' font) is narrower than DejaVu, so every text in a figure is scaled up by this factor at save time
plt.rcParams.update({"font.family": ["Calibri", "DejaVu Sans"], "mathtext.fontset": "custom", "mathtext.rm": "Calibri", "mathtext.it": "Calibri:italic", "mathtext.bf": "Calibri:bold", "text.color": INK, "axes.edgecolor": SLATE, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})


def _canvas(w, h, xmax=100):
    """A figure of exactly w x h inches whose axes fill it; x runs 0..xmax and y 0..xmax*h/w, so one data unit is the same length in x and y."""
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, xmax * h / w)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text="", fc=PANEL, ec=CYAN, size=13, bold=False, color=INK, ls="-", lw=1.6, rounding=1.1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={rounding}", fc=fc, ec=ec, lw=lw, ls=ls))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, fontweight="bold" if bold else "normal", color=color, linespacing=1.25)


def arrow(ax, x0, y0, x1, y1, color=CYAN, ls="-", lw=2.0):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=lw, color=color, ls=ls, shrinkA=0, shrinkB=0, mutation_scale=16))


def save(fig, name):
    from matplotlib.text import Text
    for t in fig.findobj(Text):
        t.set_fontsize(t.get_fontsize() * FS)
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)


def _style_axes(ax):
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.tick_params(labelsize=12, colors=MUTED)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)


# ------------------------------------------------------------------------------------------------ slide 2
def problem():
    fig, ax = _canvas(12.4, 4.0)                       # ymax = 32.26
    sensors = ["PS1", "PS2", "PS3", "PS4", "PS5", "PS6", "EPS1", "FS1", "FS2", "TS1", "TS2", "TS3", "TS4", "VS1"]
    ax.text(1, 30.2, "14 measured sensors, one 60 s cycle: 13 still report, TS3 does not, and we know it is TS3", fontsize=16, fontweight="bold", va="center")
    for i, s in enumerate(sensors):
        cx, cy = 3.6 + i * 7.1, 23.2
        miss = s == "TS3"
        ax.add_patch(plt.Circle((cx, cy), 3.15, fc=BG if miss else PANEL, ec=AMBER if miss else CYAN, lw=2.6 if miss else 1.3, ls="--" if miss else "-"))
        ax.text(cx, cy, s, ha="center", va="center", fontsize=10.5, fontweight="bold", color=AMBER if miss else INK)
    box(ax, 1, 3.0, 56, 14.5, "A supervisory / control workflow needs\neither a value it can trust,\nor an explicit warning: never a silent guess", fc=DEEP, ec=SLATE, size=16)
    box(ax, 67, 3.0, 32, 14.5, "Our module:\na proposed value\n+ ACCEPT or FLAG", fc=PANEL_HI, ec=CYAN, size=16, bold=True)
    arrow(ax, 57.4, 10.25, 66.6, 10.25)
    save(fig, "navy_problem.png")


# ------------------------------------------------------------------------------------------------ slide 3
def idea():
    fig, ax = _canvas(12.4, 3.9)                       # ymax = 31.45
    y, h = 14.2, 13.0
    box(ax, 0.5, y, 17, h, "13 working\nsensors\n(a partial cue)", fc=DEEP, ec=SLATE, size=15)
    box(ax, 21.2, y, 22, h, "", fc=PANEL, ec=CYAN)
    ax.text(32.2, y + h / 2 + 2.0, "Stored memory:\ntypical machine\npatterns (Chapter 2)", ha="center", va="center", fontsize=15, color=INK, linespacing=1.25)   # text sits high: the slide adds a small weighted-link icon in the strip below
    box(ax, 47.2, y, 24, h, "Mask-aware solve\non the observed\nsensors (our extension)", fc=PANEL_HI, ec=CYAN, size=15, bold=True, lw=2.6)
    box(ax, 75.4, y, 12.4, h, "Proposed\nvalue", fc=DEEP, ec=CYAN, size=15)
    box(ax, 90.4, y, 9.2, h, "ACCEPT\nor FLAG", fc=CYAN, ec=CYAN, size=14, bold=True, color=BG)
    for x0, x1 in ((17.7, 20.9), (43.5, 46.9), (71.5, 75.1), (88.1, 90.1)):
        arrow(ax, x0, y + h / 2, x1, y + h / 2)
    ax.text(32.2, y - 1.9, "stored once, before use", ha="center", va="center", fontsize=12.5, color=MUTED)
    ax.text(59.2, y - 1.9, "recomputed for every cue", ha="center", va="center", fontsize=12.5, color=CYAN, fontweight="bold")
    box(ax, 0.5, 0.6, 58, 8.0, "Idea: the other sensors respond to the same machine state, so the stored\npatterns that match them tell what the missing sensor usually reads", fc=DEEP, ec=DEEP, size=13)
    box(ax, 62, 0.6, 37.6, 8.0, "supervisory system: uses the value\nonly on ACCEPT (proposed, not built here)", fc=BG, ec=SLATE, ls="--", size=12, color=MUTED)
    arrow(ax, 95.0, y - 0.3, 95.0, 8.9, color=SLATE, ls="--")
    save(fig, "navy_idea.png")


PERI = "#7FA8FF"       # trained-readout colour: the tested comparison, kept distinct from the cyan recovery path and the amber evaluation-only steps


def _lines(ax, x, ytop, title, body, tcol=INK, bcol=INK, tsize=11.8, bsize=11.2, step=2.05):
    """Bold title and body lines inside a box whose top edge is ytop (data units)."""
    ax.text(x, ytop - 1.9, title, fontsize=tsize, fontweight="bold", color=tcol, va="center")
    for i, b in enumerate(body):
        ax.text(x, ytop - 1.9 - step * (i + 1) - 0.25, b, fontsize=bsize, color=bcol, va="center")


# ------------------------------------------------------------------------------------------------ slide 4
def arch(cal):
    """Stored (left: nine patterns, ridge + decision settings, scaler, trained readout weights) versus run time (right). One cue feeds the live ridge path and the trained comparison path;
    only the ridge path has a decision gate; the hidden measurement appears only in the offline reveal. Matches RecoveryModel, recover(), learned_estimate() and demo/live_demo.py."""
    fig, ax = _canvas(12.3, 6.1)                       # ymax = 49.59
    ax.add_patch(FancyBboxPatch((0.3, 0.5), 27.4, 48.8, boxstyle="round,pad=0,rounding_size=1.4", fc="#123761", ec=CYAN, lw=2.0))
    ax.text(1.7, 47.7, "STORED IN THE MODULE", fontsize=14.5, fontweight="bold", color=CYAN, va="center")
    ax.text(1.7, 45.6, "fitted before use, fixed at run time", fontsize=11, color=MUTED, va="center")
    stored = [(36.0, "NINE STORED PATTERNS", ["keys A: k-means, 3 per", "pump state · TRAIN cycles"], PANEL_HI, CYAN, "-", 2.4, CYAN),
              (26.2, "RIDGE + DECISION SETTINGS", [f"λ = 0.1 · gate τ = {cal:.3f}", "validity policy · VALIDATION"], PANEL, INK, "-", 2.0, INK),
              (15.8, "SCALER", ["mean μ, std σ of 28 features", "TRAIN cycles (1,323)"], DEEP, SLATE, "-", 1.5, MUTED),
              (3.6, "TRAINED READOUT WEIGHTS", ["$W_{H,O}$ per sensor: TRAIN pairs,", "η and stop epoch: VALIDATION"], DEEP, PERI, "--", 2.2, PERI)]
    for y0, ttl, body, fc, ec, ls, lw, tc in stored:
        box(ax, 1.4, y0, 25.2, 8.6, "", fc=fc, ec=ec, ls=ls, lw=lw)
        _lines(ax, 2.3, y0 + 8.6, ttl, body, tcol=tc)
    ax.add_patch(FancyBboxPatch((29.0, 0.5), 70.7, 48.8, boxstyle="round,pad=0,rounding_size=1.4", fc=DEEP, ec=MUTED, lw=1.6))
    ax.text(30.5, 47.7, "AVAILABLE AT RUN TIME", fontsize=14.5, fontweight="bold", color=INK, va="center")
    ax.text(53.0, 47.7, "one cycle, one known missing sensor", fontsize=11.5, color=MUTED, va="center")
    # live lane: ridge reconstruction -> decision -> proposal
    ax.add_patch(FancyBboxPatch((30.3, 27.6), 68.4, 17.8, boxstyle="round,pad=0,rounding_size=1.0", fc="#123761", ec=CYAN, lw=2.0))
    ax.text(31.8, 43.6, "LIVE · RIDGE: proposal and ACCEPT / FLAG · no hidden value used", fontsize=12.2, fontweight="bold", color=CYAN, va="center")
    top = [(31.8, 20.6, "4  Reconstruct (ridge)\nsolve $c$ from $A_O$ and $z_O$\n$\\hat{z}_H = A_H\\,c$", PANEL_HI, CYAN, INK, False),
           (55.2, 20.6, "5  Decide (ridge only)\nscore $s$ vs τ\n+ validity policy", PANEL_HI, CYAN, INK, False),
           (78.6, 19.0, "6  Proposal\n+ ACCEPT / FLAG", CYAN, CYAN, BG, True)]
    for x, w, t, fc, ec, col, bold in top:
        box(ax, x, 29.6, w, 11.2, t, fc=fc, ec=ec, size=12.3, bold=bold, color=col, lw=2.0)
    arrow(ax, 52.6, 35.2, 54.9, 35.2)
    arrow(ax, 76.0, 35.2, 78.3, 35.2)
    # the shared cue
    box(ax, 31.8, 15.8, 20.6, 8.6, "1  Features: 28 numbers\n2  Outage mask: S = NaN\n3  Standardize → cue $z_O$", fc=DEEP, ec=CYAN, size=11.8, lw=1.8)
    arrow(ax, 42.1, 24.6, 42.1, 29.3)
    arrow(ax, 42.1, 15.6, 42.1, 10.9, color=PERI, ls="--")
    ax.text(43.6, 26.9, "same cue", fontsize=11.2, color=CYAN, va="center", style="italic")
    # offline reveal
    box(ax, 57.0, 15.8, 41.2, 8.6, "7  REVEAL (offline, evaluation only)\nthe measured hidden value is read here, after the decision;\nit scores the ridge proposal and the trained comparison", fc=BG, ec=AMBER, ls="--", size=11.4, lw=2.2, color=INK)
    arrow(ax, 88.0, 29.3, 88.0, 24.7, color=AMBER, lw=2.2)
    ax.text(86.6, 26.2, "after the decision", fontsize=11, color=AMBER, va="center", ha="right", style="italic")
    arrow(ax, 70.0, 10.9, 70.0, 15.5, color=AMBER, ls="--", lw=1.8)
    # comparison lane: trained readout, no gate
    ax.add_patch(FancyBboxPatch((30.3, 1.0), 68.4, 12.4, boxstyle="round,pad=0,rounding_size=1.0", fc=BG, ec=PERI, ls="--", lw=1.8))
    ax.text(46.0, 11.9, "TESTED COMPARISON · no gate", fontsize=12.2, fontweight="bold", color=PERI, va="center")
    bot = [(31.8, 20.6, "4′  Trained readout\n$\\hat{z}_H = W_{H,O}\\,z_O$", DEEP, PERI, INK, "--"),
           (55.2, 20.6, "Comparison estimate\nnot the proposal", DEEP, PERI, INK, "--"),
           (78.6, 19.0, "no decision gate\nof its own", BG, SLATE, MUTED, "--")]
    for x, w, t, fc, ec, col, ls in bot:
        box(ax, x, 2.0, w, 8.6, t, fc=fc, ec=ec, size=12.0, color=col, ls=ls, lw=1.8)
    arrow(ax, 52.6, 6.3, 54.9, 6.3, color=PERI, ls="--")
    arrow(ax, 76.0, 6.3, 78.3, 6.3, color=SLATE, ls="--")
    # stored -> run time
    arrow(ax, 26.7, 40.3, 31.5, 40.3, color=CYAN, lw=2.2)
    arrow(ax, 26.7, 30.5, 31.5, 30.5, color=INK, lw=2.0)
    arrow(ax, 26.7, 20.1, 31.5, 20.1, color=SLATE, lw=1.8)
    arrow(ax, 26.7, 7.0, 31.5, 7.0, color=PERI, ls="--", lw=2.0)
    save(fig, "navy_arch.png")


# ------------------------------------------------------------------------------------------------ slide 6
def cue(tr):
    fig = plt.figure(figsize=(12.3, 3.55))
    ax = fig.add_axes([0.0, 0.0, 0.60, 1.0])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100 * 3.55 / (12.3 * 0.60))        # equal x/y scale for the left panel (axes are 0.6 of the width)
    ax.axis("off")
    ymax = ax.get_ylim()[1]
    h = set(int(i) for i in tr["h"])
    x0, cw = 26.0, 73.0 / 28
    ax.text(1, ymax - 3.0, "28 coordinates of the cue: 26 observed, 2 hidden (outage)", fontsize=13, fontweight="bold", va="center")
    rows = ((ymax - 12.0, "0", "fixed memory M\nsees 0 there"), (ymax - 22.0, "×", "mask-aware ridge\nignores them"))
    for row_y, mark, lab in rows:
        for i in range(28):
            hid = i in h
            ax.add_patch(plt.Rectangle((x0 + i * cw, row_y), cw * 0.9, 6.0, fc=AMBER if hid else PANEL_HI, ec=BG, lw=0.6))
            if hid:
                ax.text(x0 + i * cw + cw * 0.45, row_y + 3.0, mark, ha="center", va="center", fontsize=13, color=BG, fontweight="bold")
        ax.text(x0 - 1.2, row_y + 3.0, lab, ha="right", va="center", fontsize=11.5, color=MUTED, linespacing=1.2)
    steps = [("26 observed\ncoordinates $z_O$", DEEP, CYAN), ("solve for the\nmixture $c$", DEEP, CYAN), ("read hidden\n$\\hat{z}_H = A_H\\,c$", DEEP, CYAN), (f"estimate\n{tr['est'][0]:.2f} °C", CYAN, CYAN)]
    for x, (t, fc, ec) in zip([1, 26, 51, 76], steps):
        box(ax, x, 4.5, 22.5, 14.0, t, fc=fc, ec=ec, size=12.5, bold=(fc == CYAN), color=BG if fc == CYAN else INK)
    for x in (23.7, 48.7, 73.7):
        arrow(ax, x, 11.5, x + 2.0, 11.5, lw=1.8)
    ax2 = fig.add_axes([0.71, 0.21, 0.27, 0.52])
    c = np.asarray(tr["c"])
    ax2.bar(np.arange(1, 10), c, color=[CYAN if v >= 0 else SLATE for v in c], width=0.62)
    ax2.axhline(0, color=MUTED, lw=0.8)
    ax2.set_xticks(range(1, 10))
    ax2.set_xlabel("stored pattern #", fontsize=12)
    ax2.set_ylabel("coefficient $c_j$", fontsize=12)
    _style_axes(ax2)
    ax2.grid(axis="x", visible=False)
    fig.text(0.70, 0.90, f"mixture c of the stored patterns\n(‖c‖ = {tr['c_norm']:.2f})", fontsize=13, fontweight="bold", va="center", linespacing=1.25)
    save(fig, "navy_cue.png")


# ------------------------------------------------------------------------------------------------ slide 7
def decision(cal):
    fig, ax = _canvas(5.9, 3.75)                       # ymax = 63.6
    box(ax, 1, 51.0, 64, 11.5, "score s: RMS distance of the OBSERVED\nreadings to the nearest stored pattern", fc=DEEP, ec=SLATE, size=12)
    box(ax, 1, 34.5, 64, 10.0, f"1  familiar?   s ≤ τ   (τ = {cal:.3f})", fc=PANEL, size=13)
    box(ax, 1, 17.0, 64, 12.5, "2  validity policy passes?\nfinite, std ≥ 0, ≤ 2 missing,\nassumed pressure floor", fc=PANEL, size=12)
    box(ax, 1, 0.8, 64, 11.0, "ACCEPT: proposal offered", fc=CYAN, ec=CYAN, size=13.5, color=BG, bold=True)
    box(ax, 71.5, 19.0, 28, 23.0, "FLAG\nreasons given;\nestimate shown,\nnot accepted", fc=DEEP, ec=AMBER, size=12.5, color=AMBER, bold=True, lw=2.2)
    arrow(ax, 33, 50.8, 33, 44.8)
    arrow(ax, 33, 34.3, 33, 29.8)
    arrow(ax, 33, 16.8, 33, 12.1)
    ax.text(34.5, 32.0, "yes", fontsize=12, color=CYAN, fontweight="bold", va="center")
    ax.text(34.5, 14.4, "yes", fontsize=12, color=CYAN, fontweight="bold", va="center")
    arrow(ax, 65.3, 39.5, 71.2, 35.0, color=AMBER)
    arrow(ax, 65.3, 23.5, 71.2, 27.0, color=AMBER)
    ax.text(66.0, 42.8, "no", fontsize=12, color=AMBER, fontweight="bold")
    ax.text(66.0, 19.6, "no", fontsize=12, color=AMBER, fontweight="bold")
    save(fig, "navy_decision.png")


def calibration(s_ts3, s_ps4):
    g = json.loads((ROOT / "results" / "gate_calibration.json").read_text(encoding="utf-8"))
    s0 = g["seed0_random"]
    edges = np.array(s0["edges"])
    ctr = (edges[:-1] + edges[1:]) / 2
    row = next(r for r in g["rows"] if r["split"] == "random" and r["seed"] == 0)
    dens_v = np.array(s0["val_counts"], float) / row["n_val_scores"] / (edges[1] - edges[0])
    dens_t = np.array(s0["test_counts"], float) / (row["n_test"] * row["n_masks"]) / (edges[1] - edges[0])
    tau = s0["tau"]
    fig, ax = plt.subplots(figsize=(6.5, 3.75))
    fig.subplots_adjust(left=0.115, right=0.985, bottom=0.17, top=0.97)
    top = max(dens_v.max(), dens_t.max()) * 1.32
    ax.fill_between(ctr, dens_v, step="mid", color=CYAN, alpha=0.55, label=f"validation scores (n = {row['n_val_scores']:,}): set τ")
    ax.step(ctr, dens_t, where="mid", color=INK, lw=1.4, label=f"test scores (n = {row['n_test'] * row['n_masks']:,}): not used")
    ax.axvline(tau, color=AMBER, lw=2.2)
    ax.set_xlim(0, 2.6)
    ax.set_ylim(0, top)
    ax.text(tau + 0.06, top * 0.76, f"τ = {tau:.3f}\n80% of validation\nscores lie below", color=AMBER, fontsize=12, va="top", fontweight="bold")
    ax.text(tau - 0.04, top * 0.93, "ACCEPT", color=CYAN, fontsize=12, ha="right", va="center", fontweight="bold")
    ax.text(tau + 0.06, top * 0.93, "FLAG", color=AMBER, fontsize=12, ha="left", va="center", fontweight="bold")
    ax.annotate(f"TS3 case s = {s_ts3:.3f}", xy=(s_ts3, 0), xytext=(0.78, top * 0.30), fontsize=12, color=CYAN, fontweight="bold", va="center",
                arrowprops=dict(arrowstyle="-|>", color=CYAN, lw=1.6, mutation_scale=13))
    ax.text(2.55, top * 0.07, f"PS4 case s = {s_ps4:.2f} →", fontsize=11.5, color=AMBER, ha="right", fontweight="bold")
    ax.set_xlabel("gate score s (observed coordinates only)", fontsize=12.5)
    ax.set_ylabel("density", fontsize=12.5)
    ax.legend(frameon=False, fontsize=11, loc="upper right", handlelength=1.2, labelcolor=INK, bbox_to_anchor=(1.0, 1.0))
    _style_axes(ax)
    save(fig, "navy_calibration.png")


# ------------------------------------------------------------------------------------------------ slide 8
def protocol(counts, rows):
    """Slide 8: one case (hide -> propose -> decide -> reveal), then the offline replay of eight cycles through the real recover() (rows come from demo/live_demo.py::replay_rows), then the data split as a thin strip."""
    fig, ax = _canvas(12.4, 4.55)                      # ymax = 36.7
    ax.text(0.5, 35.4, "ONE CASE", fontsize=12.5, fontweight="bold", color=MUTED, va="center")
    spec = [(0.5, "1  HIDE\nknown sensor's mean + std\n= NaN (simulated outage)", BG, AMBER, "--", INK, False),
            (26.0, "2  PROPOSE\nrecover(): stored patterns\n+ observed sensors", PANEL_HI, CYAN, "-", INK, False),
            (51.5, "3  DECIDE\nACCEPT or FLAG\n(ridge gate + validity)", CYAN, CYAN, "-", BG, True),
            (77.0, "4  REVEAL\nmeasured value read only\nnow, to score (offline)", BG, AMBER, "--", INK, False)]
    for x, t, fc, ec, ls, col, bold in spec:
        box(ax, x, 24.0, 22.5, 9.4, t, fc=fc, ec=ec, ls=ls, size=13.2, bold=bold, color=col, lw=2.2)
    for x0 in (23.1, 48.6, 74.1):
        arrow(ax, x0, 28.7, x0 + 2.6, 28.7, lw=2.2)
    n_acc, n_flag = sum(r["status"] == "ACCEPT" for r in rows), sum(r["status"] == "FLAG" for r in rows)
    ax.text(0.5, 21.9, f"OFFLINE REPLAY · the real recover() on {len(rows)} measured cycles chosen in advance (every 50th, one sensor each)", fontsize=12.5, fontweight="bold", color=INK, va="center")
    w, g = 11.0, 1.571
    for i, r in enumerate(rows):
        x = 0.5 + i * (w + g)
        flag = r["status"] == "FLAG"
        box(ax, x, 11.6, w, 8.4, "", fc=BG if flag else DEEP, ec=AMBER if flag else CYAN, lw=2.4 if flag else 1.5)
        ax.text(x + w / 2, 17.9, r["sensor"], ha="center", va="center", fontsize=13.5, fontweight="bold", color=AMBER if flag else INK)
        ax.text(x + w / 2, 15.6, f"cycle {r['cycle']}", ha="center", va="center", fontsize=11, color=MUTED)
        ax.text(x + w / 2, 13.2, r["status"], ha="center", va="center", fontsize=12.5, fontweight="bold", color=AMBER if flag else CYAN)
    ax.text(0.5, 9.7, f"a demo trace: {n_acc} ACCEPT, {n_flag} FLAG on these eight cases, not an acceptance-rate estimate", fontsize=12.5, color=AMBER, va="center", style="italic")
    ax.text(0.5, 6.9, "data split, made BEFORE anything is fitted (60 / 20 / 20, stratified by pump state; seed 0)", fontsize=11.5, color=MUTED, va="center")
    w3 = [counts["train"], counts["val"], counts["test"]]
    tot, x, span = sum(w3), 0.5, 99.0
    spec2 = [("TRAIN", "patterns, scaler, readout weights", PANEL_HI, CYAN), ("VAL", "λ, τ, η, epoch", PANEL, PERI), ("TEST", "only evaluates", DEEP, INK)]
    for (nm, what, fc, ec), n in zip(spec2, w3):
        ww = span * n / tot
        box(ax, x, 0.7, ww - 0.7, 5.0, f"{nm} {n:,}: {what}", fc=fc, ec=ec, size=11.3, lw=1.4)
        x += ww
    save(fig, "navy_protocol.png")


# ------------------------------------------------------------------------------------------------ slide 9
def demo_sequence(d):
    """d: est, unit, score, tau (the ridge proposal and decision) and l_mean (the trained candidate's estimate): everything the screen shows BEFORE Enter, both computed from the same masked cue by
    LiveSession.propose(). Nothing the reveal shows (the measured value, either error) is drawn here: the audience must not see it in advance."""
    fig, ax = _canvas(12.4, 5.2)                       # ymax = 41.9
    u = d["unit"]
    ax.text(0.5, 38.9, "BEFORE ENTER · two proposals from the same masked cue", fontsize=14, fontweight="bold", color=CYAN, va="center")
    box(ax, 0.5, 14.4, 15.6, 20.6, "", fc=BG, ec=AMBER, ls="--", lw=2.4)
    ax.text(8.3, 31.6, "1  HIDE", ha="center", va="center", fontsize=16, fontweight="bold", color=AMBER)
    ax.text(8.3, 24.0, "TS3 mean and std\nare NaN\n13 sensors\nobserved", ha="center", va="center", fontsize=14, color=INK, linespacing=1.3)
    ax.text(8.3, 12.6, "cycle_cue(): NaN mask", ha="center", va="center", fontsize=12, color=MUTED, style="italic")
    box(ax, 19.2, 24.6, 22.4, 10.4, f"2  RIDGE · live proposal\nestimate {d['est']:.2f} {u}\nscore s = {d['score']:.3f}, τ = {d['tau']:.3f}", fc=PANEL, ec=CYAN, size=13.2, lw=2.4)
    box(ax, 44.0, 24.6, 15.0, 10.4, "3  DECIDE\nACCEPT\ns ≤ τ and\nvalidity passes", fc=CYAN, ec=CYAN, size=13.2, bold=True, color=BG, lw=2.4)
    arrow(ax, 41.9, 29.8, 43.7, 29.8, lw=2.4)
    ax.text(30.4, 22.9, "recover()", ha="center", va="center", fontsize=12, color=MUTED, style="italic")
    ax.text(51.5, 22.9, "gate + validity", ha="center", va="center", fontsize=12, color=MUTED, style="italic")
    box(ax, 19.2, 12.0, 41.8, 8.8, f"2′  TRAINED NEURAL MEMORY · tested candidate\nestimate {d['l_mean']:.2f} {u} · no ACCEPT / FLAG decision", fc=BG, ec=PERI, ls="--", size=13.2, lw=2.2)
    ax.text(40.1, 10.3, "learned_estimate(): same cue, no gate", ha="center", va="center", fontsize=12, color=MUTED, style="italic")
    ax.plot([65.0, 65.0], [11.0, 38.6], color=AMBER, lw=2.2, ls=(0, (4, 3)), zorder=0.5)
    box(ax, 62.0, 24.4, 6.0, 3.8, "Enter", fc=BG, ec=AMBER, size=13, bold=True, color=AMBER, lw=2.0, rounding=1.2)
    ax.text(69.0, 38.9, "AFTER ENTER · evaluation only", fontsize=14, fontweight="bold", color=AMBER, va="center")
    box(ax, 69.0, 24.6, 30.5, 10.4, "4  REVEAL\nthe withheld TS3 measurement", fc=BG, ec=AMBER, ls="--", size=13.2, lw=2.2)
    ax.text(84.2, 22.9, "LiveSession.reveal()", ha="center", va="center", fontsize=12, color=MUTED, style="italic")
    box(ax, 69.0, 12.0, 30.5, 8.8, "5  SCORE BOTH\nthe error of each method", fc=BG, ec=AMBER, ls="--", size=13.2, lw=2.2)
    ax.text(84.2, 10.3, "values appear in the terminal, not here", ha="center", va="center", fontsize=12, color=MUTED, style="italic")
    box(ax, 0.5, 4.7, 99.0, 3.6, "Neither estimate reads the hidden value; only the ridge proposal gets ACCEPT / FLAG", fc=DEEP, ec=SLATE, size=14, color=INK, lw=1.4)
    box(ax, 0.3, 0.2, 99.2, 3.6, "Then PS4: the same sequence ends in FLAG, and shows a failure on purpose", fc=BG, ec=AMBER, size=14.5, color=INK, lw=1.8)
    save(fig, "navy_demo.png")


# ------------------------------------------------------------------------------------------------ slide 10
LABEL = {"zero_fill": "Zero fill", "nearest_prototype": "Nearest stored pattern", "correlation": "Correlation  B Aᵀ", "pseudo_inverse": "Pseudo-inverse  B A⁺",
         "error_correction": "Error correction", "masked_ridge": "Mask-aware ridge (ours)"}


def main_chart():
    s = pd.read_csv(ROOT / "results" / "summary.csv")

    def get(exp, m):
        d = s[(s.experiment == exp) & (s.k_hidden == 1) & (s.sigma == 0.0) & (s.method == m)] if exp != "grouped" else s[(s.experiment == "grouped") & (s.k_hidden == 1) & (s.method == m)]
        return float(d.masked_rmse_mean.iloc[0]), float(d.masked_rmse_std.iloc[0])
    order = ["masked_ridge", "nearest_prototype", "pseudo_inverse", "error_correction", "zero_fill", "correlation"]
    fig, ax = plt.subplots(figsize=(6.9, 4.25))
    fig.subplots_adjust(left=0.375, right=0.975, bottom=0.14, top=0.99)
    y = np.arange(len(order))[::-1]
    for dy, exp, col, lab in ((0.2, "main", CYAN, "ordinary split"), (-0.2, "grouped", SLATE, "grouped split")):
        v = [get(exp, m) for m in order]
        ax.barh(y + dy, [a for a, _ in v], height=0.36, color=col, label=lab)
        ax.errorbar([a for a, _ in v], y + dy, xerr=[b for _, b in v], fmt="none", ecolor=INK, elinewidth=0.9, capsize=2.2, capthick=0.9)
        for yi, (a, sd) in zip(y + dy, v):
            ax.text(a + sd + 0.05, yi, f"{a:.2f}", va="center", fontsize=11, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([LABEL[m] for m in order], fontsize=12)
    ax.axvline(get("main", "zero_fill")[0], color=MUTED, lw=1.0, ls=":")
    ax.text(get("main", "zero_fill")[0] + 0.04, y[0] + 0.5, "zero fill", fontsize=10.5, color=MUTED, va="center")
    ax.set_xlim(0, 3.0)
    ax.set_xlabel("Hidden-feature RMSE (standardized units)", fontsize=12.5)
    ax.legend(loc="lower right", frameon=False, fontsize=11.5, handlelength=1.2, bbox_to_anchor=(1.0, 0.30), labelcolor=INK)
    _style_axes(ax)
    ax.grid(axis="y", visible=False)
    for lab, m in zip(ax.get_yticklabels(), order):
        lab.set_color(CYAN if m == "masked_ridge" else INK)
        if m == "masked_ridge":
            lab.set_fontweight("bold")
    save(fig, "navy_main.png")


def readouts():
    """Slide 6: the stored TRAIN patterns feed (i) the live ridge path and (ii) the trained error-correction readout; both read the SAME observed cue z_O. Only the ridge is the live estimator."""
    fig, ax = _canvas(12.4, 3.3)                       # ymax = 26.6
    ax.text(0.8, 25.2, "stored patterns A (TRAIN)", fontsize=14, fontweight="bold", va="center")
    x0, cw = 0.8, 2.15
    for i in range(9):                                 # the stored matrix: 26 observed rows over 2 hidden rows, nine columns
        ax.add_patch(plt.Rectangle((x0 + i * cw, 9.6), cw * 0.9, 12.6, fc=PANEL_HI, ec=BG, lw=0.8))
        ax.add_patch(plt.Rectangle((x0 + i * cw, 5.4), cw * 0.9, 3.6, fc=AMBER, ec=AMBER, lw=0.0))
        if i < 8:
            ax.add_patch(plt.Rectangle((x0 + i * cw + cw * 0.9, 5.4), cw * 0.1, 3.6, fc=AMBER, ec=AMBER, lw=0.0))
    ax.text(x0 + 4.5 * cw, 16.0, "$A_O$\n26 observed rows", ha="center", va="center", fontsize=14, color=INK, linespacing=1.25)
    ax.text(x0 + 4.5 * cw, 7.2, "$A_H$: 2 hidden rows", ha="center", va="center", fontsize=12.5, color=BG, fontweight="bold")
    ax.text(0.8, 2.4, "known outage: hidden rows\nare never read from the cue", fontsize=12.5, color=AMBER, va="center", style="italic", linespacing=1.2)
    ax.text(25.0, 25.3, "RIDGE · live path: closed form, solved for every cue", fontsize=13.5, fontweight="bold", color=CYAN, va="center")
    top = [(25.0, 22.5, "same observed cue $z_O$\nsolve for the mixture $c$", PANEL_HI, False), (51.0, 22.5, "read the hidden rows\n$\\hat{z}_H = A_H\\,c$", PANEL_HI, False), (77.0, 22.5, "ridge proposal\n→ ACCEPT / FLAG", CYAN, True)]
    for x, w, t, fc, live in top:
        box(ax, x, 15.2, w, 8.8, t, fc=fc, ec=CYAN, size=14, bold=live, color=BG if live else INK, lw=2.4)
    arrow(ax, 47.7, 19.6, 50.7, 19.6)
    arrow(ax, 73.7, 19.6, 76.7, 19.6)
    ax.text(25.0, 12.9, "TRAINED MEMORY · tested comparison: Chapter 2 error-correction rule", fontsize=13.5, fontweight="bold", color=PERI, va="center")
    bot = [("stored TRAIN pairs\n$A_O \\rightarrow A_H$", DEEP), ("error-correction\nweights $W_{H,O}$\n(validation-selected)", DEEP), ("same observed\ncue $z_O$", DEEP), ("learned estimate\n$W_{H,O}\\,z_O$\nno gate", BG)]
    bx = [25.0 + i * 19.4 for i in range(4)]
    for x, (t, fc) in zip(bx, bot):
        box(ax, x, 1.8, 16.0, 9.2, t, fc=fc, ec=PERI, ls="--", size=12.3, lw=1.9)
    for x in bx[:3]:
        arrow(ax, x + 16.1, 6.4, x + 19.2, 6.4, color=PERI, ls="--")
    arrow(ax, 20.3, 17.5, 24.7, 19.0, color=CYAN, lw=2.2)
    arrow(ax, 20.3, 12.0, 24.7, 6.6, color=PERI, ls="--", lw=2.0)
    save(fig, "navy_readouts.png")


def choice():
    """Slide 10: ONE compact comparison, five-seed mean hidden-feature RMSE, ridge (live) versus the trained readout (tested), on both splits. The numbers come from results/masked_learning_runs.csv."""
    runs = pd.read_csv(ROOT / "results" / "masked_learning_runs.csv")
    m = {sp: runs[(runs.split == sp) & (runs.sigma == 0.0)].pivot(index="seed", columns="method", values="masked_rmse").mean() for sp in ("random", "grouped")}
    fig, ax = _canvas(5.85, 2.75)                      # ymax = 47
    ax.text(0.8, 44.6, "five-seed mean hidden-feature RMSE (lower is better)", fontsize=12, color=MUTED, va="center")
    ax.text(51.0, 35.0, "Ridge\n(live)", fontsize=13.5, fontweight="bold", color=CYAN, ha="center", va="center", linespacing=1.15)
    ax.text(83.5, 35.0, "Trained readout\n(tested)", fontsize=13.5, fontweight="bold", color=PERI, ha="center", va="center", linespacing=1.15)
    for y, lab, key in ((15.2, "Ordinary split", "random"), (1.6, "Grouped split", "grouped")):
        ax.text(1.0, y + 6.0, lab, fontsize=13.5, color=INK, va="center")
        box(ax, 37.0, y, 28.0, 12.0, f"{m[key].masked_ridge:.3f}", fc=PANEL_HI, ec=CYAN, size=19, bold=True, lw=2.0)
        box(ax, 68.0, y, 31.0, 12.0, f"{m[key].lms_selected:.3f}", fc=DEEP, ec=PERI, ls="--", size=19, bold=True, lw=1.8)
    save(fig, "navy_choice.png")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    import walkthrough as W
    from livenums import LIVE
    model, X, ids, prof = W.load()
    tr = W.trace(model, X, 405, "TS3")
    gcal = json.loads((ROOT / "results" / "gate_calibration.json").read_text(encoding="utf-8"))
    row = next(r for r in gcal["rows"] if r["split"] == "random" and r["seed"] == 0)
    assert abs(row["tau"] - model.tau) < 1e-12
    L3, L4 = LIVE["TS3"], LIVE["PS4"]
    problem()
    idea()
    arch(model.tau)
    cue(tr)
    decision(model.tau)
    calibration(L3["res"].score, L4["res"].score)
    sys.path.insert(0, str(ROOT / "demo"))
    import live_demo as LD
    sess = LD.LiveSession(*LD.load_bundle())                  # the real saved bundle; the replay below runs the actual recover() path
    protocol({"train": row["n_train"], "val": row["n_val"], "test": row["n_test"]}, LD.replay_rows(sess))
    import recovery as _rec
    from livenums import HELD, MODEL
    lrn = _rec.learned_estimate(MODEL, _rec.cycle_cue(HELD[405], MODEL.missing_features("TS3")[1]), "TS3")
    demo_sequence({"est": L3["est"].mean, "unit": "°C", "score": L3["res"].score, "tau": L3["res"].threshold, "l_mean": lrn.mean})
    main_chart()
    readouts()
    choice()
    print("wrote", ", ".join(sorted(p.name for p in OUT.glob("navy_*.png"))))


if __name__ == "__main__":
    main()
