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


# ------------------------------------------------------------------------------------------------ slide 4
def arch(cal):
    fig, ax = _canvas(12.3, 6.1)                       # ymax = 49.59
    # stored panel (top) and run-time panel (bottom): different fills so the split reads at a glance
    ax.add_patch(FancyBboxPatch((0.4, 28.4), 99.2, 20.8, boxstyle="round,pad=0,rounding_size=1.4", fc="#123761", ec=CYAN, lw=2.0))
    ax.text(2.0, 45.4, "STORED IN THE MODULE", fontsize=15.5, fontweight="bold", color=CYAN, va="center")
    ax.text(2.0, 42.2, "fitted before use,\nfixed at run time", fontsize=13, color=INK, va="top", linespacing=1.25)
    ax.add_patch(FancyBboxPatch((0.4, 0.4), 99.2, 24.2, boxstyle="round,pad=0,rounding_size=1.4", fc=DEEP, ec=MUTED, lw=1.6))
    ax.text(2.0, 21.6, "AVAILABLE AT RUN TIME", fontsize=15.5, fontweight="bold", color=INK, va="center")
    ax.text(2.0, 18.6, "one cycle, one known missing sensor", fontsize=12.5, color=MUTED, va="center")
    # stored boxes sit directly above the steps that use them
    sw, sx = 14.7, [1.4 + i * 16.2 for i in range(6)]
    cx = [x + sw / 2 for x in sx]
    stored = [(2, "Scaler: mean μ, std σ\nof the 28 features\n(1,323 training\ncycles)"),
              (3, "Nine stored patterns\n(keys A, k-means,\n3 per pump state)\nridge λ = 0.1"),
              (4, f"Gate threshold\nτ = {cal:.3f}\n(validation cycles)\n+ validity policy")]
    for i, t in stored:
        box(ax, cx[i] - 7.9, 30.4, 15.8, 15.2, t, fc=PANEL_HI, ec=CYAN, size=12.5, lw=1.5)
        arrow(ax, cx[i], 30.3, cx[i], 15.9, color=CYAN, lw=2.0)
    arrow(ax, cx[3] + 7.0, 30.3, cx[4] - 4.2, 15.9, color=MUTED, ls="--", lw=1.3)      # the score also uses the stored patterns
    labels = ["1  Features\n28 numbers\n(mean, std)", "2  Outage mask\nsensor S known\nmissing: NaN", "3  Standardize\nobserved\ncoordinates", "4  Reconstruct\nmissing values\n(observed only)", "5  Decide\nscore s vs τ\n+ validity", "6  Output\nproposal +\nACCEPT / FLAG"]
    for i, t in enumerate(labels):
        last = i == 5
        box(ax, sx[i], 5.7, sw, 10.0, t, fc=CYAN if last else DEEP, ec=AMBER if i == 1 else CYAN, size=12.5, bold=last, color=BG if last else INK, lw=2.0 if i == 1 else 1.5,
            ls="--" if i == 1 else "-")
    for i in range(5):
        arrow(ax, sx[i] + sw + 0.1, 10.7, sx[i + 1] - 0.1, 10.7, lw=2.0)
    ax.text(2.0, 2.5, "Evaluation only, not part of the module: the outage is simulated; the measured value is revealed afterwards", fontsize=11.5, color=AMBER, va="center", style="italic")
    box(ax, 77.0, 1.0, 21.5, 3.0, "supervisory system: proposed, not built", fc=DEEP, ec=SLATE, ls="--", size=9.5, color=MUTED, lw=1.1, rounding=0.8)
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
def protocol(counts):
    fig, ax = _canvas(12.4, 4.55)                      # ymax = 36.7
    box(ax, 0.5, 24.0, 18.5, 11.0, "2,205 measured\n60 s cycles\n(UCI dataset 447)", fc=DEEP, ec=SLATE, size=14)
    arrow(ax, 19.4, 29.5, 24.6, 29.5)
    ax.text(25, 35.0, "split BEFORE anything is fitted: 60 / 20 / 20, stratified by pump state (seed 0)", fontsize=14, fontweight="bold", va="center")
    w = [counts["train"], counts["val"], counts["test"]]
    tot, x, span = sum(w), 25.0, 74.5
    spec = [("TRAIN", PANEL_HI, CYAN), ("VAL", PANEL, "#7FA8FF"), ("TEST", DEEP, INK)]
    for (nm, fc, ec), n in zip(spec, w):
        ww = span * n / tot
        box(ax, x, 26.0, ww - 0.8, 7.2, f"{nm}  {n:,}", fc=fc, ec=ec, size=13.5, bold=True)
        x += ww
    ax.text(25, 23.2, "scaler and the nine patterns", fontsize=12.5, color=INK, va="center")
    ax.text(25 + span * (w[0]) / tot, 23.2, "λ and the gate τ", fontsize=12.5, color=INK, va="center")
    ax.text(25 + span * (w[0] + w[1]) / tot, 23.2, "only evaluates", fontsize=12.5, color=INK, va="center")
    box(ax, 0.5, 1.5, 47.5, 16.0, "On TEST cycles the outage is SIMULATED:\nthe known sensor's mean and std are withheld;\nthe measured value is only the answer key", fc=BG, ec=AMBER, size=15, ls="--", lw=2.0, color=INK)
    box(ax, 51.5, 1.5, 48.0, 16.0, "Same cue for every method:\nzero fill, nearest pattern, three Chapter 2 memories,\nmask-aware ridge. Error = RMSE on the hidden\nfeatures; 5 seeds; ordinary + grouped split", fc=DEEP, ec=CYAN, size=15)
    save(fig, "navy_protocol.png")


# ------------------------------------------------------------------------------------------------ slide 9
def demo_sequence(d):
    """d: dict with est, unit, score, tau, truth, err for the TS3 example, computed from the real recover() call."""
    fig, ax = _canvas(12.4, 5.2)                       # ymax = 41.9
    y, h, w = 13.6, 22.0, 21.4
    xs = [0.5, 25.3, 50.1, 78.0]
    heads = ["1  HIDE", "2  PROPOSE", "3  DECIDE", "4  REVEAL"]
    bodies = [f"TS3 mean and std\nare NaN\n13 sensors observed", f"estimate {d['est']:.2f} {d['unit']}\nscore s = {d['score']:.3f}\nτ = {d['tau']:.3f}", "ACCEPT\n\ns ≤ τ and\nvalidity passes", f"measured {d['truth']:.2f} {d['unit']}\nerror {d['err']} {d['unit']}\nread only now"]
    for i, (x, hd, bd) in enumerate(zip(xs, heads, bodies)):
        amber = i in (0, 3)
        accept = i == 2
        box(ax, x, y, w, h, "", fc=CYAN if accept else (BG if amber else PANEL), ec=AMBER if amber else CYAN, ls="--" if amber else "-", lw=2.4)
        col = BG if accept else (AMBER if amber else CYAN)
        ax.text(x + w / 2, y + h - 3.4, hd, ha="center", va="center", fontsize=17, fontweight="bold", color=col)
        ax.text(x + w / 2, y + h / 2 - 2.2, bd, ha="center", va="center", fontsize=16, color=BG if accept else INK, linespacing=1.35, fontweight="bold" if accept else "normal")
    for i in range(3):
        arrow(ax, xs[i] + w + 0.3, y + h / 2, xs[i + 1] - 0.3, y + h / 2, lw=2.4, color=AMBER if i == 2 else CYAN)
    ax.text((xs[2] + w + xs[3]) / 2, y + h / 2 + 2.4, "Enter", ha="center", va="center", fontsize=14, color=AMBER, fontweight="bold")
    ax.text(0.5, y + h + 3.6, "simulated outage", fontsize=14, color=AMBER, va="center", style="italic")
    ax.text(78.0, y + h + 3.6, "evaluation only", fontsize=14, color=AMBER, va="center", style="italic")
    box(ax, 0.5, 1.4, 99.0, 7.4, "Then PS4: the same sequence ends in FLAG, and shows a failure on purpose", fc=BG, ec=AMBER, size=16, color=INK, lw=1.8)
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
    protocol({"train": row["n_train"], "val": row["n_val"], "test": row["n_test"]})
    err = L3["est"].mean - L3["truth"][0]
    demo_sequence({"est": L3["est"].mean, "unit": "°C", "score": L3["res"].score, "tau": L3["res"].threshold, "truth": L3["truth"][0], "err": f"{err:+.2f}".replace("-", "−")})
    main_chart()
    print("wrote", ", ".join(sorted(p.name for p in OUT.glob("navy_*.png"))))


if __name__ == "__main__":
    main()
