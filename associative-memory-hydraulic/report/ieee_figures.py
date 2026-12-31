"""Column-width figures for the eight-page IEEE-style report (8.6 cm wide, 7 pt text), drawn from results/ only. Run: python report/ieee_figures.py

ieee_fig1_architecture.png   the neural-memory architecture (before use, run time, offline reveal)
ieee_fig2_main.png     hidden-feature error of the six methods, ordinary and grouped split
ieee_fig3_gate.png     risk-coverage of the gate (mask-aware ridge) and accepted-vs-flagged error per sensor
ieee_fig4_live.png     the accepted (TS3) and flagged (PS4) live examples, every method on the same cue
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
OUT = ROOT / "results" / "figures"
W = 3.4                                                                     # inches = 8.6 cm: one IEEE column
INK, MUTED, GRID = "#1f2933", "#6b7280", "#d9dde3"
BLUE, ORANGE, GREY, LIGHT = "#1f5fa8", "#c2570c", "#8b95a1", "#cfe0f3"      # proposal / failure-flag / baselines / system boxes
LABEL = {"zero_fill": "Zero fill", "nearest_prototype": "Nearest stored pattern", "correlation": "Correlation  B Aᵀ", "pseudo_inverse": "Pseudo-inverse  B A⁺",
         "error_correction": "Error correction", "masked_ridge": "Mask-aware ridge (ours)"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6.8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})


def _save(fig, name):
    fig.savefig(OUT / name, dpi=300, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    plt.close(fig)


def architecture():
    """Fig. 1: the neural-memory architecture, full text width: (a) what is built before use, (b) one known outage at run time, (c) the offline reveal. Drawn 1:1 (7.2 in), so point sizes are print sizes."""
    FW, FH = 7.2, 5.05
    PUR, PALE, TRAINF, ORF = "#5b3f9e", "#eef4fb", "#f1ecfa", "#fdf1e8"
    fig = plt.figure(figsize=(FW, FH))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, FW)
    ax.set_ylim(0, FH)
    ax.axis("off")

    def panel(y0, y1, title, fc, ec, ls="-"):
        ax.add_patch(FancyBboxPatch((0.03, y0), FW - 0.06, y1 - y0, boxstyle="round,pad=0,rounding_size=0.08", fc=fc, ec=ec, lw=0.9, ls=ls))
        ax.text(0.12, y1 - 0.07, title, ha="left", va="top", fontsize=8.2, fontweight="bold", color=INK)

    def box(x, y, w, h, text, ec=BLUE, fc="white", ls="-", fs=7.2, tc=INK, lw=1.0, bold_first=True):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06", fc=fc, ec=ec, lw=lw, ls=ls))
        lines = text.split("\n")
        step = fs * 1.28 / 72
        top = y + h / 2 + step * (len(lines) - 1) / 2
        for i, t in enumerate(lines):
            ax.text(x + w / 2, top - i * step, t, ha="center", va="center", fontsize=fs, color=tc, fontweight="bold" if (bold_first and i == 0) else "normal")

    def arrow(x0, y0, x1, y1, color=INK, ls="-", lw=1.0):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=lw, color=color, ls=ls, shrinkA=0, shrinkB=0, mutation_scale=8))

    def line(xs, ys, color=INK, ls="-", lw=1.0):
        ax.plot(xs, ys, color=color, ls=ls, lw=lw, solid_capstyle="butt")

    # ---------------------------------------------------------------- (a) before use
    panel(3.17, 5.02, "(a) BEFORE USE: built once from measured cycles (TRAIN fits, VAL chooses settings)", PALE, BLUE)
    box(0.12, 3.35, 1.32, 1.35, "TRAIN cycles\n14 sensors, each\n60 s mean and std\n= 28 features\nfit scaler μ, σ", ec=MUTED)
    box(1.64, 3.35, 1.40, 1.35, "")
    ax.text(2.34, 4.57, "9 stored patterns", ha="center", va="center", fontsize=7.4, fontweight="bold")
    for j in range(9):                                                   # nine columns = nine patterns (not neurons, not layers)
        x = 1.80 + j * 0.122
        for i in range(7):
            ax.add_patch(plt.Rectangle((x, 3.80 + i * 0.082), 0.095, 0.07, fc=["#9fc3e6", "#4f86c0", "#cfe0f3"][(i * 3 + j * 5) % 3], ec="none"))
    ax.text(2.34, 3.68, "A: 28 × 9 (unit columns)", ha="center", va="center", fontsize=7)
    ax.text(2.34, 3.50, "k-means, 3 per pump state", ha="center", va="center", fontsize=6.5, color=MUTED)
    box(3.30, 4.18, 2.30, 0.56, "LIVE memory: store A itself\nchoose ridge penalty λ by VAL error", ec=BLUE, lw=1.6)
    box(3.30, 3.25, 2.30, 0.82, "TRAINED candidate (one W per sensor)\nsplit each pattern: 26 observed → 2 hidden\nerror correction learns W (2 × 26)\nchoose η and stopping epoch by VAL error", ec=PUR, fc=TRAINF, fs=6.6)
    box(5.80, 3.35, 1.30, 1.35, "Gate threshold τ\n80% quantile of\nVAL scores from\nobserved cues only;\nno hidden value\nis used", ec=ORANGE)
    arrow(1.44, 4.02, 1.64, 4.02)
    line([3.04, 3.17], [4.02, 4.02])
    line([3.17, 3.17], [3.66, 4.46])
    arrow(3.17, 4.46, 3.30, 4.46)
    arrow(3.17, 3.66, 3.30, 3.66, color=PUR)

    # ---------------------------------------------------------------- (b) one known outage
    panel(0.93, 3.09, "(b) ONE KNOWN SENSOR OUTAGE (run time): nothing is trained here", "white", INK)
    box(0.12, 1.30, 1.28, 1.36, "Same observed cue\n13 working sensors\n× (mean, std)\n= 26 inputs $\\mathregular{z_O}$\nmask: which sensor\nis missing", ec=INK)
    # branch A
    ax.text(1.66, 2.76, "A) LIVE mask-aware memory", ha="left", va="center", fontsize=7.4, color=BLUE, fontweight="bold")
    box(1.66, 2.02, 1.72, 0.62, "match $\\mathregular{z_O}$ to the 9 patterns:\nsolve for c (9 coefficients)\n$\\mathregular{c = (A_O^TA_O + \\lambda I)^{-1}A_O^Tz_O}$", ec=BLUE, lw=1.6, fs=6.7, bold_first=False)
    box(3.57, 2.02, 1.22, 0.62, "$\\mathregular{\\hat{z}_H = A_H\\,c}$\n2 outputs:\nmean and std", ec=BLUE, lw=1.6, fs=7)
    box(4.99, 2.02, 1.08, 0.62, "validity checks\nand gate on $\\mathregular{z_O}$:\ns ≤ τ ?", ec=ORANGE, fs=7, bold_first=False)
    box(6.27, 2.02, 0.83, 0.62, "ACCEPT\nor FLAG", ec=BLUE, fc=BLUE, tc="white", fs=8.2)
    ax.texts[-1].set_fontweight("bold")
    arrow(1.40, 2.33, 1.66, 2.33, color=BLUE, lw=1.6)
    arrow(3.38, 2.33, 3.57, 2.33, color=BLUE, lw=1.6)
    arrow(4.79, 2.33, 4.99, 2.33, color=BLUE, lw=1.6)
    arrow(6.07, 2.33, 6.27, 2.33, color=BLUE, lw=1.6)
    # branch B
    ax.text(1.66, 1.82, "B) TRAINED neural-memory candidate", ha="left", va="center", fontsize=7.4, color=PUR, fontweight="bold")
    box(1.66, 1.12, 1.72, 0.58, "apply the stored W (2 × 26),\nfixed at run time\n$\\mathregular{\\hat{z}_H = W\\,z_O}$", ec=PUR, fc=TRAINF, ls="--", fs=6.9, bold_first=False)
    box(3.57, 1.12, 1.22, 0.58, "2 outputs:\nmean and std\n(no ACCEPT/FLAG)", ec=PUR, fc=TRAINF, ls="--", fs=7)
    arrow(1.40, 1.41, 1.66, 1.41, color=PUR, ls="--", lw=1.4)
    arrow(3.38, 1.41, 3.57, 1.41, color=PUR, ls="--", lw=1.4)
    # inset: what W is, as a neural layer
    ax.add_patch(FancyBboxPatch((5.05, 1.02), 2.05, 0.92, boxstyle="round,pad=0,rounding_size=0.06", fc="white", ec=MUTED, lw=0.8, ls=":"))
    ax.text(6.075, 1.85, "W as a LINEAR 26-to-2 layer", ha="center", va="center", fontsize=6.6, fontweight="bold", color=PUR)
    ins = [(5.62, y) for y in (1.69, 1.56, 1.43, 1.19)]
    outs = [(6.55, 1.56), (6.55, 1.31)]
    for xi, yi in ins:
        for xo, yo in outs:
            ax.plot([xi, xo], [yi, yo], color=PUR, lw=0.5, alpha=0.55, zorder=2)
    for xy in ins + outs:
        ax.add_patch(plt.Circle(xy, 0.045, fc="white", ec=PUR, lw=1.0, zorder=3))
    ax.text(5.62, 1.31, "⋮", ha="center", va="center", fontsize=8, color=PUR)
    ax.text(5.30, 1.44, "26\ninputs", ha="center", va="center", fontsize=6.4)
    ax.text(6.86, 1.44, "2\noutputs", ha="center", va="center", fontsize=6.4)
    ax.text(6.075, 1.09, "no hidden layer, no nonlinearity", ha="center", va="center", fontsize=6.2, color=MUTED)

    # ---------------------------------------------------------------- (c) offline evaluation
    panel(0.03, 0.85, "(c) OFFLINE EVALUATION ONLY (simulated outage)", ORF, ORANGE, ls="--")
    box(0.12, 0.12, 2.35, 0.42, "withheld measured value of the\nhidden sensor: mean and std", ec=ORANGE, fs=7, bold_first=False)
    box(3.62, 0.12, 3.40, 0.42, "reveal, after both proposals and the decision: signed error\n(estimate − measured) and standardized RMSE of BOTH", ec=ORANGE, fs=7, bold_first=False)
    arrow(2.47, 0.33, 3.62, 0.33, color=ORANGE, lw=1.3)
    arrow(4.18, 1.12, 4.18, 0.54, color=ORANGE, ls="--")
    line([4.79, 4.92], [2.14, 2.14], color=ORANGE, ls="--")
    line([4.92, 4.92], [2.14, 0.70], color=ORANGE, ls="--")
    line([4.92, 4.60], [0.70, 0.70], color=ORANGE, ls="--")
    arrow(4.60, 0.70, 4.60, 0.54, color=ORANGE, ls="--")
    fig.savefig(OUT / "ieee_fig1_architecture.png", dpi=300, facecolor="white")
    plt.close(fig)


def calibration():
    """Gate calibration, seed 0 ordinary split: validation scores (where the threshold comes from), test scores (never used for it), and the two live examples."""
    g = json.loads((ROOT / "results" / "gate_calibration.json").read_text(encoding="utf-8"))
    s0 = g["seed0_random"]
    edges = np.array(s0["edges"])
    ctr = (edges[:-1] + edges[1:]) / 2
    v = np.array(s0["val_counts"], float)
    t = np.array(s0["test_counts"], float)
    row = next(r for r in g["rows"] if r["split"] == "random" and r["seed"] == 0)
    dens_v = v / row["n_val_scores"] / (edges[1] - edges[0])
    dens_t = t / (row["n_test"] * row["n_masks"]) / (edges[1] - edges[0])
    fig, ax = plt.subplots(figsize=(W, 1.95))
    ax.fill_between(ctr, dens_v, step="mid", color=LIGHT, label=f"validation (n = {row['n_val_scores']:,}): sets the threshold")
    ax.step(ctr, dens_t, where="mid", color=GREY, lw=0.9, label=f"test (n = {row['n_test'] * row['n_masks']:,}): never used for it")
    ax.axvline(s0["tau"], color=ORANGE, lw=1.0)
    ax.set_xlim(0, 2.6)
    ax.set_ylim(0, max(dens_v.max(), dens_t.max()) * 1.35)
    top = ax.get_ylim()[1]
    ax.text(s0["tau"] + 0.05, top * 0.52, f"threshold {s0['tau']:.3f}\n(80% of validation\nscores are below)", color=ORANGE, fontsize=5.8, va="top")
    ax.annotate("TS3 case 0.113: ACCEPT", xy=(0.113, 0), xytext=(0.62, top * 0.3), fontsize=5.8, color=BLUE, arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=0.7, mutation_scale=6), va="center")
    ax.text(2.57, top * 0.08, "PS4 case 3.984: FLAG →", fontsize=5.8, color=ORANGE, ha="right")
    ax.set_xlabel("gate score s (observed coordinates only)")
    ax.set_ylabel("density")
    ax.legend(frameon=False, fontsize=5.5, loc="upper right", handlelength=1.1)
    ax.grid(color=GRID, lw=0.4)
    _save(fig, "ieee_fig_calibration.png")


def main_results():
    s = pd.read_csv(ROOT / "results" / "summary.csv")

    def get(exp, m):
        d = s[(s.experiment == exp) & (s.k_hidden == 1) & (s.sigma == 0.0) & (s.method == m)] if exp != "grouped" else s[(s.experiment == "grouped") & (s.k_hidden == 1) & (s.method == m)]
        return float(d.masked_rmse_mean.iloc[0]), float(d.masked_rmse_std.iloc[0])
    order = ["masked_ridge", "nearest_prototype", "pseudo_inverse", "error_correction", "zero_fill", "correlation"]
    fig, ax = plt.subplots(figsize=(W, 2.35))
    y = np.arange(len(order))[::-1]
    for dy, exp, col, lab in ((0.19, "main", BLUE, "ordinary split"), (-0.19, "grouped", GREY, "grouped split")):
        v = [get(exp, m) for m in order]
        ax.barh(y + dy, [a for a, _ in v], height=0.34, color=col, label=lab)
        ax.errorbar([a for a, _ in v], y + dy, xerr=[b for _, b in v], fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.5, capthick=0.6)
        for yi, (a, sd) in zip(y + dy, v):
            ax.text(a + sd + 0.05, yi, f"{a:.2f}", va="center", fontsize=6, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([LABEL[m] for m in order])
    ax.axvline(get("main", "zero_fill")[0], color=MUTED, lw=0.6, ls=":")
    ax.set_xlim(0, 3.1)
    ax.set_xlabel("Hidden-feature RMSE (standardized units)")
    ax.legend(loc="upper right", frameon=False, fontsize=6, handlelength=1.1, bbox_to_anchor=(1.0, 0.93))
    ax.grid(axis="x", color=GRID, lw=0.4)
    ax.set_axisbelow(True)
    _save(fig, "ieee_fig2_main.png")


def gate():
    rc = pd.read_csv(ROOT / "results" / "gate_risk_coverage.csv")
    ps = pd.read_csv(ROOT / "results" / "gate_per_sensor.csv")
    fig, (a, b) = plt.subplots(2, 1, figsize=(W, 3.85), gridspec_kw={"height_ratios": [1, 1.0], "hspace": 0.62})
    d = rc[(rc.split == "random") & (rc["keys"] == "centroid") & (rc.k_hidden == 1) & (rc.sigma == 0.0) & (rc.method == "masked_ridge")].groupby("coverage")[["rmse_score_order", "rmse_oracle_order"]].mean()
    allr = float(d.rmse_score_order.iloc[-1])
    a.plot(d.index, d.rmse_score_order, color=BLUE, lw=1.4, marker="o", ms=2.6, label="accept by gate score")
    a.plot(d.index, d.rmse_oracle_order, color=GREY, lw=1.0, ls="--", label="oracle (unreachable)")
    a.axhline(allr, color=MUTED, lw=0.8, ls=":", label="random subset = all cases")
    a.axvline(0.8, color=ORANGE, lw=0.7)
    a.set_ylim(0, 0.66)
    a.text(0.79, 0.02, "validation\ntarget 80%", color=ORANGE, fontsize=5.8, ha="right", va="bottom")
    a.set_xlabel("Fraction of cases accepted (smallest scores first)")
    a.set_ylabel("RMSE of accepted cases")
    a.set_title("(a) Risk-coverage, mask-aware ridge, ordinary split", fontsize=6.8, loc="left")
    a.legend(frameon=False, fontsize=5.8, loc="upper left")
    a.grid(color=GRID, lw=0.4)
    d2 = ps[(ps.split == "random") & (ps["keys"] == "centroid") & (ps.method == "masked_ridge")].groupby("sensor")[["rmse_acc", "rmse_flag"]].mean()
    d2 = d2.sort_values("rmse_flag")
    x = np.arange(len(d2))
    b.bar(x - 0.2, d2.rmse_acc, 0.38, color=BLUE, label="accepted")
    b.bar(x + 0.2, d2.rmse_flag, 0.38, color=ORANGE, label="flagged")
    b.set_xticks(x)
    b.set_xticklabels(d2.index, rotation=60, fontsize=5.8)
    b.set_ylabel("RMSE")
    b.set_title("(b) Accepted vs flagged error by hidden sensor (ridge)", fontsize=6.8, loc="left")
    b.legend(frameon=False, fontsize=6, loc="upper left")
    b.grid(axis="y", color=GRID, lw=0.4)
    b.set_axisbelow(True)
    _save(fig, "ieee_fig3_gate.png")


def live():
    demo = json.loads((ROOT / "results" / "demo_case.json").read_text(encoding="utf-8"))["cases"]
    order = ["masked_ridge", "nearest_prototype", "pseudo_inverse", "error_correction", "zero_fill", "correlation"]
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.15), sharex=False, gridspec_kw={"wspace": 0.12})
    for ax, key, title in zip(axes, ("typical_accepted", "ps4_failure"), ("TS3 (cycle", "PS4 (cycle")):
        c = demo[key]
        K = c["keys"]["centroid"]
        v = [K["rmse_hidden"][m] for m in order]
        y = np.arange(len(order))[::-1]
        ax.barh(y, v, color=[BLUE if m == "masked_ridge" else GREY for m in order], height=0.62)
        for yi, a in zip(y, v):
            ax.text(a + 0.05, yi, f"{a:.2f}", va="center", fontsize=6)
        ax.set_yticks(y)
        ax.set_yticklabels([LABEL[m].replace(" (ours)", "") if ax is axes[0] else "" for m in order])
        ax.set_xlim(0, 3.5)
        ax.set_xlabel("hidden-feature RMSE")
        verdict = "ACCEPT" if K["accepted"] else "FLAG"
        ax.set_title(f"{title} {c['cycle_in_test']})\nscore {K['score']:.2f} vs {K['threshold']:.2f}: {verdict}", fontsize=6.4, loc="left", color=BLUE if K["accepted"] else ORANGE, fontweight="bold")
        ax.grid(axis="x", color=GRID, lw=0.4)
        ax.set_axisbelow(True)
    _save(fig, "ieee_fig4_live.png")


def sweeps():
    s = pd.read_csv(ROOT / "results" / "summary.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.0), gridspec_kw={"wspace": 0.42})
    style = {"zero_fill": (GREY, ":", "zero fill"), "nearest_prototype": ("#5a8f3d", "-", "nearest"), "pseudo_inverse": ("#7a4fa3", "--", "pseudo-inv."), "masked_ridge": (BLUE, "-", "ridge (ours)")}
    d = s[(s.experiment == "noise") & (s.k_hidden == 1)]
    for m, (col, ls, lab) in style.items():
        g = d[d.method == m].sort_values("sigma")
        a.plot(g.sigma, g.masked_rmse_mean, color=col, ls=ls, lw=1.2, marker="o", ms=2.4, label=lab)
    a.set_xlabel("noise σ on observed features")
    a.set_ylabel("hidden-feature RMSE")
    a.set_title("(a) noise", fontsize=6.8, loc="left")
    a.grid(color=GRID, lw=0.4)
    d = s[(s.experiment == "q_sweep") & (s.k_hidden == 1)]
    for m, (col, ls, lab) in style.items():
        if m == "zero_fill":
            continue
        g = d[d.method == m].sort_values("q")
        b.plot(g.q, g.masked_rmse_mean, color=col, ls=ls, lw=1.2, marker="o", ms=2.4)
    b.set_xlabel("stored patterns q")
    b.set_title("(b) number of patterns", fontsize=6.8, loc="left")
    b.grid(color=GRID, lw=0.4)
    a.legend(frameon=False, fontsize=5.6, loc="center left", ncol=1, bbox_to_anchor=(0.04, 0.70), handlelength=1.6)
    _save(fig, "ieee_fig5_sweeps.png")


def course():
    res = json.loads((ROOT / "results" / "results.json").read_text(encoding="utf-8"))
    e3 = res["verification"]["chapter2_exercise_3"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.0), gridspec_kw={"wspace": 0.5, "width_ratios": [1.25, 1]})
    cols = {"0.1": "#8b95a1", "0.5": BLUE, "1.0": ORANGE}
    for eta, h in res["curves"].items():
        h = np.array(h)
        a.semilogy(h[:, 0], np.maximum(h[:, 1], 1e-12), color=cols[eta], lw=1.2, label=f"η = {eta}")
    a.axhline(res["config"]["tol"], color=MUTED, lw=0.6, ls=":")
    a.text(a.get_xlim()[1] * 0.98, res["config"]["tol"] * 1.6, "tolerance", fontsize=5.6, ha="right", color=MUTED)
    a.set_xlabel("epoch")
    a.set_ylabel("training error ‖B − MA‖")
    a.set_title("(a) error-correction rule", fontsize=6.8, loc="left")
    a.legend(frameon=False, fontsize=5.8, loc="lower left")
    a.grid(color=GRID, lw=0.4)
    vals = [e3["input_error"], e3["clean_recall_error"], e3["perturbation_only_output"], e3["output_error"]]
    labs = ["input\nchange", "cross-\ntalk", "noise\neffect", "printed\ntotal"]
    b.bar(range(4), vals, color=[GREY, ORANGE, BLUE, INK], width=0.62)
    for i, v in enumerate(vals):
        b.text(i, v + 0.008, f"{v:.3f}", ha="center", fontsize=5.8)
    b.set_xticks(range(4))
    b.set_xticklabels(labs, fontsize=5.2)
    b.set_ylim(0, 0.34)
    b.set_title("(b) Exercise 3, slides 17–18", fontsize=6.8, loc="left")
    b.grid(axis="y", color=GRID, lw=0.4)
    b.set_axisbelow(True)
    _save(fig, "ieee_fig6_course.png")


def masked_curve():
    """Learning of the trained W. Top two panels: ONE illustrative mask (TS3 hidden, seed 0, ordinary split), every epoch. Bottom panel: the quantity that actually selected the stopping epoch, the
    validation error pooled over all 14 one-sensor masks and noise 0 and 0.5 (same seed and split), at the pre-fixed grid of epochs."""
    c = pd.read_csv(ROOT / "results" / "masked_learning_curve.csv")
    g = pd.read_csv(ROOT / "results" / "masked_learning_validation_grid.csv")
    sel = int(c.selected_epochs.iloc[0])
    eta = float(c.eta.iloc[0])
    g = g[(g.seed == 0) & (g.split == "random") & (g.eta == eta)].sort_values("epochs")
    sel_row = pd.read_csv(ROOT / "results" / "masked_learning_selection.csv")
    ridge_pooled = float(sel_row[(sel_row.seed == 0) & (sel_row.split == "random")].val_rmse_ridge_k1.iloc[0])
    assert int(g.epochs.iloc[int(np.argmin(g.val_rmse.values))]) == sel
    fig, (a, b, d) = plt.subplots(3, 1, figsize=(W, 4.25), sharex=True, gridspec_kw={"hspace": 0.42})
    for ax in (a, b, d):
        ax.set_xscale("symlog", linthresh=1, linscale=0.45)
        ax.axvline(sel, color=ORANGE, lw=0.9)
        ax.grid(color=GRID, lw=0.4)
        ax.tick_params(labelsize=7)

    def mark(ax, x, y, text, dx, dy, color):
        ax.plot([x], [y], "o", ms=3.6, color=color)
        ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6.6, color=color, fontweight="bold")

    GREEN, PUR = "#3f7a2a", "#5b3f9e"
    a.plot(c.epoch, c.train_error, color=GREEN, lw=1.5)
    for e, dx, dy in ((0, 6, -2), (sel, 5, 7), (2000, -20, 8)):
        v = float(c[c.epoch == e].train_error.iloc[0])
        mark(a, e, v, f"{v:.3f}", dx, dy, GREEN)
    a.set_ylim(0, 0.72)
    a.set_title(r"(a) TS3 mask: error on the 9 stored pairs $\mathregular{\Vert A_H - W A_O\Vert}$", fontsize=7, loc="left")
    b.plot(c.epoch, c.val_rmse, color=BLUE, lw=1.5)
    b.axhline(float(c.val_rmse_ridge_k1.iloc[0]), color=MUTED, lw=0.9, ls="--")
    b.text(0.02, float(c.val_rmse_ridge_k1.iloc[0]) - 0.008, "ridge (not iterative): %.3f" % float(c.val_rmse_ridge_k1.iloc[0]), fontsize=6.2, color=MUTED, va="top")
    for e, dx, dy in ((0, 6, -4), (sel, 4, 6), (2000, -18, 8)):
        v = float(c[c.epoch == e].val_rmse.iloc[0])
        mark(b, e, v, f"{v:.3f}", dx, dy, BLUE)
    b.set_ylim(0.93, 1.34)
    b.set_title("(b) TS3 mask only (illustrative): validation RMSE", fontsize=7, loc="left")
    d.plot(g.epochs, g.val_rmse, color=PUR, lw=1.5, marker="o", ms=2.2)
    d.axhline(ridge_pooled, color=MUTED, lw=0.9, ls="--")
    d.text(0.02, ridge_pooled - 0.02, "ridge: %.3f" % ridge_pooled, fontsize=6.2, color=MUTED, va="top")
    for e, dx, dy in ((0, 8, 0), (sel, -8, 8), (2000, -24, 1)):
        v = float(g[g.epochs == e].val_rmse.iloc[0])
        mark(d, e, v, f"{v:.3f}", dx, dy, PUR)
    d.set_ylim(0.5, 1.33)
    d.set_title("(c) all 14 masks, noise 0 and 0.5: the selection criterion", fontsize=7, loc="left")
    d.text(sel * 1.15, 1.15, f"epoch {sel} chosen\n(minimum of c)", fontsize=6.4, color=ORANGE, fontweight="bold")
    d.set_xlabel(f"epoch (learning rate η = {eta:g})", fontsize=7)
    d.set_xticks([0, 1, 10, 30, 100, 1000])
    d.set_xticklabels(["0", "1", "10", "30", "100", "1000"])
    _save(fig, "ieee_fig7_masked_curve.png")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (architecture, calibration, main_results, gate, live, sweeps, course, masked_curve):
        f()
    print("wrote", ", ".join(sorted(p.name for p in OUT.glob("ieee_fig*.png"))))


if __name__ == "__main__":
    sys.exit(main())
