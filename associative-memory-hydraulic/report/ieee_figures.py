"""Column-width figures for the eight-page IEEE-style report (8.6 cm wide, 7 pt text), drawn from results/ only. Run: python report/ieee_figures.py

ieee_fig1_system.png   one system diagram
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


def system():
    """The recovery chain of Fig. 1: ten numbered blocks, what each is fitted on, which are simulation or evaluation only."""
    fig, ax = plt.subplots(figsize=(W, 5.15))
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.1, 15.2)
    ax.axis("off")
    GREYF = "#eef0f3"

    def box(x, y, w, h, title, detail, fc=LIGHT, ec=BLUE, ls="-", tcolor=INK):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.16", fc=fc, ec=ec, lw=0.9, ls=ls))
        ax.text(x + 0.18, y + h - 0.2, title, ha="left", va="top", fontsize=6.3, fontweight="bold", color=tcolor)
        ax.text(x + 0.18, y + h - 0.2 - 0.52, detail, ha="left", va="top", fontsize=5.8, linespacing=1.12, color=tcolor)

    def arrow(x0, y0, x1, y1, ls="-", color=INK):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.8, color=color, ls=ls, shrinkA=0, shrinkB=0, mutation_scale=6.5))

    box(0.1, 13.75, 9.8, 1.35, "Measured 60 s cycle (UCI, 2,205 cycles)", "raw samples of 14 sensors: 60 to 6000 values each", fc="white", ec=MUTED)
    box(0.1, 12.05, 9.8, 1.4, "1  Feature preparation", "mean and std per sensor  →  x: 28 numbers", fc=GREYF, ec=MUTED)
    box(0.1, 10.0, 9.8, 1.75, "2  Outage and mask (SIMULATED here)", "sensor S is known to be missing: x_H := NaN\n(H = its mean and std; O = all other features)", fc="white", ec=ORANGE)
    box(0.1, 8.3, 9.8, 1.4, "3  Standardize (scaler fitted on TRAIN cycles)", "z_O = (x_O − μ_O) / σ_O,  observed only", fc=LIGHT)
    box(0.1, 4.95, 4.7, 3.0, "4  Stored memory", "A: 9 unit keys, P: 9 patterns\n(k-means of TRAIN cycles,\n3 per pump state)\nλ, τ chosen on VAL cycles\nChapter 2 memory, B = A", fc=LIGHT)
    box(5.2, 4.95, 4.7, 3.0, "8  Gate (observed cue)", "s = RMS distance of z_O\nto nearest pattern in P,\nobserved coordinates only;\npass if s ≤ τ, with τ =\n80% quantile of VAL scores", fc=LIGHT)
    box(0.1, 1.75, 4.7, 2.95, "5–7  Estimate and check", "c = (A_OᵀA_O+λI)⁻¹A_Oᵀz_O\nz_H = A_H c\nx_H = σ_H z_H + μ_H\nobserved readings kept\nfinite, std ≥ 0, ≤ 2 missing", fc=LIGHT)
    box(5.2, 1.75, 4.7, 2.95, "9  ACCEPT or FLAG", "ACCEPT only if all validity\nchecks pass and s ≤ τ;\nelse FLAG, with reasons.\nA proposal, never a repair.", fc=BLUE, ec=BLUE, tcolor="white")
    box(0.1, 0.0, 4.7, 1.35, "Supervisory system", "proposed; NOT built", fc="white", ec=MUTED, ls="--")
    box(5.2, 0.0, 4.7, 1.35, "10  Reveal (evaluation)", "measured x_H, afterwards", fc="white", ec=ORANGE)
    for x0, y0, x1, y1 in ((5, 13.75, 5, 13.45), (5, 12.05, 5, 11.75), (5, 10.0, 5, 9.7)):
        arrow(x0, y0, x1, y1)
    arrow(2.4, 8.3, 2.4, 7.95)
    arrow(7.6, 8.3, 7.6, 7.95)
    arrow(2.4, 4.95, 2.4, 4.7)
    arrow(7.6, 4.95, 7.6, 4.7)
    arrow(4.8, 3.2, 5.2, 3.2)
    arrow(4.8, 6.45, 5.2, 6.45, ls="--", color=MUTED)
    arrow(7.6, 1.75, 7.6, 1.35)
    ax.annotate("", xy=(3.2, 1.35), xytext=(5.9, 1.75), arrowprops=dict(arrowstyle="-|>", lw=0.8, color=MUTED, ls="--", connectionstyle="arc3,rad=-0.25", shrinkA=0, shrinkB=0, mutation_scale=6.5))
    _save(fig, "ieee_fig1_system.png")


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
    """Exploratory: the learned masked error-correction readout for one mask (TS3 hidden, seed 0, ordinary split): validation RMSE and training error against the epoch, with ridge as a reference."""
    c = pd.read_csv(ROOT / "results" / "masked_learning_curve.csv")
    c = c[c.epoch >= 1]
    sel = float(c.selected_epochs.iloc[0])
    fig, ax = plt.subplots(figsize=(W, 2.05))
    ax.semilogx(c.epoch, c.val_rmse, color=BLUE, lw=1.3, label="learned readout, validation RMSE")
    ax.axhline(float(c.val_rmse_ridge_k1.iloc[0]), color=ORANGE, lw=1.0, ls="--", label="mask-aware ridge")
    ax.axhline(float(c.val_rmse_pinv_interpolant.iloc[0]), color=GREY, lw=0.9, ls=":", label=r"interpolant $A_H A_O^{+}$")
    ax.axvline(sel, color=MUTED, lw=0.6)
    ax.set_ylim(1.0, 1.31)
    ax.text(sel * 0.9, 1.012, "epoch %d chosen" % sel, fontsize=5.4, color=MUTED, va="bottom", ha="right", rotation=90)
    ax.set_xlabel("epoch (learning rate %.1f)" % float(c.eta.iloc[0]))
    ax.set_ylabel("validation RMSE, TS3 hidden")
    ax2 = ax.twinx()
    ax2.semilogx(c.epoch, c.train_error, color="#5a8f3d", lw=0.9, label=r"stored-pair error $\|A_H - W A_O\|$ (right)")
    ax2.set_ylabel("stored-pair error", color="#5a8f3d")
    ax2.set_ylim(0, 0.9)
    ax2.tick_params(axis="y", colors="#5a8f3d")
    ax2.spines["right"].set_visible(True)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=5.4, loc="upper right", handlelength=1.4, ncol=1)
    ax.grid(color=GRID, lw=0.4)
    _save(fig, "ieee_fig7_masked_curve.png")

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (system, calibration, main_results, gate, live, sweeps, course, masked_curve):
        f()
    print("wrote", ", ".join(sorted(p.name for p in OUT.glob("ieee_fig*.png"))))


if __name__ == "__main__":
    sys.exit(main())
