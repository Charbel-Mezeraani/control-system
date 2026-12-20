"""All figures, drawn from results/results.json and results/summary.csv (nothing is typed by hand)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

COL = {"zero_fill": "#8c8c8c", "nearest_prototype": "#e69f00", "correlation": "#d55e00", "pseudo_inverse": "#0072b2", "error_correction": "#009e73", "masked_ridge": "#7b3294"}
LAB = {"zero_fill": "Zero fill (training mean)", "nearest_prototype": "Nearest stored signature", "correlation": "Correlation memory  $BA^T$", "pseudo_inverse": "Pseudo-inverse memory  $BA^+$",
       "error_correction": "Error-correction memory", "masked_ridge": "Mask-aware ridge (our extension)"}
ORDER = ["zero_fill", "nearest_prototype", "correlation", "pseudo_inverse", "error_correction", "masked_ridge"]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 100, "savefig.dpi": 200,
                     "savefig.bbox": "tight", "legend.frameon": False})


def _save(fig, out: Path, name: str):
    fig.savefig(out / name)
    plt.close(fig)


def fig_theory(res, out):
    h = res["verification"]["hand_example"]
    A, Mc, Mp = np.array(h["A"]), np.array(h["corr_recall_a1"]), np.array(h["pinv_recall_a1"])
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    t = np.linspace(0, np.pi, 100)
    ax[0].plot(np.cos(t), np.sin(t), color="#cccccc", lw=1)
    for j, (c, n) in enumerate([("#0072b2", "$a_1=(1,0)$"), ("#d55e00", "$a_2=(0.6,0.8)$")]):
        ax[0].annotate("", xy=(A[0, j], A[1, j]), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=c, lw=2))
        ax[0].text(A[0, j] + 0.03, A[1, j] + 0.03, n, color=c)
    ax[0].set_xlim(-0.1, 1.35); ax[0].set_ylim(-0.1, 1.1); ax[0].set_aspect("equal"); ax[0].set_title("Two unit keys, not orthogonal ($a_1^T a_2 = 0.6$)")
    x = np.arange(2)
    ax[1].bar(x - 0.27, [1, 0], 0.27, color="#8c8c8c", label="stored response $b_1=(1,0)$")
    ax[1].bar(x, Mc, 0.27, color=COL["correlation"], label="correlation memory $BA^T a_1$")
    ax[1].bar(x + 0.27, Mp, 0.27, color=COL["pseudo_inverse"], label="pseudo-inverse memory $BA^+ a_1$")
    for xi, v in zip(x, Mc):
        ax[1].text(xi, v + 0.02, f"{v:.1f}", ha="center", color=COL["correlation"])
    ax[1].set_xticks(x); ax[1].set_xticklabels(["output 1", "output 2"]); ax[1].set_ylim(0, 1.3); ax[1].legend(loc="upper right", fontsize=8)
    ax[1].set_title("Recall of $a_1$: cross-talk adds 0.6 to output 2")
    fig.tight_layout(); _save(fig, out, "fig1_theory_example.png")


def fig_exam(res, out):
    e = res["verification"]["exam_2021_exercise_4"]
    M1, M2 = np.array(e["M1_correlation"]), np.array(e["M2_pseudo_inverse"])
    B = np.array(e["B"], float)
    R1, R2 = np.array(e["M1_recall"]), np.array(e["M2_recall"])
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
    for a, m, t in zip(ax[:2], (M1, M2), ("$M_1$ correlation memory", "$M_2$ pseudo-inverse memory")):
        im = a.imshow(m, cmap="RdBu_r", vmin=-1.2, vmax=1.2)
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                a.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=9)
        a.set_title(t); a.set_xticks(range(4)); a.set_yticks(range(3)); a.grid(False)
    ax[2].bar(np.arange(3) - 0.2, np.linalg.norm(R1 - B, axis=0), 0.4, color=COL["correlation"], label="correlation $M_1$")
    ax[2].bar(np.arange(3) + 0.2, np.linalg.norm(R2 - B, axis=0), 0.4, color=COL["pseudo_inverse"], label="pseudo-inverse $M_2$")
    ax[2].set_xticks(range(3)); ax[2].set_xticklabels(["$a_1$", "$a_2$", "$a_3$"]); ax[2].set_ylabel("recall error $\\|M a_j - b_j\\|$"); ax[2].legend(); ax[2].set_title("Exam exercise: recall of the stored keys")
    fig.tight_layout(); _save(fig, out, "fig2_exam_exercise.png")


def fig_data(res, feats, out):
    X, names, prof = feats["X"], feats["names"], feats["profile"]
    Z = (X - X.mean(0)) / X.std(0)
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    im = ax[0].imshow(np.corrcoef(Z.T), cmap="RdBu_r", vmin=-1, vmax=1)
    ax[0].set_title("Correlation between the 28 features\n(descriptive: all 2,205 cycles)", fontsize=9); ax[0].set_xticks(range(0, 28, 4)); ax[0].set_yticks(range(0, 28, 4)); ax[0].grid(False)
    ax[0].set_xticklabels([names[i] for i in range(0, 28, 4)], rotation=90, fontsize=7); ax[0].set_yticklabels([names[i] for i in range(0, 28, 4)], fontsize=7)
    fig.colorbar(im, ax=ax[0], fraction=0.046)
    i1, i2 = names.index("PS1_mean"), names.index("EPS1_mean")
    for s, c in zip((0, 1, 2), ("#0072b2", "#e69f00", "#d55e00")):
        m = prof[:, 2] == s
        ax[1].scatter(X[m, i1], X[m, i2], s=7, color=c, alpha=0.6, label=["no leakage", "weak leakage", "severe leakage"][s])
    ax[1].set_xlabel("PS1 mean pressure (bar)"); ax[1].set_ylabel("EPS1 mean motor power (W)"); ax[1].legend(markerscale=2); ax[1].set_title("Pump state shapes the signatures\n(descriptive: all cycles)", fontsize=9)
    s = np.linalg.svd(Z - Z.mean(0), compute_uv=False) ** 2
    ax[2].plot(np.arange(1, 29), np.cumsum(s) / s.sum(), marker="o", ms=3, color="#0072b2")
    ax[2].axvline(9, color="#d55e00", ls="--", lw=1); ax[2].text(9.4, 0.5, "q = 9 stored\nsignatures", color="#d55e00")
    ax[2].set_xlabel("number of principal directions"); ax[2].set_ylabel("share of variance"); ax[2].set_title("The features are highly redundant\n(descriptive: all cycles; no setting was chosen from it)", fontsize=9)
    fig.tight_layout(); _save(fig, out, "fig3_data_overview.png")


def fig_gram(res, out):
    G = np.array(res["gram"])
    f = res["facts"][0]
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    im = ax.imshow(G, cmap="RdBu_r", vmin=-1, vmax=1)                                   # signed scale: a negative cosine is not the same as a positive one
    for i in range(G.shape[0]):
        for j in range(G.shape[1]):
            ax.text(j, i, f"{G[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if abs(G[i, j]) > 0.65 else "black")
    ax.set_title(f"$A^T A$ (signed cosines) of the 9 stored keys, seed 0\nmean |off-diagonal| {f['mean_abs_similarity']:.2f}, mean signed {f['mean_signed_similarity']:.2f}, range {f['min_signed_similarity']:.2f} to {f['max_abs_similarity']:.2f}", fontsize=8)
    ax.set_xticks(range(9)); ax.set_yticks(range(9)); ax.set_xticklabels([f"{k // 3}.{k % 3 + 1}" for k in range(9)], fontsize=7); ax.set_yticklabels([f"{k // 3}.{k % 3 + 1}" for k in range(9)], fontsize=7)
    ax.set_xlabel("stored key (pump state . centroid)"); ax.grid(False); fig.colorbar(im, fraction=0.046)
    fig.tight_layout(); _save(fig, out, "fig4_gram_matrix.png")


def _bars(ax, df, key, vals, metric, methods=ORDER, width=0.13):
    x = np.arange(len(vals))
    for i, m in enumerate(methods):
        d = df[df.method == m].set_index(key).reindex(vals)
        ax.bar(x + (i - (len(methods) - 1) / 2) * width, d[f"{metric}_mean"], width, yerr=d[f"{metric}_std"], color=COL[m], label=LAB[m], capsize=2, error_kw={"lw": 0.8})
    ax.set_xticks(x)


def fig_main(s, out):
    m = s[s.experiment == "main"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    _bars(ax[0], m[m.k_hidden >= 1], "k_hidden", [1, 2], "masked_rmse"); ax[0].set_xticklabels(["1 sensor hidden", "2 sensors hidden"])
    ax[0].set_ylabel("RMSE on the hidden features (standardized)"); ax[0].set_title("Recovering the hidden sensors"); ax[0].axhline(1.0, color="k", lw=0.6, ls=":"); ax[0].text(0.98, 0.98, "dotted line = 1.0, an approximate scale reference", transform=ax[0].transAxes, fontsize=7, ha="right", va="top")
    _bars(ax[1], m, "k_hidden", [0, 1, 2], "full_rmse"); ax[1].set_xticklabels(["nothing hidden", "1 hidden", "2 hidden"]); ax[1].set_ylabel("RMSE on the whole 28-feature vector"); ax[1].set_title("Reconstructing the whole signature")
    h, lab = ax[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=8)
    fig.suptitle("Test cycles, 5 seeds (bars: mean, whiskers: standard deviation across seeds)", fontsize=9)
    fig.tight_layout(rect=(0, 0.1, 1, 1)); _save(fig, out, "fig5_main_results.png")


def _lines(ax, df, xcol, metric, methods=ORDER):
    for m in methods:
        d = df[df.method == m].sort_values(xcol)
        ax.errorbar(d[xcol], d[f"{metric}_mean"], yerr=d[f"{metric}_std"], marker="o", ms=4, lw=1.6, capsize=2, color=COL[m], label=LAB[m])


def fig_noise(s, out):
    n1, n0 = s[(s.experiment == "noise") & (s.k_hidden == 1)], s[(s.experiment == "noise") & (s.k_hidden == 0)]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    _lines(ax[0], n1, "sigma", "masked_rmse"); ax[0].set_xlabel("noise on the observed features (standardized units)"); ax[0].set_ylabel("RMSE on the hidden sensor"); ax[0].set_title("One sensor hidden, noisy observed cue")
    ax[0].set_ylim(bottom=0); ax[0].legend(fontsize=7)
    _lines(ax[1], n0, "sigma", "full_rmse"); ax[1].set_xlabel("noise on the observed features (standardized units)"); ax[1].set_ylabel("RMSE on the whole vector"); ax[1].set_title("Nothing hidden: how much noise does recall remove?")
    ax[1].set_ylim(bottom=0)
    fig.tight_layout(); _save(fig, out, "fig6_noise.png")


def fig_capacity(s, out):
    q = s[s.experiment == "q_sweep"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    _lines(ax[0], q[q.method != "correlation"], "q", "masked_rmse", [m for m in ORDER if m != "correlation"])
    c = q[q.method == "correlation"].sort_values("q")
    ax[0].plot(c.q, c.masked_rmse_mean, color=COL["correlation"], ls="--", marker="o", ms=4, label=LAB["correlation"])
    ax[0].set_ylim(bottom=0); ax[0].set_xlabel("number of stored signatures q  (p = 28 features)"); ax[0].set_ylabel("RMSE on the hidden sensor"); ax[0].set_title("More stored patterns is not better"); ax[0].legend(fontsize=7)
    d = q[q.method == "pseudo_inverse"].sort_values("q")
    ax[1].plot(d.q, d.mean_similarity, marker="o", color="#333333"); ax[1].set_xlabel("number of stored signatures q"); ax[1].set_ylabel("mean |cosine| between stored keys")
    ax[1].set_title("Key similarity (the condition number is not shown: for dependent keys it is set by rounding)", fontsize=8)
    fig.tight_layout(); _save(fig, out, "fig7_capacity.png")


def fig_similarity(s, out):
    b = s[s.experiment == "similarity"]
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for m in ORDER[1:]:
        d = b[b.method == m].sort_values("mean_similarity")
        ax.errorbar(d.mean_similarity, d.masked_rmse_mean, yerr=d.masked_rmse_std, marker="o", ms=4, capsize=2, color=COL[m], label=LAB[m], lw=1.6)
    ax.set_ylim(0, 2.8); ax.set_xlabel("mean |cosine| between the stored keys (raised on purpose)"); ax.set_ylabel("RMSE on the hidden sensor"); ax.set_title("Controlled key similarity: the ideal $BA^+$ depends on the span only;\nthe computed values stay close but are not identical", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout(); _save(fig, out, "fig8_similarity.png")


def fig_learning(res, out):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
    for i, (eta, h) in enumerate(res["curves"].items()):
        h = np.array(h)
        c = f"C{i}"
        ax[0].semilogy(h[:, 0], np.maximum(h[:, 1], 1e-12), color=c, label=f"$\\eta$ = {eta}")
        ax[1].semilogy(h[:, 0], np.maximum(h[:, 3], 1e-12), color=c, label=f"$\\eta$ = {eta}: to the rank-8 projector")
        ax[1].semilogy(h[:, 0], np.maximum(h[:, 2], 1e-12), color=c, ls=":", label=f"$\\eta$ = {eta}: to the computed $BA^+$")
    ax[0].axvline(res["config"]["max_epochs"], color="k", lw=0.6, ls="--"); ax[0].text(res["config"]["max_epochs"] * 0.97, 1e-6, "2000-epoch limit", ha="right", fontsize=7)
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("training error  $\\|B - MA\\|_F$"); ax[0].set_title("Error correction: training error per epoch (stops at $10^{-10}$ or 2000 epochs)", fontsize=9); ax[0].legend()
    ax[1].set_xlabel("epoch"); ax[1].set_ylabel("Frobenius distance"); ax[1].set_title("Distance to the pseudo-inverse memory (seed 0)", fontsize=9); ax[1].legend(fontsize=6.5)
    fig.tight_layout(); _save(fig, out, "fig9_learning_curve.png")


def fig_sensors(s, out):
    p = s[s.experiment == "per_sensor"]
    order = p[p.method == "pseudo_inverse"].sort_values("masked_rmse_mean").sensor.tolist()
    fig, ax = plt.subplots(figsize=(11, 3.8))
    _bars(ax, p[p.method.isin(["zero_fill", "nearest_prototype", "pseudo_inverse", "masked_ridge"])], "sensor", order, "masked_rmse", ["zero_fill", "nearest_prototype", "pseudo_inverse", "masked_ridge"], 0.2)
    ax.set_xticklabels(order); ax.set_ylabel("RMSE on the hidden sensor"); ax.set_title("Which sensors can be recovered? (one sensor hidden)"); ax.legend(fontsize=7, ncol=4)
    fig.tight_layout(); _save(fig, out, "fig10_per_sensor.png")


def fig_grouped(s, out):
    a, b = s[(s.experiment == "main")], s[s.experiment == "grouped"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for k, axx in zip((1, 2), ax):
        for i, m in enumerate(["zero_fill", "nearest_prototype", "pseudo_inverse", "masked_ridge"]):
            va = a[(a.method == m) & (a.k_hidden == k)].masked_rmse_mean.iloc[0]
            vb = b[(b.method == m) & (b.k_hidden == k)].masked_rmse_mean.iloc[0]
            axx.bar(i - 0.2, va, 0.4, color=COL[m], label="ordinary split" if i == 0 else None, alpha=0.55)
            axx.bar(i + 0.2, vb, 0.4, color=COL[m], label="grouped by operating condition" if i == 0 else None)
        axx.set_xticks(range(4)); axx.set_xticklabels(["zero fill", "nearest", "pseudo-inverse", "mask-aware"], fontsize=8); axx.set_title(f"{k} sensor{'s' if k > 1 else ''} hidden")
    ax[0].set_ylabel("RMSE on the hidden features"); ax[0].legend(fontsize=7)
    fig.suptitle("Light bars: ordinary cycle split. Dark bars: whole operating conditions held out", fontsize=9)
    fig.tight_layout(); _save(fig, out, "fig11_grouped_split.png")


def fig_failure(res, out):
    f = res["failure"]
    names = f["hidden_features"]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    for i, (k, c, lab) in enumerate([("clean", "#333333", "true (hidden) value"), ("zero_fill", COL["zero_fill"], "zero fill"), ("nearest_prototype", COL["nearest_prototype"], "nearest stored signature"),
                                      ("pseudo_inverse", COL["pseudo_inverse"], "pseudo-inverse memory"), ("pseudo_inverse_numerical_rank", "#56b4e9", "same, rounding-noise direction removed (rank 8)")]):
        ax.bar(x + (i - 2) * 0.16, f[k], 0.16, color=c, label=lab)
    ax.set_xticks(x); ax.set_xticklabels(names); ax.set_ylabel("standardized value")
    ax.set_title(f"A failure: sensor {f['sensor']}, one test cycle\nnearest signature RMSE {f['rmse_nearest']:.2f}, pseudo-inverse RMSE {f['rmse_pinv']:.2f} (rank 8: {f['rmse_pinv_numerical_rank']:.2f})", fontsize=9); ax.legend(fontsize=6.5)
    fig.tight_layout(); _save(fig, out, "fig12_failure_case.png")


def fig_exercise3(res, out):
    e = res["verification"]["chapter2_exercise_3"]
    M, G = np.array(e["M_corr"]), np.array(e["gram"])
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
    im = ax[0].imshow(M, cmap="RdBu_r", vmin=-1.2, vmax=1.2)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax[0].text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=9)
    ax[0].set_title("$\\hat M = BA^T$ (as printed on slide 18)", fontsize=9); ax[0].set_xticks(range(4)); ax[0].set_yticks(range(3)); ax[0].grid(False)
    ax[1].imshow(G, cmap="viridis", vmin=-0.2, vmax=1)
    for i in range(3):
        for j in range(3):
            ax[1].text(j, i, f"{G[i, j]:.2f}", ha="center", va="center", fontsize=9, color="white" if G[i, j] < 0.5 else "black")
    ax[1].set_title("$A^TA$: the keys are not orthogonal", fontsize=9); ax[1].set_xticks(range(3)); ax[1].set_yticks(range(3)); ax[1].set_xticklabels(["$a_1$", "$a_2$", "$a_3$"]); ax[1].set_yticklabels(["$a_1$", "$a_2$", "$a_3$"]); ax[1].grid(False)
    vals = [e["input_error"], e["perturbation_only_output"], e["clean_recall_error"], e["output_error"]]
    ax[2].bar(range(4), vals, color=["#8c8c8c", "#56b4e9", COL["correlation"], "#333333"])
    for xi, v in enumerate(vals):
        ax[2].text(xi, v + 0.008, f"{v:.3f}", ha="center", fontsize=8)
    ax[2].set_xticks(range(4)); ax[2].set_xticklabels(["input\n$\\|a_3'-a_3\\|$", "noise via $M$\n$\\|M(a_3'-a_3)\\|$", "clean recall\n$\\|Ma_3-b_3\\|$", "total recall\n$\\|Ma_3'-b_3\\|$"], fontsize=7)
    ax[2].set_title(f"Error vector = cross-talk vector ({e['clean_recall_error']:.4f}) + noise vector ({e['perturbation_only_output']:.4f});\nnorms do not add: total {e['output_error']:.4f} < {e['clean_recall_error'] + e['perturbation_only_output']:.4f}. The noise itself grows {e['perturbation_gain']:.2f}x", fontsize=8)
    fig.tight_layout(); _save(fig, out, "fig2_chapter2_exercise3.png")


def fig_cutoff(res, cut, s, out):
    """Left: spectrum of the stored keys (seed 0). Right: test error of the truncated pseudo-inverse against the number of kept singular values."""
    f = res["facts"][0]
    rel = np.array(f["sigma_rel"])
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
    ax[0].semilogy(np.arange(1, len(rel) + 1), rel, marker="o", color="#0072b2")
    for y, col, lab in [(f["pinv_rcond"], "#d55e00", "plain numpy pinv default rcond $=10^{-15}$"), (f["matrix_rank_rtol"], "#cc79a7", "numpy matrix_rank default $\\max(p,q)\\,\\epsilon \\approx 6.2\\times10^{-15}$"),
                        (f["diagnostic_rtol"], "#009e73", "our diagnostic tolerance $10^{-10}$ (defines the rank-8 memory)")]:
        ax[0].axhline(y, color=col, ls="--", lw=1)
        ax[0].text(len(rel) + 0.3, y * 1.6, lab, color=col, fontsize=6.5, ha="right")
    ax[0].annotate(f"{rel[-1]:.1e}: above both numpy cutoffs ({f['sigma_min_over_pinv_rcond']:.0f}x pinv, {f['sigma_min_over_matrix_rank_rtol']:.1f}x matrix_rank),\nso both keep it; below our $10^{{-10}}$ tolerance, so rank 8", xy=(len(rel), rel[-1]), xytext=(1.2, 1e-8), fontsize=6.5, arrowprops=dict(arrowstyle="->", lw=0.7))
    ax[0].set_ylim(1e-17, 3)
    ax[0].set_xlabel("index of the singular value of $A$"); ax[0].set_ylabel("$\\sigma_i / \\sigma_1$"); ax[0].set_title("The 9 stored keys are dependent: rank 8 plus a rounding-level value (seed 0)", fontsize=9)
    c = cut.groupby("variant").agg(rank=("rank_kept", "first"), m=("test_k1", "mean"), sd=("test_k1", "std")).sort_values("rank")
    tr = c[c.index != "chapter_pinv"]
    ax[1].errorbar(tr["rank"], tr["m"], yerr=tr["sd"], marker="o", color=COL["pseudo_inverse"], capsize=2, label="truncated $BA^+$: keep the $r$ largest (mean, std over 5 seeds)")
    base = lambda m: s[(s.experiment == "main") & (s.k_hidden == 1) & (s.method == m)].masked_rmse_mean.iloc[0]
    ax[1].axhline(c.loc["chapter_pinv", "m"], color=COL["pseudo_inverse"], ls=":", label="plain numpy $BA^+$ (keeps 9: the chapter baseline)")
    ax[1].axhline(base("nearest_prototype"), color=COL["nearest_prototype"], ls="--", label="nearest stored signature")
    ax[1].axhline(base("masked_ridge"), color=COL["masked_ridge"], ls="--", label="mask-aware ridge (our extension)")
    sel = cut[cut.selected]
    ax[1].scatter(sel.rank_kept, sel.test_k1, marker="x", color="k", zorder=5, label="rank chosen on validation (one cross per seed)")
    ax[1].set_ylim(0.36, 0.86)
    ax[1].set_xlabel("number of singular values kept"); ax[1].set_ylabel("RMSE on the hidden sensor (test, one hidden)"); ax[1].set_title("Truncating the pseudo-inverse (our numerical variation)", fontsize=9); ax[1].legend(fontsize=6.5)
    fig.tight_layout(); _save(fig, out, "fig13_svd_cutoff.png")


GATE_METHODS = ["pseudo_inverse", "masked_ridge", "nearest_prototype"]
SPLIT_LAB = {"random": "ordinary split", "grouped": "grouped by operating condition"}
KEY_LAB = {"centroid": "9 k-means centroids (main experiments)", "real_cycle": "9 real training cycles"}


def fig_architecture(out):
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    fig, ax = plt.subplots(figsize=(13, 4.0))
    ax.set_xlim(0, 13.6); ax.set_ylim(0, 4.0); ax.axis("off")

    def box(x, y, w, h, t, fc, ec, ls="-", fs=8.5, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12", fc=fc, ec=ec, lw=1.4, ls=ls))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal")

    def arrow(x0, y0, x1, y1, ls="-"):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=13, lw=1.3, color="#333333", ls=ls))
    ev_fc, ev_ec = "#e8f1fa", "#0072b2"
    box(0.15, 1.6, 1.9, 1.3, "14 physical sensors\n60 s cycle -> 28 features\n(measured, UCI rig)", ev_fc, ev_ec)
    box(2.5, 1.6, 1.9, 1.3, "known mask:\nwhich sensor is missing\n(SIMULATED outage)", "#fdf1e6", "#d55e00")
    box(4.85, 1.6, 2.2, 1.3, "associative memory\n9 stored patterns\nestimates the hidden\nfeatures", ev_fc, ev_ec, bold=True)
    box(7.5, 1.6, 2.2, 1.3, "gate: how far is the\nobserved cue from its\nnearest stored pattern?\nbelow threshold?", ev_fc, ev_ec, bold=True)
    box(10.15, 2.55, 2.2, 0.9, "ACCEPT: estimate offered\nwith an 'accepted' label", ev_fc, ev_ec)
    box(10.15, 0.95, 2.2, 0.9, "FLAG: ask another\nsource or an operator", ev_fc, ev_ec)
    for x0, x1 in [(2.05, 2.5), (4.4, 4.85), (7.05, 7.5)]:
        arrow(x0, 2.25, x1, 2.25)
    arrow(9.7, 2.5, 10.15, 3.0); arrow(9.7, 2.0, 10.15, 1.4)
    box(12.8, 1.6, 0.7, 1.3, "", "#f2f2f2", "#777777", ls="--")
    ax.text(13.15, 2.25, "proposed\nsupervisory\nsystem", ha="center", va="center", fontsize=6.5, rotation=90, color="#555555")
    arrow(12.35, 3.0, 12.8, 2.5, ls="--"); arrow(12.35, 1.4, 12.8, 2.0, ls="--")
    ax.plot([0.1, 9.75], [0.55, 0.55], color="#0072b2", lw=3, solid_capstyle="butt")
    ax.text(4.9, 0.25, "evaluated in this project: offline, on measured cycles, with simulated outages", ha="center", fontsize=8.5, color="#0072b2")
    ax.plot([12.4, 13.55], [0.55, 0.55], color="#777777", lw=3, ls="--")
    ax.text(12.95, 0.25, "an interface only:\nnot built, not tested", ha="center", fontsize=7, color="#555555")
    ax.set_title("System boundary: a memory-based estimator and an accept/flag gate; the supervisory system is a proposal", fontsize=10)
    _save(fig, out, "fig14_architecture.png")


def _rc(rc, split, keys, k, sigma):
    return rc[(rc.split == split) & (rc["keys"] == keys) & (rc.k_hidden == k) & (rc.sigma == sigma)]


def fig_gate(gs, rc, out):
    """Risk-coverage curves (ordinary and grouped) and accepted against flagged error at the validation-chosen threshold."""
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.1), gridspec_kw={"width_ratios": [1, 1, 1.25]})
    for a, split in zip(ax[:2], ("random", "grouped")):
        d = _rc(rc, split, "centroid", 1, 0.0)
        for m in GATE_METHODS:
            c = d[d.method == m].groupby("coverage").rmse_score_order.mean()
            a.plot(c.index, c.values, color=COL[m], marker="o", ms=3, lw=1.5, label=LAB[m] + ": accepted first by gate score")
        base = d[(d.method == "pseudo_inverse") & (d.coverage == 1.0)].rmse_score_order.mean()
        a.axhline(base, color=COL["pseudo_inverse"], ls=":", lw=1.2, label="pseudo-inverse, accepted at random (= accept all)")
        o = d[d.method == "pseudo_inverse"].groupby("coverage").rmse_oracle_order.mean()
        a.plot(o.index, o.values, color="#555555", ls="--", lw=1, label="pseudo-inverse, oracle: smallest true error first (unreachable)")
        a.axvline(0.8, color="k", lw=0.6, ls=":")
        a.set_xlabel("fraction of cases accepted (the 80% target is marked)"); a.set_ylabel("hidden-feature RMSE of the accepted cases"); a.set_ylim(bottom=0)
        a.set_title(f"{SPLIT_LAB[split]}, one hidden sensor", fontsize=9)
    a = ax[2]
    d = gs[(gs["keys"] == "centroid") & (gs.k_hidden == 1) & (gs.sigma == 0.0) & gs.method.isin(GATE_METHODS)]
    x, w, ticks, labs = 0, 0.27, [], []
    for split in ("random", "grouped"):
        for m in GATE_METHODS:
            r = d[(d.split == split) & (d.method == m)].iloc[0]
            a.bar(x - w / 2, r.rmse_acc_mean, w, yerr=r.rmse_acc_std, color=COL[m], capsize=2, error_kw={"lw": 0.8})
            a.bar(x + w / 2, r.rmse_flag_mean, w, yerr=r.rmse_flag_std, color=COL[m], alpha=0.4, hatch="//", capsize=2, error_kw={"lw": 0.8})
            ticks.append(x); labs.append({"pseudo_inverse": "pseudo-\ninverse", "masked_ridge": "mask-aware\nridge", "nearest_prototype": "nearest\nsignature"}[m])
            x += 0.9
        a.text(x - 1.35, 2.05, f"{SPLIT_LAB[split]}\naccepted {r.accepted_frac_mean:.0%}", ha="center", va="top", fontsize=7.5)
        x += 0.5
    a.set_xticks(ticks); a.set_xticklabels(labs, fontsize=7); a.set_ylabel("hidden-feature RMSE"); a.set_ylim(0, 2.1)
    a.set_title("Accepted (solid) against flagged (hatched), mean and std over 5 seeds", fontsize=9)
    h_, l_ = ax[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=3, fontsize=7.5, frameon=False)
    fig.tight_layout(rect=(0, 0.11, 1, 1)); _save(fig, out, "fig15_gate.png")


def fig_gate_sensors(ps, out):
    d = ps[(ps["keys"] == "centroid") & (ps.method == "pseudo_inverse")]
    a = d[d.split == "random"].groupby("sensor")[["accepted_frac", "rmse_acc", "rmse_flag", "rmse_all"]].mean()
    g = d[d.split == "grouped"].groupby("sensor")[["accepted_frac"]].mean()
    order = a.sort_values("rmse_all").index.tolist()
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.9), gridspec_kw={"width_ratios": [1, 1.5]})
    x = np.arange(len(order))
    ax[0].bar(x - 0.2, a.loc[order, "accepted_frac"], 0.4, color="#0072b2", label="ordinary split")
    ax[0].bar(x + 0.2, g.loc[order, "accepted_frac"], 0.4, color="#0072b2", alpha=0.4, hatch="//", label="grouped split")
    ax[0].axhline(0.8, color="k", lw=0.6, ls=":"); ax[0].set_xticks(x); ax[0].set_xticklabels(order, rotation=90, fontsize=8)
    ax[0].set_ylabel("fraction of cases accepted"); ax[0].set_title("How often the gate accepts, sensor by sensor\n(sorted by pseudo-inverse error; dotted: 80% validation target)", fontsize=8.5); ax[0].set_ylim(0, 1.15); ax[0].legend(fontsize=7, ncol=2, loc="upper center")
    ax[1].bar(x - 0.2, a.loc[order, "rmse_acc"], 0.4, color=COL["pseudo_inverse"], label="accepted cases")
    ax[1].bar(x + 0.2, a.loc[order, "rmse_flag"], 0.4, color=COL["pseudo_inverse"], alpha=0.4, hatch="//", label="flagged cases")
    ax[1].set_xticks(x); ax[1].set_xticklabels(order, rotation=90, fontsize=8); ax[1].set_ylabel("pseudo-inverse hidden-feature RMSE (ordinary split)")
    ax[1].set_title("Error of accepted and flagged cases by hidden sensor (mean over 5 seeds)", fontsize=8.5); ax[1].legend(fontsize=7)
    for aa in ax:
        if "PS4" in order:
            aa.get_xticklabels()[order.index("PS4")].set_color("#d55e00")
    fig.tight_layout(); _save(fig, out, "fig16_gate_sensors.png")


def fig_keys(res, gs, km, out):
    """Real training cycles against centroids as stored keys: spectrum, hidden-feature error, and the gate."""
    fa = {f["keys"]: f for f in res["selective_facts"] if f["seed"] == 0 and f["split"] == "random"}
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.0), gridspec_kw={"width_ratios": [1, 1.25, 1.25]})
    for keys, c in (("centroid", "#0072b2"), ("real_cycle", "#d55e00")):
        rel = np.array(fa[keys]["sigma_rel"])
        ax[0].semilogy(np.arange(1, len(rel) + 1), rel, marker="o", color=c, label=f"{KEY_LAB[keys]}\nnumerical rank {fa[keys]['numerical_rank']}, sigma_9/sigma_1 = {rel[-1]:.1e}")
    ax[0].axhline(1e-15, color="#777777", ls=":", lw=1); ax[0].text(1.1, 1.6e-15, "numpy pinv default 1e-15", fontsize=6.5, color="#555555")
    ax[0].axhline(1e-10, color="#777777", ls="--", lw=1); ax[0].text(1.1, 1.6e-10, "our diagnostic tolerance 1e-10", fontsize=6.5, color="#555555")
    ax[0].set_ylim(1e-17, 3); ax[0].set_xlabel("index of the singular value of $A$"); ax[0].set_ylabel("$\\sigma_i/\\sigma_1$"); ax[0].set_title("Stored keys, seed 0", fontsize=9); ax[0].legend(fontsize=6.3, loc="center left")
    methods = ["zero_fill", "nearest_prototype", "correlation", "pseudo_inverse", "error_correction", "masked_ridge"]
    for a, split in ((ax[1], "random"),):
        d = km[(km.k_hidden == 1) & (km.split == split)].groupby(["keys", "method"]).masked_rmse.agg(["mean", "std"])
        x = np.arange(len(methods))
        for j, (keys, al) in enumerate((("centroid", 1.0), ("real_cycle", 0.55))):
            a.bar(x + (j - 0.5) * 0.38, [d.loc[(keys, m), "mean"] for m in methods], 0.38, yerr=[d.loc[(keys, m), "std"] for m in methods], color=[COL[m] for m in methods], alpha=al,
                  hatch="" if keys == "centroid" else "//", capsize=2, error_kw={"lw": 0.8})
        a.set_xticks(x); a.set_xticklabels(["zero\nfill", "nearest", "correl.", "pseudo-\ninverse", "error\ncorr.", "mask-\naware"], fontsize=7)
        a.set_ylabel("hidden-feature RMSE, one hidden"); a.set_title("Ordinary split: centroids (solid) against real cycles (hatched)", fontsize=8.5)
    a = ax[2]
    d = gs[(gs.k_hidden == 1) & (gs.sigma == 0.0) & (gs.method == "pseudo_inverse")]
    x, w, ticks, labs = 0, 0.2, [], []
    for split in ("random", "grouped"):
        for keys in ("centroid", "real_cycle"):
            r = d[(d.split == split) & (d["keys"] == keys)].iloc[0]
            a.bar(x - w / 2, r.rmse_acc_mean, w, yerr=r.rmse_acc_std, color=COL["pseudo_inverse"], alpha=1.0 if keys == "centroid" else 0.6, capsize=2, error_kw={"lw": 0.8})
            a.bar(x + w / 2, r.rmse_flag_mean, w, yerr=r.rmse_flag_std, color="#999999", alpha=1.0 if keys == "centroid" else 0.6, capsize=2, error_kw={"lw": 0.8})
            ticks.append(x); labs.append(f"{'centroids' if keys == 'centroid' else 'real cycles'}\naccepted {r.accepted_frac_mean:.0%}"); x += 0.7
        a.text(x - 0.95, 2.0, SPLIT_LAB[split], ha="center", va="top", fontsize=7.5); x += 0.35
    a.set_xticks(ticks); a.set_xticklabels(labs, fontsize=6.8); a.set_ylabel("pseudo-inverse hidden-feature RMSE"); a.set_ylim(0, 2.05)
    a.set_title("Gate: accepted (blue) against flagged (grey) cases", fontsize=8.5)
    fig.tight_layout(); _save(fig, out, "fig17_key_choice.png")


def fig_demo(demo, label, out, name):
    c = demo["cases"][label]
    fig, ax = plt.subplots(2, 2, figsize=(11.5, 6.4))
    meths = ["zero_fill", "nearest_prototype", "correlation", "pseudo_inverse", "error_correction", "masked_ridge"]
    short = {"zero_fill": "zero\nfill", "nearest_prototype": "nearest", "correlation": "correl.", "pseudo_inverse": "pseudo-\ninverse", "error_correction": "error\ncorr.", "masked_ridge": "mask-\naware"}
    names = demo["names"]
    h = [names.index(n) for n in c["hidden_features"]]
    for col, keys in enumerate(("centroid", "real_cycle")):
        k = c["keys"][keys]
        a = ax[0, col]
        a.bar(np.arange(2) - 0.35, k["truth_hidden"], 0.1, color="#333333", label="true (hidden) value")
        for j, m in enumerate(meths):
            pred = k["cue"] if m == "zero_fill" else k["prediction"][m]
            a.bar(np.arange(2) - 0.25 + 0.1 * j, [pred[i] for i in h], 0.1, color=COL[m], label=f"{short[m].replace(chr(10), ' ')}: RMSE {k['rmse_hidden'][m]:.2f}")
        a.set_xticks(range(2)); a.set_xticklabels(c["hidden_features"]); a.set_ylabel("standardized value"); a.axhline(0, color="k", lw=0.5)
        a.set_title(f"Sensor {c['sensor']} hidden, {KEY_LAB[keys]}", fontsize=8.5); a.legend(fontsize=6, ncol=2)
        b = ax[1, col]
        e, n = np.array(k["score_hist"]["edges"]), np.array(k["score_hist"]["counts"])
        b.bar(e[:-1], n, width=np.diff(e), align="edge", color="#c9d6e3", edgecolor="white")
        b.axvline(k["threshold"], color="k", ls="--", lw=1); b.text(k["threshold"], n.max() * 0.95, " threshold (validation)", fontsize=7, va="top")
        b.axvline(k["score"], color="#d55e00", lw=2)
        b.text(k["score"], n.max() * 0.7, f" this case: {k['score']:.2f}\n {'ACCEPTED' if k['accepted'] else 'FLAGGED'}", color="#d55e00", fontsize=8, fontweight="bold", va="top",
               ha="right" if k["score"] > e[-1] * 0.6 else "left")
        b.set_xlabel("gate score: distance of the observed cue to its nearest stored pattern"); b.set_ylabel("test cases (one hidden sensor)")
        b.set_title("Where this case falls among all test cases", fontsize=8.5)
    fig.suptitle(f"Offline case: seed {demo['seed']}, test cycle {c['cycle_in_test']}, sensor {c['sensor']} ({label.replace('_', ' ')})", fontsize=10)
    fig.tight_layout(); _save(fig, out, name)


def draw_all(root: Path):
    res = json.loads((root / "results" / "results.json").read_text(encoding="utf-8"))
    s = pd.read_csv(root / "results" / "summary.csv")
    out = root / "results" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    import data
    feats = data.load_features(root / "data" / "processed" / "features.npz")
    fig_theory(res, out); fig_exam(res, out); fig_data(res, feats, out); fig_gram(res, out); fig_main(s, out); fig_noise(s, out); fig_capacity(s, out)
    fig_similarity(s, out); fig_learning(res, out); fig_sensors(s, out); fig_grouped(s, out); fig_failure(res, out); fig_exercise3(res, out)
    fig_cutoff(res, pd.read_csv(root / "results" / "svd_cutoff.csv"), s, out)
    fig_architecture(out)
    gs, rc = pd.read_csv(root / "results" / "gate_summary.csv"), pd.read_csv(root / "results" / "gate_risk_coverage.csv")
    fig_gate(gs, rc, out); fig_gate_sensors(pd.read_csv(root / "results" / "gate_per_sensor.csv"), out)
    fig_keys(res, gs, pd.read_csv(root / "results" / "key_choice_main.csv"), out)
    demo = json.loads((root / "results" / "demo_case.json").read_text(encoding="utf-8"))
    fig_demo(demo, "ps4_failure", out, "fig18_demo_ps4.png"); fig_demo(demo, "typical_accepted", out, "fig19_demo_typical.png")
    print("   wrote", len(list(out.glob("*.png"))), "figures to", out)
