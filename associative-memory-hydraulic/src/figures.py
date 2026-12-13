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
    ax[0].set_title("Correlation between the 28 features"); ax[0].set_xticks(range(0, 28, 4)); ax[0].set_yticks(range(0, 28, 4)); ax[0].grid(False)
    ax[0].set_xticklabels([names[i] for i in range(0, 28, 4)], rotation=90, fontsize=7); ax[0].set_yticklabels([names[i] for i in range(0, 28, 4)], fontsize=7)
    fig.colorbar(im, ax=ax[0], fraction=0.046)
    i1, i2 = names.index("PS1_mean"), names.index("EPS1_mean")
    for s, c in zip((0, 1, 2), ("#0072b2", "#e69f00", "#d55e00")):
        m = prof[:, 2] == s
        ax[1].scatter(X[m, i1], X[m, i2], s=7, color=c, alpha=0.6, label=["no leakage", "weak leakage", "severe leakage"][s])
    ax[1].set_xlabel("PS1 mean pressure (bar)"); ax[1].set_ylabel("EPS1 mean motor power (W)"); ax[1].legend(markerscale=2); ax[1].set_title("Pump state shapes the signatures")
    s = np.linalg.svd(Z - Z.mean(0), compute_uv=False) ** 2
    ax[2].plot(np.arange(1, 29), np.cumsum(s) / s.sum(), marker="o", ms=3, color="#0072b2")
    ax[2].axvline(9, color="#d55e00", ls="--", lw=1); ax[2].text(9.4, 0.5, "q = 9 stored\nsignatures", color="#d55e00")
    ax[2].set_xlabel("number of principal directions"); ax[2].set_ylabel("share of variance"); ax[2].set_title("The features are highly redundant")
    fig.tight_layout(); _save(fig, out, "fig3_data_overview.png")


def fig_gram(res, out):
    G = np.array(res["gram"])
    f = res["facts"][0]
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    im = ax.imshow(G, cmap="viridis", vmin=0, vmax=1)
    for i in range(G.shape[0]):
        for j in range(G.shape[1]):
            ax.text(j, i, f"{G[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if G[i, j] < 0.6 else "black")
    ax.set_title(f"$A^T A$ for the 9 stored keys\nmean off-diagonal similarity {f['mean_abs_similarity']:.2f}, largest {f['max_abs_similarity']:.2f}", fontsize=9)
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
    ax[0].set_ylabel("RMSE on the hidden features (standardized)"); ax[0].set_title("Recovering the hidden sensors"); ax[0].axhline(1.0, color="k", lw=0.6, ls=":")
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
    ax[0].set_ylim(0, 1.5); ax[0].legend(fontsize=7)
    _lines(ax[1], n0, "sigma", "full_rmse"); ax[1].set_xlabel("noise on the observed features (standardized units)"); ax[1].set_ylabel("RMSE on the whole vector"); ax[1].set_title("Nothing hidden: how much noise does recall remove?")
    ax[1].set_ylim(0, 1.5)
    fig.tight_layout(); _save(fig, out, "fig6_noise.png")


def fig_capacity(s, out):
    q = s[s.experiment == "q_sweep"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    _lines(ax[0], q[q.method != "correlation"], "q", "masked_rmse", [m for m in ORDER if m != "correlation"])
    c = q[q.method == "correlation"].sort_values("q")
    ax[0].plot(c.q, c.masked_rmse_mean, color=COL["correlation"], ls="--", marker="o", ms=4, label=LAB["correlation"] + " (off the scale at q>=9)")
    ax[0].set_ylim(0, 1.8); ax[0].set_xlabel("number of stored signatures q  (p = 28 features)"); ax[0].set_ylabel("RMSE on the hidden sensor"); ax[0].set_title("More stored patterns is not better"); ax[0].legend(fontsize=7)
    d = q[q.method == "pseudo_inverse"].sort_values("q")
    ax[1].plot(d.q, d.mean_similarity, marker="o", color="#333333"); ax[1].set_xlabel("number of stored signatures q"); ax[1].set_ylabel("mean |cosine| between stored keys")
    ax2 = ax[1].twinx(); ax2.plot(d.q, d.cond_A, marker="s", color="#d55e00", ls=":"); ax2.set_yscale("log"); ax2.set_ylabel("condition number of A", color="#d55e00"); ax2.grid(False)
    ax[1].set_title("Key similarity and conditioning")
    fig.tight_layout(); _save(fig, out, "fig7_capacity.png")


def fig_similarity(s, out):
    b = s[s.experiment == "similarity"]
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for m in ORDER[1:]:
        d = b[b.method == m].sort_values("mean_similarity")
        ax.errorbar(d.mean_similarity, d.masked_rmse_mean, yerr=d.masked_rmse_std, marker="o", ms=4, capsize=2, color=COL[m], label=LAB[m], lw=1.6)
    ax.set_ylim(0, 2.8); ax.set_xlabel("mean |cosine| between the stored keys (raised on purpose)"); ax.set_ylabel("RMSE on the hidden sensor"); ax.set_title("Controlled key similarity: only the span of the keys matters for $BA^+$")
    ax.legend(fontsize=7)
    fig.tight_layout(); _save(fig, out, "fig8_similarity.png")


def fig_learning(res, out):
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
    for eta, h in res["curves"].items():
        h = np.array(h)
        ax[0].semilogy(h[:, 0], np.maximum(h[:, 1], 1e-12), label=f"$\\eta$ = {eta}")
        ax[1].semilogy(h[:, 0], np.maximum(h[:, 2], 1e-12), label=f"$\\eta$ = {eta}")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("training error  $\\|B - MA\\|_F$"); ax[0].set_title("Error correction: training error per epoch"); ax[0].legend()
    ax[1].set_xlabel("epoch"); ax[1].set_ylabel("distance to the pseudo-inverse memory"); ax[1].set_title("It approaches $BA^+$ only slowly"); ax[1].legend()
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
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for i, (k, c, lab) in enumerate([("clean", "#333333", "true (hidden) value"), ("zero_fill", COL["zero_fill"], "zero fill"), ("nearest_prototype", COL["nearest_prototype"], "nearest stored signature"),
                                      ("pseudo_inverse", COL["pseudo_inverse"], "pseudo-inverse memory")]):
        ax.bar(x + (i - 1.5) * 0.2, f[k], 0.2, color=c, label=lab)
    ax.set_xticks(x); ax.set_xticklabels(names); ax.set_ylabel("standardized value")
    ax.set_title(f"A failure: sensor {f['sensor']}, one test cycle\nnearest signature RMSE {f['rmse_nearest']:.2f}, pseudo-inverse RMSE {f['rmse_pinv']:.2f}", fontsize=9); ax.legend(fontsize=7)
    fig.tight_layout(); _save(fig, out, "fig12_failure_case.png")


def draw_all(root: Path):
    res = json.loads((root / "results" / "results.json").read_text(encoding="utf-8"))
    s = pd.read_csv(root / "results" / "summary.csv")
    out = root / "results" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    import data
    feats = data.load_features(root / "data" / "processed" / "features.npz")
    fig_theory(res, out); fig_exam(res, out); fig_data(res, feats, out); fig_gram(res, out); fig_main(s, out); fig_noise(s, out); fig_capacity(s, out)
    fig_similarity(s, out); fig_learning(res, out); fig_sensors(s, out); fig_grouped(s, out); fig_failure(res, out)
    print("   wrote", len(list(out.glob("*.png"))), "figures to", out)
