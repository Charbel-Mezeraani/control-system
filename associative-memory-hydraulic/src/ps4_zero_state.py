"""Why is PS4 the hardest sensor? Writes results/ps4_zero_state.json.

    python src/ps4_zero_state.py

Fact found while checking the live PS4 example: in the UCI data PS4 reads exactly zero (mean AND standard deviation) in many cycles, and that state is tied to the cooler condition. The sensor is
therefore bimodal. This script measures (a) how often it is zero, overall and by cooler state (all 2,205 cycles; descriptive only, nothing is fitted on it) and (b) how the mask-aware ridge and the
gate behave on held-out PS4 cases whose TRUE value is zero or non-zero, pooled over the five ordinary splits. The truth is used only to label the evaluation groups, never by the estimator or the gate.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from data import feature_indices, load_features  # noqa: E402
from evaluate import Setup  # noqa: E402
from memory import masked_ridge_recall  # noqa: E402
import selective as sel  # noqa: E402


def main() -> int:
    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    feats = load_features(ROOT / "data" / "processed" / "features.npz")
    X, names, prof = feats["X"], feats["names"], feats["profile"]
    im, isd = names.index("PS4_mean"), names.index("PS4_std")
    zero = (X[:, im] == 0) & (X[:, isd] == 0)
    out = {"n_cycles": int(len(X)), "n_zero": int(zero.sum()), "share_zero": float(zero.mean()), "mean_zero_but_std_not": int(((X[:, im] == 0) ^ (X[:, isd] == 0)).sum()),
           "by_cooler": {str(int(v)): {"n": int((prof[:, 0] == v).sum()), "share_zero": float(zero[prof[:, 0] == v].mean())} for v in np.unique(prof[:, 0])}, "cells": {}}
    acc = {(t, g): [0, 0.0] for t in ("zero", "nonzero") for g in ("accepted", "flagged")}
    for seed in cfg["seeds"]:
        S = Setup(feats, cfg, seed, "random")
        S.tune_lambda()
        tau = sel.calibrate_threshold(S, cfg["gate"]["target_accept_fraction"])
        h = feature_indices(S.names, ["PS4"])
        obs = np.setdiff1d(np.arange(S.p), h)
        Zt = S.Z["test"]
        cue = np.zeros((S.p, len(Zt)))
        cue[obs] = Zt.T[obs]
        est = masked_ridge_recall(S.A, cue, obs, S.lam)[h]
        sq = ((est - Zt.T[h]) ** 2).sum(axis=0)
        score = sel.nearest_score(S.P, cue, obs)
        z_test = zero[S.idx["test"]]
        for t, tmask in (("zero", z_test), ("nonzero", ~z_test)):
            for g, gmask in (("accepted", score <= tau), ("flagged", score > tau)):
                k = tmask & gmask
                acc[(t, g)][0] += int(k.sum())
                acc[(t, g)][1] += float(sq[k].sum())
    for (t, g), (n, ss) in acc.items():
        out["cells"][f"{t}_{g}"] = {"n": n, "rmse": float(np.sqrt(ss / (2 * n))) if n else None}
    (ROOT / "results" / "ps4_zero_state.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("n_zero", "share_zero", "by_cooler", "cells")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
