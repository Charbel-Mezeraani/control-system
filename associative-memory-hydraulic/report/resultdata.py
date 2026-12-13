"""Every number the report and the slides quote comes from here (results.json, summary.csv, paired.csv). Qualitative claims are ASSERTED against the data before they are written,
so a text can never say something the results do not show."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = json.loads((ROOT / "results" / "results.json").read_text(encoding="utf-8"))
S = pd.read_csv(ROOT / "results" / "summary.csv")
P = pd.read_csv(ROOT / "results" / "paired.csv")
RAW = pd.read_csv(ROOT / "results" / "raw_records.csv")
METHODS = ["zero_fill", "nearest_prototype", "correlation", "pseudo_inverse", "error_correction", "masked_ridge"]
NAME = {"zero_fill": "Zero fill (training mean)", "nearest_prototype": "Nearest stored signature", "correlation": "Correlation memory B Aᵀ", "pseudo_inverse": "Pseudo-inverse memory B A⁺",
        "error_correction": "Error-correction memory", "masked_ridge": "Mask-aware ridge (our extension)"}


def f3(x):
    return f"{x:.3f}"


def cell(exp, method, metric, k=None, sigma=0.0, q=None, blend=None, split=None, sensor=None, stat="mean"):
    d = S[(S.experiment == exp) & (S.method == method)]
    if k is not None:
        d = d[d.k_hidden == k]
    if exp in ("main", "noise", "grouped"):
        d = d[d.sigma == sigma]
    if q is not None:
        d = d[d.q == q]
    if blend is not None:
        d = d[d.blend == blend]
    if sensor is not None:
        d = d[d.sensor == sensor]
    assert len(d) == 1, (exp, method, metric, k, sigma, q, blend, sensor, len(d))
    return float(d[f"{metric}_{stat}"].iloc[0])


def pm(exp, method, metric, **kw):
    """'0.561 ± 0.087' (mean and standard deviation across seeds)."""
    return f"{cell(exp, method, metric, **kw):.3f} ± {cell(exp, method, metric, stat='std', **kw):.3f}"


def paired(exp, k, sigma, metric, a, b):
    d = P[(P.experiment == exp) & (P.k_hidden == k) & (P.sigma == sigma) & (P.metric == metric) & (P.A == a) & (P.B == b)]
    assert len(d) == 1, (exp, k, sigma, metric, a, b)
    r = d.iloc[0]
    return {"diff": float(r.mean_diff_A_minus_B), "std": float(r.std_diff), "wins": int(r.seeds_where_A_is_better), "n": int(r.n_seeds)}


def check(cond, message):
    if not cond:
        raise AssertionError("a claim in the text is not supported by the results: " + message)


F0 = RES["facts"][0]
FAIL = RES["failure"]
CFG = RES["config"]
VER = RES["verification"]
SEEDS = len(CFG["seeds"])
SENSORS = RES["sensors"]
