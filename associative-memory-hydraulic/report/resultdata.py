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
CUT = pd.read_csv(ROOT / "results" / "svd_cutoff.csv")
N_TESTS = sum(1 for f in sorted((ROOT / "tests").glob("test_*.py")) for line in f.read_text(encoding="utf-8").splitlines() if line.startswith("def test_"))   # DEFINED tests; pass/fail is reported by pytest

META = json.loads((ROOT / "project_meta.json").read_text(encoding="utf-8"))
PLACEHOLDER_AUTHORS = "[Author names: to be completed by the authors]"
PLACEHOLDER_DATE = "[submission date: to be completed]"
PLACEHOLDER_PATTERN = r"\[[^\]]*to be completed[^\]]*\]"


def _filled(x):
    return isinstance(x, str) and x.strip() != ""


AUTHOR_NAMES = [a.get("name") for a in META["authors"]]
AUTHORS = ", ".join(AUTHOR_NAMES) if all(_filled(n) for n in AUTHOR_NAMES) else PLACEHOLDER_AUTHORS
DATE = META["submission_date"] if _filled(META["submission_date"]) else PLACEHOLDER_DATE
COURSE = META["course"]
CONTRIBUTIONS = [f"{a['name']}: {a['contribution']}" for a in META["authors"] if _filled(a.get("name")) and _filled(a.get("contribution"))]
CONTRIBUTIONS_COMPLETE = len(CONTRIBUTIONS) == len(META["authors"])
AI_STATEMENT = META.get("ai_assistance_statement") if _filled(META.get("ai_assistance_statement")) else None        # optional: absent or empty means nothing is printed
PDF_CHECKED = META.get("course_pdf_exercises_checked") is True


def placeholders(texts):
    """Every unresolved '[... to be completed ...]' marker found in the given strings, so a builder can warn that the document is not final."""
    import re
    found = []
    for t in texts:
        found += re.findall(PLACEHOLDER_PATTERN, t)
    return sorted(set(found))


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


def cut_mean(variant, col="test_k1", stat="mean"):
    """Mean (or std) across seeds of one column of the cutoff experiment for one variant ('chapter_pinv', 'rank_8', ...)."""
    d = CUT[CUT.variant == variant][col]
    assert len(d) == len(CFGJ["seeds"]), variant
    return float(d.mean() if stat == "mean" else d.std(ddof=1))


def cut_selected(col="test_k1"):
    """Per-seed values (indexed by seed) of the rank chosen on validation cycles."""
    d = CUT[CUT.selected].set_index("seed")
    assert len(d) == len(CFGJ["seeds"])
    return d[col]


def main_per_seed(method, k=1, metric="masked_rmse"):
    d = RAW[(RAW.experiment == "main") & (RAW.split == "random") & (RAW.k_hidden == k) & (RAW.sigma == 0.0) & (RAW.method == method)].set_index("seed")[metric]
    assert len(d) == len(CFGJ["seeds"])
    return d


def check(cond, message):
    if not cond:
        raise AssertionError("a claim in the text is not supported by the results: " + message)


GS = pd.read_csv(ROOT / "results" / "gate_summary.csv")            # gate metrics: mean and std over the 5 seeds
GC = pd.read_csv(ROOT / "results" / "gate_cases.csv")              # the same, one row per seed
GRC = pd.read_csv(ROOT / "results" / "gate_risk_coverage.csv")
GPS = pd.read_csv(ROOT / "results" / "gate_per_sensor.csv")
KM = pd.read_csv(ROOT / "results" / "key_choice_main.csv")
DEMO = json.loads((ROOT / "results" / "demo_case.json").read_text(encoding="utf-8"))


def gate(split, keys, k, sigma, method, metric, stat="mean"):
    """One cell of results/gate_summary.csv: e.g. gate('random', 'centroid', 1, 0.0, 'pseudo_inverse', 'rmse_acc')."""
    d = GS[(GS.split == split) & (GS["keys"] == keys) & (GS.k_hidden == k) & (GS.sigma == sigma) & (GS.method == method)]
    assert len(d) == 1, (split, keys, k, sigma, method)
    return float(d[f"{metric}_{stat}"].iloc[0])


def gate_seeds(split, keys, k, sigma, method):
    """Per-seed rows (indexed by seed) of results/gate_cases.csv."""
    d = GC[(GC.split == split) & (GC["keys"] == keys) & (GC.k_hidden == k) & (GC.sigma == sigma) & (GC.method == method)].set_index("seed")
    assert len(d) == len(RES["config"]["seeds"]), (split, keys, k, sigma, method)
    return d


def key_seeds(split, keys, k, method, metric="masked_rmse"):
    d = KM[(KM.split == split) & (KM["keys"] == keys) & (KM.k_hidden == k) & (KM.method == method)].set_index("seed")[metric]
    assert len(d) == len(RES["config"]["seeds"]), (split, keys, k, method)
    return d


def sel_facts(split, keys):
    """The per-seed structural facts of the stored keys for one split type and key rule (results.json: selective_facts)."""
    return [f for f in RES["selective_facts"] if f["split"] == split and f["keys"] == keys]


CFGJ = RES["config"]
F0 = RES["facts"][0]
FACTS_ALL = RES["facts"]                                    # five random-split and five grouped-split setups
FAIL = RES["failure"]
CFG = RES["config"]
VER = RES["verification"]
SEEDS = len(CFG["seeds"])
SENSORS = RES["sensors"]
