"""One command regenerates every number and figure.

    python -I run_all.py                    # verification, experiments, figures (needs data/processed/features.npz; see README for the download)
    python -I run_all.py --figures-only     # re-draw the figures from results/results.json

The scripts live in a different folder from the downloaded data, and are run in isolated mode (-I), because the raw data are untrusted downloaded files.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):   # one thread: floating-point sums in a fixed order, so a rerun gives identical numbers
    os.environ[_v] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import data  # noqa: E402
import evaluate as ev  # noqa: E402
import verify  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--figures-only", action="store_true")
    a = ap.parse_args()
    out = ROOT / "results"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    if not a.figures_only:
        cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
        feats = data.load_features(ROOT / "data" / "processed" / "features.npz")
        meta = json.loads((ROOT / "data" / "processed" / "features_meta.json").read_text(encoding="utf-8"))
        print("1/3 verifying the course mathematics", flush=True)
        ver = verify.run_all()
        assert ver["all_checks_pass"], "a verification check failed"
        print("2/3 running the experiments (5 seeds)", flush=True)
        t0 = time.time()
        res = ev.run_experiments(feats, cfg)
        df = res.pop("records")
        df.to_csv(out / "raw_records.csv", index=False)
        summ = ev.summarize(df)
        summ.to_csv(out / "summary.csv", index=False)
        ev.paired_table(df).to_csv(out / "paired.csv", index=False)
        payload = {"config": cfg, "config_hash": data.config_hash(cfg), "dataset": meta, "verification": ver, "seconds": round(time.time() - t0, 1),
                   "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__}, **res}
        (out / "results.json").write_text(json.dumps(payload, indent=1, default=float), encoding="utf-8")
        print(f"   done in {payload['seconds']} s; wrote results/raw_records.csv, summary.csv, results.json", flush=True)
    print("3/3 drawing the figures", flush=True)
    import figures
    figures.draw_all(ROOT)
    print("finished", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
