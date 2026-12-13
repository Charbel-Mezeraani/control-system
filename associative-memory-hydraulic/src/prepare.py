"""Turn the downloaded UCI sensor files into per-cycle features (mean and standard deviation of each physical sensor).

    python -I src/prepare.py --raw data/raw/extracted --out data/processed/features.npz

The raw folder holds untrusted downloaded files, so this script is kept in a different folder from the data and is run in isolated mode (-I). It only reads
plain numbers with pandas; it never runs anything from the data folder.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # our own code folder, added explicitly because -I removes the script folder from the path

import numpy as np  # noqa: E402

from data import PHYSICAL, read_matrix  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    prof = np.loadtxt(raw / "profile.txt", dtype=float)
    cols, names, samples = [], [], {}
    for s in PHYSICAL:
        m = read_matrix(raw / f"{s}.txt")
        if m.shape[0] != prof.shape[0]:
            raise SystemExit(f"{s}.txt has {m.shape[0]} cycles but profile.txt has {prof.shape[0]}: the rows do not align")
        if not np.isfinite(m).all():
            raise SystemExit(f"{s}.txt contains missing or non-finite values")
        samples[s] = int(m.shape[1])
        cols += [m.mean(axis=1), m.std(axis=1)]
        names += [f"{s}_mean", f"{s}_std"]
        print(f"{s}: {m.shape[0]} cycles x {m.shape[1]} samples", flush=True)
    X = np.stack(cols, axis=1)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, X=X, names=np.array(names), profile=prof, sensors=np.array(PHYSICAL))
    meta = {"cycles": int(X.shape[0]), "features": int(X.shape[1]), "samples_per_cycle": samples, "features_sha256": hashlib.sha256(X.tobytes()).hexdigest(),
            "profile_columns": ["cooler", "valve", "pump", "accumulator", "stable"], "pump_counts": {int(k): int(v) for k, v in zip(*np.unique(prof[:, 2], return_counts=True))}}
    (out.parent / "features_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({k: meta[k] for k in ("cycles", "features", "pump_counts")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
