"""Offline demo: follow ONE held-out measured cycle through the whole sequence. Standard library only; no data download, no training, no internet.

    python -I demo/offline_demo.py                       # the PS4 failure case, both key rules
    python -I demo/offline_demo.py --case typical_accepted
    python -I demo/offline_demo.py --keys centroid

It reads results/demo_case.json, which run_all.py wrote from the saved held-out predictions (seed 0, ordinary split). If anything fails during a talk, the static fallback is the
figure results/figures/fig18_demo_ps4.png (and fig19_demo_typical.png) and the transcript results/demo_transcript_<case>.txt.

The faults are SIMULATED on a measured cycle. The supervisory system at the end of the chain is a proposal: nothing here is a tested controller.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METHODS = [("zero_fill", "zero fill (training mean)"), ("nearest_prototype", "nearest stored pattern"), ("correlation", "correlation memory  B A^T"),
           ("pseudo_inverse", "pseudo-inverse memory  B A^+"), ("error_correction", "error-correction memory"), ("masked_ridge", "mask-aware ridge (our extension)")]
KEYS = {"centroid": "9 k-means centroids (main experiments)", "real_cycle": "9 real training cycles (key-choice comparison)"}


def run(case: str, keys: list[str]) -> str:
    d = json.loads((ROOT / "results" / "demo_case.json").read_text(encoding="utf-8"))
    c = d["cases"][case]
    names = d["names"]
    hid = [names.index(n) for n in c["hidden_features"]]
    out = []
    p = out.append
    p(f"OFFLINE CASE  seed {d['seed']}, ordinary split, test cycle {c['cycle_in_test']}  ({case.replace('_', ' ')})")
    p("=" * 100)
    p("1. The measured cycle and the simulated outage")
    p(f"   Sensor {c['sensor']} is declared MISSING: its two features {', '.join(c['hidden_features'])} are hidden (set to the training mean, 0).")
    p(f"   The other 13 sensors (26 features) are observed. Missing sensors are simulated; this cycle was measured.")
    for k in keys:
        K = c["keys"][k]
        p("")
        p(f"2. Stored patterns: {KEYS[k]}")
        p(f"   numerical rank {K['numerical_rank']} of 9, smallest singular value / largest = {K['singular_values_rel'][-1]:.1e}, mean |cosine| between keys {K['mean_abs_similarity']:.2f}, largest {K['max_abs_similarity']:.2f}")
        p(f"   cross-talk: the correlation memory misses the stored keys by {K['cross_talk_correlation_recall_error']:.2f} (Frobenius); the pseudo-inverse by {K['pinv_recall_error']:.1e}")
        p("")
        p("3. The SAME damaged cue goes through every method (true hidden values, then each estimate and its error)")
        p(f"   true hidden values: {', '.join(f'{n} = {v:+.2f}' for n, v in zip(c['hidden_features'], K['truth_hidden']))}")
        for m, label in METHODS:
            pred = K["cue"] if m == "zero_fill" else K["prediction"][m]
            vals = ", ".join(f"{pred[i]:+.2f}" for i in hid)
            p(f"   {label:38s} estimate ({vals})   hidden-feature RMSE {K['rmse_hidden'][m]:.2f}")
        p("")
        p("4. The gate (needs no hidden value): distance of the OBSERVED cue to its nearest stored pattern")
        verdict = "ACCEPT: the estimate would be offered with an 'accepted' label" if K["accepted"] else "FLAG: the estimate is NOT offered; ask another source or an operator"
        p(f"   score {K['score']:.3f}   threshold (chosen on validation cycles) {K['threshold']:.3f}   nearest stored pattern: #{K['nearest_stored_pattern']}")
        p(f"   -> {verdict}")
        e, n = K["score_hist"]["edges"], K["score_hist"]["counts"]
        below = sum(cnt for lo, cnt in zip(e, n) if lo + (e[1] - e[0]) <= K["score"])
        p(f"   about {below / sum(n):.1%} of the one-sensor test cases of this run have a smaller score than this case")
    p("")
    p("5. What this does and does not show")
    p("   An accepted estimate is only 'less likely to be wrong' (accepted pseudo-inverse cases still exceed an error of 1 about 4% of the time); a flag does not repair the estimate.")
    p("   The supervisory system that would use the label is a proposed interface, not a tested controller. This is one illustrative case, not evidence.")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="ps4_failure", choices=["ps4_failure", "typical_accepted"])
    ap.add_argument("--keys", default="both", choices=["both", "centroid", "real_cycle"])
    ap.add_argument("--save", action="store_true", help="also write results/demo_transcript_<case>.txt (the static fallback)")
    a = ap.parse_args()
    text = run(a.case, ["centroid", "real_cycle"] if a.keys == "both" else [a.keys])
    print(text)
    if a.save:
        (ROOT / "results" / f"demo_transcript_{a.case}.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
