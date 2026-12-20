# 10-second window pilot: plan and go/no-go criteria

Written on 18 December 2026, **before any pilot number existed**. Status: optional extension; it is kept out of the main report and talk unless it meets every criterion below.

## Question
Can the same memory (nine stored unit keys, mask-aware ridge, observed-cue gate) recover a known missing sensor over a **10-second window** of a measured cycle, not only over a whole 60-second cycle?

## Design (fixed here)
- Each 60 s cycle is cut into six non-overlapping 10 s windows. Per window and per physical sensor: mean and standard deviation (population, `ddof=0`) of the raw samples (1,000 samples for pressures and motor power, 100 for flows, 10 for temperatures and vibration). 14 sensors → 28 features per window; 2,205 cycles → 13,230 windows. These are window statistics, not reconstructed waveforms.
- **Split at the original cycle level first**, with the project's existing ordinary (pump-stratified) and grouped (whole operating conditions) splits, seeds 0–4. All six windows of a cycle stay in one partition.
- Scaler and stored keys (k-means centroids, 3 per pump state, unit length, B = A) are fitted on the training windows only. λ (same grid as the main experiment) and the gate threshold (80% quantile of the observed-cue score) are chosen on validation windows only, with one hidden sensor, no noise. Test windows only evaluate.
- Cases: every test window × every single hidden sensor (both mean and std withheld). Methods on identical cues: zero fill (training mean), nearest stored pattern (observed coordinates), mask-aware ridge, plus the gate on the ridge estimate.
- Errors: **physical units per sensor** (bar, W, l/min, °C, mm/s) for the hidden mean and std, and the hidden-feature RMSE in the window model's own standardized units for pooling. Standardized errors of the 10 s and the 60 s model are never compared with each other.
- Uncertainty: the test unit is the **cycle** (six correlated windows). Cycle-level mean errors, bootstrap over test cycles (2,000 draws, seed 0) for the confidence interval of a pooled difference; the five seeds share cycles and are descriptive.
- Timing: the complete path for one window (mean/std of the 13 observed sensors' raw 10 s samples already in memory, plus `recover()`) against the 10 s window length.

## Preselected metric and go/no-go
Pooled hidden-feature RMSE (window model, standardized, all 14 single-sensor masks, ordinary split, test windows) of the mask-aware ridge, compared with the better of zero fill and the nearest stored pattern.

**GO only if all hold:**
1. On the ordinary split the ridge's pooled RMSE is at least 10% below the better baseline in at least 4 of 5 seeds, and the cycle-level bootstrap 95% interval of the pooled difference (ridge − better baseline), pooled over the five seeds, excludes zero.
2. In physical units, the ridge's hidden-mean RMSE is below zero fill's for at least 10 of the 14 sensors (seeds pooled, ordinary split).
3. Accepted windows have a lower ridge RMSE than flagged windows in at least 4 of 5 seeds, on both splits.
4. The invalid-output rate (non-finite or negative std) is below 3% on the ordinary split, and no estimate is accepted that is invalid.
5. The complete per-window path takes under 1% of the 10 s window.

**NO-GO** otherwise: keep the established 60 s result, report the pilot as a no-go in the handoff, and do not mention it in the report or talk.

Because the pilot windows reuse the same cycles as the 60 s experiments, a GO is still exploratory: it would be reported as such, with the cycle-level uncertainty, and never as evidence of real-time control.
