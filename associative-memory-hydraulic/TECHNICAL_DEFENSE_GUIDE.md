# Technical defense guide

Associative memory for recovering missing hydraulic sensor readings — a supervisory missing-sensor recovery module.
Written for the two authors, to rehearse before the oral defense. It is **not** part of the page-limited report (`report/report.pdf`); the report is the document to submit, this guide is what you study.

**Verified against:** branch `review/current-project` at `309b55d` plus the uncommitted working tree, 19 December 2026. Every number below was read from `results/` or recomputed by running the current code (`report/walkthrough.py`, `src/gate_calibration.py`, `src/recovery_audit.py`). Function references are written `file::function` and are checked by `tests/test_defense_guide.py`, so a renamed function breaks a test instead of silently leaving this guide wrong.
If a number here ever disagrees with `results/`, the results win: fix the guide.

---

## 0. The one-paragraph version (learn this by heart)

A hydraulic test rig has 14 physical sensors. We turn every 60-second cycle into 28 numbers (mean and standard deviation of each sensor). When one sensor is **known** to be missing, we propose its mean and standard deviation from the other 13. We store nine typical patterns of training cycles (k-means centroids, three per pump-leakage state) as a Chapter 2 auto-associative memory. The Chapter 2 memories recall badly when a coordinate is missing, so we added a **mask-aware ridge** recall that fits the stored patterns to the *observed* coordinates only and reads the missing coordinates from the same mixture. A **gate** measures how far the observed readings are from the nearest stored pattern and accepts the proposal if that distance is below a threshold taken from validation cycles. We also check that the result is finite and that no standard deviation is negative. The real missing value is revealed only afterwards, to score the proposal. All outages are **simulated** on measured held-out cycles. The output is a supervisory *proposal*: no controller, no closed loop, no real-time claim.

The oral message, simply: "We trained and tested a memory readout from stored hydraulic patterns. For a known missing sensor, our module uses the surviving sensors to propose a reading and decides whether to offer it or flag it. The trained readout was close, but the ridge worked slightly better in our tests, so the ridge drives the live proposal."

What you must never say: "fault detection", "controller", "closed loop", "real-time", "the gate guarantees", "ridge is always best", "statistically significant".

---

## 1. The system, block by block

Numbers match Fig. 1 and Section II of the report.

| # | Block | Input → output | Fitted on | Implemented by |
|---|---|---|---|---|
| 1 | Feature preparation | raw samples of a sensor (6000 / 600 / 60 values per cycle) → mean and std; 28 numbers x in physical units | nothing | `src/data.py::extract_features` (experiments), `demo/live_demo.py::cue_from_raw` (demo) |
| 2 | Outage and mask (simulated) | measured cycle + names of missing sensors → cue with NaN at their mean and std; index sets H (hidden), O (observed) | nothing | `src/data.py::corrupt` (experiments), `src/recovery.py::cycle_cue` and `src/recovery.py::RecoveryModel.missing_features` (runtime) |
| 3 | Standardization | observed features x_O → z_O = (x_O − μ_O)/σ_O | TRAIN | `src/data.py::Standardizer`, `src/recovery.py::RecoveryModel.to_standardized` |
| 4 | Stored memory | training cycles → P (28×9 patterns), A (same columns, unit length) | TRAIN (k-means); pump label organizes storage | `src/data.py::stored_signatures`, `src/memory.py::unit_columns` |
| 5 | Mask-aware reconstruction | z_O, A, λ → ẑ_H | λ on VAL | `src/recovery.py::recover`, `src/memory.py::masked_ridge_recall` |
| 6 | Physical units and repair | ẑ_H → x̂_H = σ_H ẑ_H + μ_H; repaired vector keeps observed readings | nothing | `src/recovery.py::RecoveryModel.to_physical`, `src/recovery.py::recover` |
| 7 | Validity checks (incl. the post-hoc, assumption-based pressure floor, policy v2) | estimate, mask, observed values → reasons | nothing | `src/recovery.py::recover` |
| 8 | Gate | z_O, P → score s | τ on VAL | `src/selective.py::nearest_score`, `src/selective.py::calibrate_threshold` |
| 9 | Decision | reasons, s, τ → ACCEPT or FLAG | nothing | `src/recovery.py::RecoveryResult`, `src/recovery.py::recover` |
| 10 | Reveal (evaluation only) | measured x_H → errors, RMSE | nothing | `demo/live_demo.py::LiveSession.reveal`, `src/evaluate.py::evaluate` |

For every block, be able to say five things (the report's cards do): input and output; what it stores or learns and from which split; the equation; why it is needed when a sensor is unavailable; what can fail and how.

### What "TRAIN", "VAL", "TEST" mean here

| Split | Used for | Never used for |
|---|---|---|
| TRAIN (60%) | scaler μ, σ; k-means patterns; the pump label for storage | choosing λ, τ |
| VAL (20%) | choosing λ (ridge) and τ (gate threshold) | fitting patterns, reporting results |
| TEST (20%) | reporting errors, acceptance rates | fitting or choosing anything |

Seed 0, ordinary split: 1,323 / 440 / 442 cycles. Grouped split seed 0: 1,327 / 449 / 429. The ordinary split (`src/data.py::split_random`) is stratified by pump state. The grouped split (`src/data.py::split_grouped`) keeps whole operating conditions (cooler, valve, pump, accumulator) in one part, so a test cycle's exact condition never occurs in training.

---

## 2. Symbols and metrics

| Symbol | Meaning |
|---|---|
| p = 28 | number of features: mean and std of 14 sensors |
| q = 9 | number of stored patterns (3 per pump state × 3 states) |
| x ∈ ℝ²⁸ | one cycle's features, physical units |
| z | standardized features, z = (x − μ)/σ, with μ, σ from TRAIN |
| O, H | index sets of observed and hidden features; H holds the mean and the std of each missing sensor |
| P ∈ ℝ^(28×9) | stored patterns (k-means centroids, standardized units) |
| A ∈ ℝ^(28×9) | stored keys: columns of P scaled to unit length, a_j = P_j / ‖P_j‖ |
| B | responses; B = A here (auto-association) |
| M | memory matrix, recall b = M a |
| A_O, A_H | rows of A at observed / hidden coordinates |
| c ∈ ℝ⁹ | mixture coefficients: how much of each stored pattern the cue contains |
| λ | ridge penalty (0.1 in all ten setups) |
| ẑ_H, x̂_H | estimated hidden coordinates, standardized / physical |
| s | gate score: RMS distance over O to the nearest stored pattern |
| τ | gate threshold (80% quantile of validation scores; seed 0: 0.464 ordinary, 0.682 grouped) |
| η | learning rate of the error-correction rule (0.5; must satisfy 0 < η‖a‖² < 2) |
| v_j | cross-talk of the correlation memory on key j |

| Metric | Definition | Where |
|---|---|---|
| hidden-feature RMSE (standardized) | √(mean over hidden coordinates of (ẑ − z_true)²), pooled over cases; the benchmark metric. A per-case value above 1.0 is called a "large error". | `src/evaluate.py::evaluate`, `src/evaluate.py::score` |
| accepted / flagged RMSE | the same metric on accepted / flagged cases | `src/selective.py::gate_metrics` |
| large errors flagged | share of cases with per-case RMSE > 1.0 that the gate flags | `src/selective.py::gate_metrics` |
| AUROC, Spearman | how well the score ranks bad cases / how rank-correlated score and error are | `src/selective.py::_auroc`, `gate_metrics` |
| risk–coverage curve | error of the accepted set when the lowest-score cases are accepted first | `src/selective.py::risk_coverage` |
| oracle | accepts the cases with smallest true error: an unreachable bound | `gate_metrics` |
| negative-std rate, non-finite rate | shares of runtime estimates with a negative std / a non-finite value (0%); kept separate. The older column `invalid_output_rate` is their union (equal to the negative-std rate because non-finite is 0) | `src/recovery_audit.py::audit_setup` |
| gate-only, runtime ACCEPT before / after the pressure check | acceptance by the gate alone; by `recover()` without / with the post-hoc pressure floor; before = decision policy `validity-v1`, after = `validity-v2+assumed-pressure-floor`, both real `recover()` calls on the same model; `moved` = ACCEPT under v1 and FLAG under v2 | `src/recovery_audit.py::audit_setup` |
| mean abs cosine | mean |a_j·a_k| over j ≠ k: how similar the keys are | `src/memory.py::mean_abs_similarity` |
| condition number, numerical rank | σ_max/σ_min and the count of singular values above 1e-10·σ_max | `src/memory.py::numerical_rank`, `src/evaluate.py::Setup.facts` |

Why standardized RMSE: the 28 features have wildly different units (EPS1 mean ≈ 2495 W with σ 74; PS5 std ≈ 0.022 bar with σ 0.0015). In standardized units one error number is comparable across sensors and across mean/std features. For a supervisor you also need physical units: the proposal and the demo report those (bar, °C, …).

---

## 3. Each method, step by step

### 3.1 Features (block 1)
`extract_features` reads each sensor file (one row per cycle), checks that the number of rows matches `profile.txt` and that every sample is finite, then stores `m.mean(axis=1)` and `m.std(axis=1)`. NumPy's default `std` is the **population** std (ddof = 0). 14 sensors × 2 = 28 features. The virtual sensors CE, CP, SE are excluded: they are computed by the rig, not measured, so "missing physical sensor" would be meaningless for them.

### 3.2 Splits and leakage rules
1. split cycles (`split_random` / `split_grouped`) **before** anything else;
2. `Standardizer.fit` on TRAIN (`std == 0` replaced by 1); `transform` on every part;
3. k-means on TRAIN only;
4. λ and τ on VAL only;
5. TEST only evaluates.
Guarded by `tests/test_pipeline.py` (scaler on training cycles only, stored signatures from training only, λ on validation only) and `tests/test_recovery.py::test_scaler_keys_lambda_and_threshold_come_from_training_and_validation_only`.

### 3.3 Standardization (block 3)
z = (x − μ)/σ. Needed because without it the nearest-pattern distance and the ridge fit would be dominated by large-unit features. It also means "0" in standardized units is "the training mean", which is what a fixed memory is fed for a missing value.

### 3.4 Stored patterns (block 4): `stored_signatures`
For each pump state (0, 1, 2) run `KMeans(n_clusters=3, n_init=10, random_state=seed)` on the standardized TRAIN cycles of that state. Centroids = P (28 × 9). A = `unit_columns(P)`. Consequences you must know:
- **keys are not orthogonal**: mean abs cosine 0.467, largest 0.992 (seed 0);
- **keys are linearly dependent by construction**: the scaler is fitted on TRAIN so the cycle-weighted mean of the TRAIN data is 0, and each centroid is the mean of its cluster, hence Σⱼ nⱼ‖Pⱼ‖aⱼ = 0 (residual < 1e-8). Numerical rank is 8, smallest singular value 2.1e-14 of the largest, condition number 4.7e13. NumPy still reports rank 9 because 2e-14 is above its cutoffs. (`src/evaluate.py::Setup.facts`, `tests/test_pipeline.py::test_the_stored_signatures_are_dependent_by_construction`);
- **a cluster can be tiny**: in 3 of the 5 ordinary seeds one stored pattern is a single training cycle (seed 0: cluster sizes 482, 250, **1**, 138, 65, 92, 132, 72, 91).

### 3.5 Correlation memory (Chapter 2): `memory.py::correlation_memory`
M = B Aᵀ. For auto-association M = A Aᵀ. Recall of a stored unit key: M a_j = a_j + v_j, v_j = Σ_{k≠j} a_k (a_kᵀ a_j) = **cross-talk** (`memory.py::cross_talk`). It is zero when keys are orthogonal (sufficient). Hand example (`src/verify.py::hand_example`): a₁ = (1,0,0), a₂ = (0.6,0.8,0), b₁ = (1,0), b₂ = (0,1): recall of a₁ is (1, 0.6) instead of (1, 0): cross-talk (0, 0.6) = b₂ × (a₂ᵀa₁). In our data: stored-key recall error (Frobenius) 8.7; recovery error 2.248 vs 0.976 for zero fill.

### 3.6 Pseudo-inverse memory: `memory.py::pseudo_inverse_memory`
M = B A⁺ (`numpy.linalg.pinv`, SVD-based). With independent columns A⁺ = (AᵀA)⁻¹Aᵀ and M A = B exactly. For B = A: M = A A⁺ is the orthogonal projector onto span(A): every stored key is recalled exactly (up to rounding) and a damaged cue is replaced by its projection. This holds at any rank because A A⁺ A = A, so our dependent keys (rank 8 of 9) do not stop stored keys from being recalled; independence is needed only for M A = B with arbitrary B, and for the Gram formula. A projector never increases the norm (`test_the_pseudo_inverse_projector_never_increases_the_norm_of_any_vector`). Our keys are dependent, so the Gram formula is not valid; `pinv` is used, and with its default cutoff (rcond 1e-15) it keeps one rounding-level direction (norm ≈ 1 difference from the rank-8 projector; removing it lowers the error from 0.561 to 0.536). Hence three different cutoffs exist (`memory.py` constants): pinv default 1e-15, `matrix_rank` default max(p,q)·ε ≈ 6e-15, ours 1e-10.

### 3.7 Error-correction memory: `memory.py::error_correction_memory`
Start M = 0; for each epoch visit pairs k = 0…8 in fixed order: M ← M + η (b_k − M a_k) a_kᵀ. For unit keys one update multiplies pair k's residual by 1 − η‖a_k‖², so the update is a strict contraction only for 0 < η‖a_k‖² < 2: at η‖a_k‖² = 2 the residual just changes sign without shrinking, above 2 it grows, and the code refuses η‖a_k‖² ≥ 2. From M = 0 it moves toward the pseudo-inverse solution. With η = 0.5 and ≤ 2000 epochs we **stop at the epoch limit** with training error 3.8e-4 > tolerance 1e-10 (η = 1 reaches the tolerance after 1,960 epochs, just inside the limit: the weakest directions of the nearly dependent keys converge slowly). So the "error correction" numbers in the tables are the iterate after the 2000-epoch limit, **not a converged memory**: about 0.006 (Frobenius) from the rank-8 pseudo-inverse. It is slightly better than the plain pinv because it never creates the rounding-level direction.

### 3.8 Why a *masked* cue defeats a fixed memory
A fixed M multiplies a full 28-vector. For a missing coordinate we must put something: 0 (the training mean). M cannot tell this invented 0 from a real 0. For the projector this means: find the point in span(A) closest to the *whole* vector, including the invented zeros ⇒ the hidden estimate tends toward 0 and the observed coordinates are changed too. `test_projecting_a_zero_filled_cue_can_move_the_hidden_coordinate_farther_from_the_truth` builds an example. Correlation memory adds cross-talk on top. Nothing in M encodes "this coordinate is unknown".

### 3.9 Mask-aware ridge (our extension): `memory.py::masked_ridge_recall`, used in `recovery.py::recover`
Minimize J(c) = ‖A_O c − z_O‖² + λ‖c‖². Setting the gradient to zero: 2A_Oᵀ(A_O c − z_O) + 2λc = 0 ⇒ **(A_OᵀA_O + λI) c = A_Oᵀ z_O**. The matrix is positive definite for λ > 0, so c is unique: **c = (A_OᵀA_O + λI)⁻¹ A_Oᵀ z_O**, then **ẑ_H = A_H c**. In code: `np.linalg.solve(Ao.T @ Ao + lam*np.eye(q), Ao.T @ z[obs])` then `A[h] @ c`.
- Hidden coordinates never enter (tests: `test_mask_aware_ridge_ignores_the_hidden_coordinates`, `test_changing_the_hidden_values_without_changing_the_cue_cannot_change_the_output`).
- Nothing hidden and λ → 0 reduces to the pseudo-inverse recall (`test_mask_aware_ridge_with_everything_observed_and_no_ridge_equals_the_pseudo_inverse_recall`).
- λ is needed: A_O has 26 rows but the dependence of the nine patterns makes AᵀA singular (smallest eigenvalue of A_OᵀA_O is 0.000 in the TS3 case).
- λ chosen by `evaluate.py::Setup.tune_lambda` on VAL cues (`validation_cues`: one and two missing sensors, noise 0 and 0.5, all sensors). Seed 0 validation RMSE by λ: 1e-4 → 1.147; 1e-3 → 0.956; 1e-2 → 0.752; **0.1 → 0.670**; 1 → 0.774; 10 → 1.075. Same winner (0.1) in all ten setups. Small λ trusts the observed coordinates too much (large c, extrapolation); large λ shrinks the mixture toward the mean.
- `masked_ridge_recall` returns the *full* reconstruction A c (it also rewrites observed coordinates); the **runtime** `recover` keeps the observed readings and replaces only H.

### 3.10 The runtime function: `recovery.py::recover`
Order of operations (read the code in this order):
1. copy `x` (never modify the caller's array); shape must be (28,), else `RecoveryInputError`;
2. `missing_features(missing)`: names validated (empty, duplicate, unknown, non-string → `RecoveryInputError`); returns feature indices H;
3. no observed sensor → FLAG; non-finite observed reading → FLAG;
4. more than 2 missing sensors → add a reason (only 1–2 were validated);
5. standardize observed coordinates, solve the ridge, `est_z = A[h] @ c`;
6. gate score `nearest_score(P, z, obs)`;
7. estimate or score not finite → FLAG; convert with `to_physical`; not finite in physical units → FLAG;
8. build `SensorEstimate` per missing sensor; **negative std → reason; pressure mean below the ASSUMED floor −1.01325 bar → reason (policy v2 only, post hoc); never clamped**;
9. repaired vector: copy of x with H replaced (observed copied through unchanged);
10. `score > τ` → reason; `status = "FLAG" if reasons else "ACCEPT"`; `accepted_replacement` is True only for ACCEPT.
`recover()` has no parameter for the true value (its only extra parameter, `policy`, is the NAME of a decision policy): `tests/test_recovery.py::test_recover_has_no_parameter_for_the_truth`. The result carries `model_id` (stored parameters only) and `policy` (decision rules) separately.

### 3.11 The gate and its calibration
Score (`selective.py::nearest_score`): s = min_j √(mean_{i∈O}(z_i − P_ij)²). It uses P (pre-normalization patterns), only observed coordinates, no label, no hidden value.
Calibration (`selective.py::calibrate_threshold`, `src/gate_calibration.py`): for every VAL cycle and every single-sensor outage (14 masks, no noise) compute s; τ = 80% quantile. Seed 0 ordinary: 440 × 14 = 6,160 scores, τ = 0.4642. Then τ is frozen.
**Why this uses no hidden test reading** — verified in `results/gate_calibration.json`: τ is identical when TEST cycles are replaced by random numbers; τ is identical when the hidden coordinates of VAL cycles are replaced by random numbers; and a test case's score is identical when its hidden true value is replaced.
The 80% is a **policy**, not an optimum: the risk–coverage curve (report Fig. 4a) is fairly flat between 30% and 90% coverage. On test cycles the runtime gate accepts 81.98% (ordinary) and 82.68% (grouped); τ is refitted per split (grouped seed 0: 0.682).
What it does **not** do: it was calibrated without noise, so noisy cues are flagged more (accepts 6.7% of pseudo-inverse cases at σ = 0.5); it cannot tell noise from unfamiliarity; it is blind to PS4's two states.

### 3.12 Live demo: compute first, reveal second (`demo/live_demo.py`)
- `HeldOut.cue(cycle, features)` returns the cycle with the missing features NaN; `HeldOut.truth(cycle)` is the only way to the measured values, and every call is logged.
- `LiveSession.propose` reads only the **observed** sensors' raw files, builds the cue with `cue_from_raw`, times feature preparation (disk read excluded) and inference separately, calls `recover()`.
- `LiveSession.reveal` reads the truth and the hidden sensor's raw file only now, and compares with the proposal; it refuses a proposal not issued by this session.
- Tests: `test_raw_proposal_opens_only_the_observed_sensors_and_the_hidden_ones_only_at_reveal` (spies on `open()`), `test_a_corrupted_hidden_raw_file_cannot_change_the_proposal_and_is_only_read_at_reveal`.
- Commands: `python demo/live_demo.py --pause --preset typical_accepted`, `... --preset ps4_failure`, `... --cycle 100 --sensors FS1 TS2`. Use plain `python`, not `python -I`.

### 3.13 Evidence design and its limits
5 seeds × {ordinary, grouped}; every method gets identical corrupted cues (`evaluate.py::Setup.reconstruct`); paired per-seed differences (`evaluate.py::paired_table`). Five seeds share test cycles within a split type, the sweeps reuse the same test cohorts and the PS4 example was picked from test outcomes: **descriptive, not significance tests**. Only λ and τ are chosen on data (VAL).

### 3.10 The trained comparison readout: functions, training, inference, decision
**Training (once, when the model bundle is built).** `src/masked_learning.py::train_error_correction` applies the Chapter 2 rule W ← W + η (v_k − W u_k) u_kᵀ from W = 0 to the nine stored TRAIN-derived keys, one 2 × 26 readout per one-sensor mask (observed rows u_k = a_k[O] → hidden rows v_k = a_k[H]). `src/masked_learning.py::fit_choice` picks the learning rate (config `eta_grid`) and the stopping epoch (a fixed grid) on VALIDATION cycles only, using the same one-sensor cues as the ridge λ search; `src/masked_learning.py::readout_weights` stacks the chosen weights and `src/masked_learning.py::learned_identity` hashes keys, settings and weights. `src/recovery.py::RecoveryModel.from_setup` (with `learned=True`, used by `demo/live_demo.py::build_bundle`) stores them in the model; `src/recovery.py::RecoveryModel.learned_arrays` writes them to the bundle. Seed 0, ordinary split: η = 0.1, 30 epochs, identity d7cfe6285020; the ridge model id a3ce3e3ce898 is unchanged.

**Inference.** `src/recovery.py::learned_estimate` standardizes the observed part of the same cue exactly as `recover()` does, applies the stored W of the one missing sensor, converts to physical units, copies the observed readings through unchanged and reports the estimate as computed (finite? std ≥ 0? never clamped). It refits nothing, has no parameter for a hidden value, returns None for two missing sensors or for a model without readouts, and is not called by `recover()`.

**Decision.** Unchanged: `src/recovery.py::recover` solves the ridge, scores the gate and applies the validity policy; ACCEPT or FLAG belongs to the ridge estimate only. In the demo `demo/live_demo.py::LiveSession.propose` calls `recover()` and then `learned_estimate()` on the SAME masked cue (hidden features NaN; neither the saved truth nor the hidden sensor's raw file is touched), so BEFORE Enter `render_proposal` shows section 2 with two labelled proposals: "RIDGE - the live proposal" with its gate score and ACCEPT / FLAG, and "TRAINED NEURAL MEMORY - a tested candidate with NO ACCEPT / FLAG decision" with its estimate and validity (an invalid estimate is printed as "INVALID: …, shown as computed, not clamped"). AFTER Enter `LiveSession.reveal` only scores what was already shown: `render_reveal` prints the measured value, each method's error and RMSE, and section 5, "TESTED COMPARISON, not the live decision". `demo/live_demo.py::replay` (rows from `replay_rows`, which also draw the slide-8 figure) runs eight fixed held-out cycles (every 50th, sensor of case i = sensors[(5 i) mod 14], fixed in advance) through the same `recover()` path and logs proposal, ACCEPT or FLAG, reason and the later-revealed error: an offline replay of 60-second cycles, not real time and not closed loop.

**Tested** (`tests/test_learned_runtime.py`, `tests/test_masked_learning.py`): `test_the_weights_are_what_the_error_correction_rule_learns_from_the_stored_train_keys`, `test_the_stopping_choice_uses_validation_cycles_only`, `test_a_hidden_value_cannot_change_the_trained_estimate_and_observed_readings_pass_through`, `test_recover_and_its_decision_are_unchanged_by_the_presence_of_the_trained_readouts`, `test_the_trained_estimate_has_no_gate_and_invalid_values_are_reported_not_clamped`, `test_the_demo_proposes_both_estimates_before_the_reveal_from_the_same_masked_cue`, `test_changing_the_hidden_value_cannot_change_either_estimate_shown_before_enter`, `test_no_hidden_file_is_opened_before_enter_and_a_corrupted_hidden_file_changes_neither_estimate`, `test_the_ridge_decision_is_unchanged_by_the_trained_candidate_in_the_demo`, `test_an_invalid_trained_estimate_is_labelled_invalid_before_and_after_enter_not_hidden_or_clamped`, `test_the_eight_cycle_replay_and_the_saved_ridge_decisions_are_unchanged_by_the_candidate_in_the_proposal`, and the ridge-equivalence tests. The five-seed comparison (`src/masked_learning_experiment.py`, `results/masked_learning_*.csv`) is exploratory because the test cohorts were reused: trained readout 0.465 against ridge 0.461 (ordinary) and 0.474 against 0.467 (grouped), better in 1 of 5 and 0 of 5 seeds. On the single PS4 demo cue the trained estimate is closer (0.60 against 1.37), but over all PS4 test cases it is slightly worse (0.76 against 0.74); nothing was tuned on PS4 and the FLAG is the ridge's decision.

---

## 4. One cycle, numerically (what `report/walkthrough.py` prints)

Model: seed 0, ordinary split; q = 9, λ = 0.1, τ = 0.4642.

| Step | TS3 missing (test cycle 405, dataset cycle 1973) | PS4 missing (test cycle 0, dataset cycle 1) |
|---|---|---|
| observed features | 26 | 26 |
| largest standardized observed reading | PS4 mean +1.80 | PS5 std +10.92 |
| nearest stored pattern (1-based) | #9, distance 0.113 | #1, distance 3.984 |
| mixture c | ‖c‖ = 2.44, max abs 1.63; observed part fitted to RMSE 0.118 | ‖c‖ = 16.4, max abs 13.7; observed part fitted only to RMSE 2.47 |
| ẑ_H (standardized) | (−1.176, −0.308) | (−1.828, +1.214) |
| x̂_H (physical) | 39.007 °C, 0.0659 °C | **−5.208 bar**, 0.590 bar |
| validity | all pass (a pressure floor does not apply to °C) | finite, std ≥ 0, 1 ≤ 2 missing pass; **mean −5.208 bar < assumed floor −1.01325 bar: reason (post hoc, assumption-based)** |
| gate | s = 0.113 ≤ τ → pass | s = 3.984 > τ (about 9×) → FLAG |
| decision | **ACCEPT** | **FLAG** with two reasons: the assumed pressure floor and the gate score; the result names its policy (`validity-v2+assumed-pressure-floor`) next to the model id |
| revealed | 39.229 °C, 0.0620 °C; error −0.221 °C, +0.0038 °C; RMSE 0.159 | 0 bar, 0 bar; error −5.208, +0.590; RMSE 1.373 |

Same cue through every method (hidden-feature RMSE): TS3 — zero fill 0.89, nearest 0.05, correlation 2.85, pseudo-inverse 0.25, error correction 0.23, ridge 0.16. PS4 — zero fill 0.46, nearest 0.04, correlation 2.51, pseudo-inverse 2.12, error correction 2.16, ridge 1.37.
Reading it: in TS3 the maths behaves as designed. In PS4 the cue is unlike every stored pattern; the ridge fits the observed coordinates as hard as it can (huge mixture), extrapolates, and the gate flags it. The measured PS4 of that cycle is exactly zero; the nearest stored pattern happened to be a "PS4 ≈ 0" pattern. Two chosen cases are an illustration, **not evidence**.

---

## 5. Results cheat sheet (all standardized hidden-feature RMSE, one hidden sensor, ordinary split, mean of 5 seeds)

| Method | 1 hidden | 2 hidden | 1 hidden, grouped |
|---|---|---|---|
| mask-aware ridge (ours) | 0.461 | 0.465 | 0.467 |
| nearest stored pattern | 0.505 | 0.506 | 0.531 |
| error correction | 0.534 | 0.558 | 0.558 |
| pseudo-inverse | 0.561 | 0.586 | 0.582 |
| zero fill | 0.976 | 0.976 | 1.047 |
| correlation | 2.248 | 2.037 | 2.352 |

- Ridge beats nearest and pseudo-inverse in all 5 seeds; pseudo-inverse is worse than nearest in all 5 seeds (ordinary); error correction beats pseudo-inverse in 5 of 5.
- Grouped holdout is harder on average, not in every seed (cohort sizes 429, 344, 244, 387, 265).
- Noise: ridge best up to σ = 0.5; at σ = 1 nearest wins (0.534 vs 0.604).
- Patterns q = 3, 6, 9, 15, 24: pseudo-inverse 0.871, 0.569, **0.561**, 0.641, 0.857 (worse with more patterns); ridge and nearest keep improving to q = 15. q = 9 was fixed in `config.json` (3 per pump state), not picked from this descriptive sweep.
- Gate (ridge, ordinary): accepts 82%; RMSE all 0.461, accepted 0.312, flagged 0.851; flags 62% of large errors (38% pass; large error = per-case hidden RMSE above 1, 814 of 30,940 cases, gate alone = runtime ACCEPT on this split); AUROC 0.72; Spearman 0.25. Grouped: 83%; 0.467 / 0.327 / 0.936; the gate alone flags 71% (29% pass), the runtime ACCEPT flags 73% (27% pass).
- Runtime audit (the real `recover()` on every test case; ordinary / grouped): hidden RMSE 0.4614 / 0.4668 = the benchmark. **Separate categories:** gate alone accepts 81.98% / 82.68%; runtime ACCEPT under policy v1 (before the post-hoc pressure floor) 81.86% / 82.14%, under v2 81.33% / 81.26%; negative std 0.67% / 1.38% of cases; non-finite 0% / 0%; pressure below the floor 1.46% / 1.99% of all cases (PS4 only). The check moves 161 (ordinary) and 246 (grouped) cases from ACCEPT to FLAG (hidden RMSE of the moved cases 0.53 / 0.66); accepted RMSE 0.312 → 0.309 / 0.319 → 0.316, flagged 0.849 → 0.842 / 0.933 → 0.892. Exploratory: noticed by examining test outcomes.
- PS4: exactly zero (mean and std) in 1,238 of 2,205 cycles (56%); cooler 3%: 79%, 20%: 90%, 100%: 0%. Accepted ridge error 0.32 when truth is zero (918 cases), 0.91 when not (898); flagged 0.62 / 1.81.
- Timing on this laptop: `recover()` median 0.81 ms; features from raw samples in memory 0.95 ms (the saved demo transcript; a laptop measurement that varies from run to run, earlier runs gave 0.38 / 0.51, 0.54 / 0.64 and 0.57 / 0.83 ms); disk reading not counted. A 60 s statistic exists only after the cycle: **not a response time**.

---

## 6. Design choices, and what went wrong (be honest about these)

| Choice | Reason | Evidence / limit |
|---|---|---|
| associative memory | the course topic; one linear step; inspectable; the stored patterns also feed the gate | compared only with zero fill and nearest pattern; **no other learner was tried**, so we do not say it is the best estimator |
| nine patterns | fixed a priori (3 per pump state, q < p = 28) | sweep is descriptive; ridge/nearest improve to 15 |
| k-means centroids as keys | average out cycle noise | real-cycle keys (nearest 9 real TRAIN cycles) are independent (cond. 22–46) but no better; ridge worse in all 5 seeds |
| B = A | recall the pattern the cue resembles | course formulation |
| ridge + λ from VAL | singular A_OᵀA_O | λ = 0.1 every time |
| copy observed readings | they are measurements | the benchmark's full-reconstruction error is a different quantity |
| gate on observed coordinates, 80% | needs no hidden value | weak ranking; no noise recalibration |

Things that went wrong or turned out different from expectation (say them before the examiner finds them):
1. **Error correction has not converged** at η = 0.5: it stops at the 2000-epoch limit, above the stopping tolerance. We never call it converged; the tables show that iterate.
2. **Dependent keys**: rank 8, plain `pinv` keeps a rounding-level direction; nearest pattern beats the plain pseudo-inverse in every seed.
3. **PS4 is bimodal**, not "unusual": an early description of the demo was wrong. Zero in 56% of cycles, tied to the cooler.
4. **Negative standard deviations** occur (0.67% / 1.38%); we flag, not clamp. **Negative PS4 means** also occur (28% of ordinary PS4 outage cases; 292 of 628 were ACCEPTed). The documentation gives no valid range and no gauge/absolute statement, so we added only an **assumption-based** floor, −1.01325 bar (a gauge sensor at standard atmosphere), post hoc as decision policy v2: it flags 161 of the 292; **131 (ordinary) and 71 (grouped) negative means between −1.013 bar and 0 still receive ACCEPT**. It is not a guaranteed limit and PS4's valid range is not established.
5. **The gate measures familiarity, not accuracy**: 38% of large errors (hidden RMSE above 1; 814 of 30,940 ordinary cases) pass; blind to PS4 state; noise unaware.
6. **The first demo read hidden data too early** (it compared against all raw files before the reveal); rewritten, with `open()`-spying tests.
7. **10-second window pilot: NO-GO.** Pre-specified criterion 4 (invalid-output rate below 3%) failed at 3.55%; the pilot is not in the report or talk (`PILOT_10S_PLAN.md`, `results/pilot10s_verdict.json`). Do not mention it as a result.
8. **Chapter 2 Exercise 3** is our transcription of slides 17–18, **not yet compared with the original PDF** (`project_meta.json`: `course_pdf_exercises_checked` is empty). Do this check before the defense.

---

## 7. What has and has not been tested as a control system

**Tested (offline, software):** the mathematics against hand examples and course exercises; the absence of leakage; the runtime function against the benchmark over every test case; the validity rules; the compute-then-reveal demo (no early read of hidden data); computation time of the module.
**Not tested:** any closed loop; a plant model; actuator commands; real failures (drift, stuck-at, partial outages); detecting or locating a failing sensor; robustness to noise in the raw samples; other machines; deployment; real-time behavior. The supervisory system that would use ACCEPT/FLAG is a proposal. Say it plainly.

---

## 8. Likely oral questions (short, accurate answers)

**Q1. Why memory networks?**
It is the course topic (Chapter 2), recall is one linear step so every number is inspectable by hand, and the stored patterns double as the reference for the gate. We did not compare with other learners, so we do not claim it is the best estimator; we claim it is explainable and that the mask-aware version beats the simple baselines on this data.

**Q2. Why nine patterns?**
Three pump-leakage states × three clusters each, fixed in `config.json` before the sweeps. It keeps q below p = 28 and the memory small enough to inspect. The q sweep is descriptive: pseudo-inverse is best at 9 (0.561) and degrades at 15 (0.641) and 24 (0.857), but the ridge and nearest pattern keep improving to 15, so nine is not "optimal" for every method.

**Q3. Why standardize?**
Features have different units and scales (EPS1 mean ≈ 2495 W, PS5 std ≈ 0.02 bar). Without scaling, distances and the ridge fit would be dominated by large-number sensors and errors could not be pooled. The scaler uses TRAIN statistics only; "0" after scaling is the training mean.

**Q4. What is cross-talk?**
In the correlation memory M = B Aᵀ, recalling key a_j also returns the other responses weighted by their similarity to a_j: v_j = Σ_{k≠j} b_k (a_kᵀ a_j). It vanishes for orthogonal keys. Our keys have mean abs cosine 0.47, so cross-talk is large (stored-key recall error 8.7) and the correlation memory is worse than filling in the training mean (2.248 vs 0.976). Exercise 3: the error vector b₃′ − b₃ is the *sum* of a cross-talk vector (M a₃ − b₃, norm 0.258, present with no noise) and a noise vector (M(a₃′ − a₃), norm 0.034). Norms of vectors do not add: 0.2581 + 0.0344 = 0.2925 is more than the total norm 0.2883 (shown with four decimals because 0.258 + 0.034 = 0.292 would otherwise read as a different sum). The cross-talk vector dominates, and the noise itself is enlarged only 1.27 times, not tenfold.

**Q5. Why can the pseudo-inverse struggle with a masked cue?**
A fixed matrix needs a number at every input. We feed 0 (the training mean) for the missing coordinates, which it cannot distinguish from a real 0. The projector A A⁺ then tries to explain the *whole* vector including the invented zeros: it pulls the hidden estimate toward 0 and alters the observed coordinates. It has no notion of "missing". Note what this is not: M = A A⁺ recalls every stored key exactly, even though ours are dependent (A A⁺ A = A); the masked test supplies a zero-filled cue, which is not a stored key, so the 0.561 error does not show a failure to recall stored keys. In addition our keys are dependent, so the computed pinv keeps a rounding-level direction.

**Q6. Why ridge, and why λ?**
The ridge solves for the mixture of stored patterns using only the observed coordinates, so the mask is respected. A_OᵀA_O is singular (nine dependent patterns), so a penalty λ‖c‖² is needed for a unique, stable solution: (A_OᵀA_O + λI)c = A_Oᵀz_O. λ is chosen on validation cycles from {1e-4,…,10}; 0.1 won in all ten setups. Too small: big mixtures that extrapolate; too large: estimates shrink toward the mean.

**Q7. How is the threshold set?**
For every validation cycle and every single-sensor outage, compute the gate score (RMS distance over observed coordinates to the nearest stored pattern). τ is the 80% quantile of those scores (seed 0: 6,160 scores, τ = 0.464). Then τ is frozen. We verified that it does not change if test cycles, or the hidden values of validation cycles, are replaced by random numbers.

**Q8. Can the gate be wrong?**
Yes. A *large error* is a (test cycle, one hidden sensor) case, all 14 sensors in turn, no noise, whose hidden-feature RMSE over the two hidden coordinates exceeds 1 standardized unit. On the ordinary split there are 814 of them among 30,940 cases (2.6%, five seeds pooled); the gate flags 62% (mean of the per-seed shares; pooled 63%), so 38% pass (mean across five seeds; pooled, 303 of the 814 pass, 37.2%). That is the gate alone on the ridge estimate; the runtime ACCEPT gives the same share on the ordinary split. Grouped split: gate alone 29% pass, runtime ACCEPT 27%. Accepted cases still contain 1.2% large errors and have mean error 0.31; the rank correlation of score and error is 0.25. The gate measures familiarity, not guaranteed accuracy. It flags unfamiliar cues, not wrong estimates. It is also uncalibrated for noise and is not a fault detector.

**Q9. What happens with PS4?**
PS4 reads exactly zero in 56% of cycles (mean and std together), tied to the cooler condition, so a PS4 outage is a choice between two very different values and nine patterns are a poor guide. Accepted ridge error is 0.32 when the truth is zero but 0.91 when it is not. In demo cycle 0 the cue is unlike every pattern (s = 3.98 vs τ = 0.46), the ridge extrapolates to −5.2 bar (a negative pressure; measured 0) and the gate flags it. For PS4 the ridge returns a negative mean in 628 of 2,210 ordinary-split outage cases (28%), 292 of them ACCEPTed (runtime, before the post-hoc check), and in 583 of 1,669 grouped cases (317 ACCEPTed); no other sensor ever does (`results/negative_mean_diagnostic.json`, `src/negative_mean_check.py`). The documentation gives no valid range and does not say whether PS4 is gauge or absolute, so we did not assume that every negative value is impossible. We added only an assumption-based screen, `PRESSURE_FLOOR_BAR` = −1.01325 bar (a gauge sensor at standard atmosphere), as decision policy v2, post hoc (noticed in test outcomes, evaluated on the same cohorts: exploratory). It flags 161 / 246 of the accepted cases (those below the floor); **131 / 71 between the floor and 0 still receive ACCEPT**. An ACCEPT does not mean a plausible pressure.

**Q10. What happens with a negative standard deviation?**
The ridge has no physical constraint, so it can return one. `recover()` adds a FLAG reason, reports the value as computed, and never clamps it. It happens in 0.67% (ordinary) / 1.38% (grouped) of runtime cases; the gate alone would have accepted 0.13% / 0.54% of all cases that are invalid, which only the validity rule catches. A negative pressure *mean* below −1.01325 bar is now also flagged, with its own reason (see Q9 and Q36); non-finite estimates (0%) are a separate category.

**Q11. What has and has not been tested as a control system?**
Tested: offline recovery on simulated outages, runtime function vs benchmark, validity rules, demo without early truth access, computation time. Not tested: closed loop, plant model, actuators, real failures, fault detection, real-time response. The supervisory system is a proposal.

**Q12. Why is the correlation memory worse than zero fill?**
Cross-talk. With non-orthogonal keys the recall adds other patterns' responses; for the 9 keys the added error exceeds the error of simply predicting the training mean.

**Q13. The pseudo-inverse recalls stored keys exactly. Why is it not exact on test cycles?**
Exact recall is for stored keys. A test cycle is not in the span of nine patterns, and a missing coordinate has to be guessed from the projection of a zero-filled cue. The projection removes whatever lies outside the span, including genuine variation.

**Q14. Why is the nearest stored pattern better than the pseudo-inverse, and why does the ridge beat both?**
The nearest pattern uses only the observed coordinates to choose a pattern, so it respects the mask but gives a piecewise-constant answer. The pseudo-inverse mixes patterns but is corrupted by the zero fill. The ridge mixes patterns *and* respects the mask: 0.461 vs 0.505 vs 0.561, in all 5 seeds. This is for this mask, metric and data only; at noise σ = 1 the nearest pattern wins.

**Q15. Why an error-correction memory if the pseudo-inverse exists? Why does it not converge?**
It is the chapter's iterative rule (no matrix inversion; each step multiplies a pair's residual by 1 − η‖a‖²). With η = 0.5 it has *not converged*: it stops at the 2000-epoch limit with training error 3.8e-4, above the 1e-10 tolerance, so our tables use the iterate after 2000 epochs; the reason is that the weakest directions of the nearly dependent keys converge slowly; η = 1 needs 1,960 epochs to reach the tolerance. The bound 0 < η‖a‖² < 2: at 2 the residual flips sign without shrinking, above 2 it grows (not 'diverges' exactly at 2). It ends slightly better than plain pinv because it does not create the rounding-level direction.

**Q16. What is the rank of A and does dependence break the method?**
Numerical rank 8 of 9: the TRAIN-centred data make the weighted sum of centroids zero. It breaks the Gram formula (AᵀA)⁻¹Aᵀ, which is why we use SVD-based pinv, and it makes A_OᵀA_O singular, which the ridge penalty handles. It does not break the gate.

**Q17. How do you know there is no leakage?**
Splits come first; scaler and k-means use TRAIN only; λ and τ use VAL only; tests check each of these (`tests/test_pipeline.py`, `tests/test_recovery.py`), the model does not change when test cycles are altered, `recover()` has no truth parameter, and the demo opens the hidden raw file only inside `reveal()`.

**Q18. Why B = A (auto-association)?**
We want to recover coordinates of the *same* pattern the cue resembles, so the response is the key itself. With B = A, M = A A⁺ is a projector and the ridge reads hidden coordinates of the same mixture.

**Q19. Why hide both mean and std?**
A silent sensor produces no samples, so neither statistic exists. Hiding only one would leak the other.

**Q20. What is tuned where?**
Nothing on TEST. TRAIN: scaler and nine patterns. VAL: λ and τ (and, for the ablation, the truncation rank). Settings fixed beforehand in `config.json`: q = 9, η = 0.5, noise levels, grids, 80% target.

**Q21. Are five seeds significant?**
No. They show whether a sign is consistent. Seeds share test cycles, sweeps reuse the same test cohorts, and the PS4 example was chosen from test results; we call those analyses descriptive.

**Q22. How do you compare different sensors?**
Standardized units, using the TRAIN mean and std of each feature. The demo and report also give physical errors (bar, °C) for single cases.

**Q23. What does ACCEPT mean? Can a supervisor trust it?**
It means: the observed cue resembles a stored pattern, the estimate is finite, the std is non-negative, and at most two sensors are missing. It does **not** mean the estimate is correct: accepted ridge cases have RMSE 0.31 and 1.2% of accepted cases still have a large error.

**Q24. Is the gate a fault detector? Can it detect that a sensor failed?**
No. The missing sensor is an input. The gate flags an observed cue that is unlike the stored patterns; this could be an unusual machine state, noise, or a different failure, and it cannot tell which.

**Q25. Is it real-time? What are the latencies?**
No claim. The features need the complete 60 s cycle, so a proposal exists at the earliest at the end of the cycle. The call takes a median 0.81 ms and the feature computation 0.95 ms (disk reading excluded) on our laptop: computation time, not response time.

**Q26. What if two sensors are missing? Three?**
Two were validated (RMSE 0.465 ordinary); the gate threshold is still the single-sensor one. Three or more returns FLAG with the reason "only 1–2 were validated".

**Q27. What is the grouped split for?**
A stress test: whole operating conditions are held out, so test cycles have a condition never seen in training. Average errors are larger, not in every seed, and the method order is kept on average.

**Q28. Why the 80% quantile? What about 90%?**
It is a policy: the share of cases we accept to reject. The risk–coverage curve is flat between about 30% and 90% (accepted RMSE 0.30–0.33), so the exact value is not critical on average; 100% gives 0.461. We did not optimise it.

**Q29. What problems did you find in your own work?**
Unfinished error correction, dependent keys, PS4's two states, negative standard deviations, a gate that misses 38% of large errors, a demo that originally read hidden data too early (fixed and tested), and a no-go 10-second pilot we did not report. Chapter 2 Exercise 3 still has to be compared with the original PDF.

**Q30. What is yours and what is from the course?**
Course: correlation, pseudo-inverse and error-correction memories, cross-talk, Exercises 1 and 3. Ours: the mask-aware ridge, the observed-cue gate and its calibration, the validity rules, the runtime function, the leakage-safe protocol, the demo. The individual split between the two authors is for you to state truthfully (not filled in `project_meta.json`).

**Q31. Why centroids and not real cycles as keys?**
Centroids average cycle noise and cover each pump state. We also tried the nearest nine real TRAIN cycles: independent keys (condition 22–46) but the pseudo-inverse is unchanged and the ridge is worse in all 5 ordinary seeds, so we kept centroids.

**Q32. Why unit-length keys?**
Chapter 2 assumes them: with ‖a‖ = 1 the cross-talk formula is clean and the error-correction condition is 0 < η < 2. It also makes all stored patterns weigh equally in the ridge fit.

**Q33. What would you need for a real deployment?**
Real failure data (drift, stuck-at, partial outages); a way to detect which sensor failed; shorter-window features; a plant model and a closed-loop evaluation; recalibration of the gate under noise; physical-range checks on means; and a decision on what the supervisor does with a FLAG.

**Q34. Why population std (ddof = 0)?**
It describes the 60 s window itself, not an estimate of a larger population, and matches NumPy's default used consistently for features and scaler.

**Q35. How do you guarantee "compute first, reveal second" in the demo?**
Structure and tests: `propose()` returns a `Proposal` with no field for measured values; `reveal()` needs a proposal issued by the same session; the hidden sensor's raw file is opened only in `reveal()`; tests spy on file opening and corrupt the hidden raw file to prove the proposal does not change.

**Q36. Is a negative PS4 estimate physically impossible? What did you add, and why only that?**
Not necessarily, and we cannot say. The documentation says only “Pressure, bar”: no range, no gauge or absolute convention, no explanation of PS4’s exact zeros (56% of cycles). In the raw data no sample of any sensor is negative and no training set has a negative PS4 mean, but that describes this data. A gauge sensor can read negative down to minus the local ambient pressure; an absolute sensor cannot go below 0. Because we noticed the problem in test outcomes, we added, as decision policy v2, one explicitly **assumption-based, post-hoc, exploratory** screen: `recover()` FLAGs a pressure mean below −1.01325 bar, with a reason that states the assumption, and never clamps. It does not exclude −1.013 to 0 bar (131 ordinary and 71 grouped negative PS4 means still receive ACCEPT), it does not range-check any other sensor, and it is not a guaranteed limit.

**Q37. How would you establish a valid range before using this module with a real control system?**
Not from our test data. Get the sensor datasheet and the rig’s P&ID: measuring range, units, gauge or absolute reference, output scaling and what the transmitter outputs when it is under-range, disconnected or faulty (a hard 0 is a typical fault or floor value). Ask the data owners what PS4’s exact zeros mean. Write per-sensor limits (and, if needed, per-operating-state limits) into a reviewed configuration, validate them on commissioning data not used for training or for noticing the problem, treat the zero state as a separate sensor state, and re-run the audit with the limits fixed in advance. Until then the module stays a supervisory proposal.

**Q38. Why did you choose −1.01325 bar, and can you guarantee this threshold is valid for PS4?**
No, we cannot guarantee it. −1.01325 bar is one standard atmosphere: if PS4 is a gauge sensor at standard atmosphere, a perfect vacuum would read exactly that, so an estimate below it would need a vacuum deeper than the air around the rig. But the documentation only says “Pressure, bar”: it does not say whether PS4 is gauge or absolute, a gauge sensor references the local atmosphere, which varies by a few percent, and if the sensor is absolute the true floor is 0. We added the rule after seeing negative PS4 estimates in the test outcomes, so it is post hoc and exploratory, and we label it as an assumption-based screen, not a physical limit. It moves 161 (ordinary) and 246 (grouped) PS4 cases from ACCEPT to FLAG, and 131 and 71 negative means between −1.013 bar and 0 still receive ACCEPT. Before a real controller used this module, the valid range would have to come from the sensor datasheet and the rig’s documentation (Q37).

**Q39. What do model_id and the decision policy each identify, and why two names?**
model_id is a hash of the stored model parameters only: scaler, nine patterns, λ and the gate threshold. The decision policy (`validity-v1` or `validity-v2+assumed-pressure-floor`) names the rules that turn the estimate into ACCEPT or FLAG. The same fitted memory and threshold can therefore give different decisions under v1 and v2, and every result, audit row and demo transcript says which policy decided. The saved audit contains both policies’ decisions for each case, computed by real `recover()` calls.

**Q40. Did you also train a neural memory for the missing sensor, and did it beat the ridge?**
Yes, as an exploratory comparison (`src/masked_learning.py::train_error_correction`, `src/masked_learning_experiment.py`). For each one-sensor mask we trained a 2 × 26 weight matrix W from zero with the Chapter 2 error-correction rule on the observed-to-hidden parts of the nine stored patterns, u_k = a_k[O] → v_k = a_k[H] (this is A_O → A_H, not B = A), and recalled ẑ_H = W z_O. The learning rate (0.1, 0.5, 1) and the stopping epoch (a fixed grid up to 2000) were chosen on validation cycles only, one choice per seed and split, on the same cues that the ridge λ uses. Result, one hidden sensor, mean of five seeds: 0.465 against 0.461 for the ridge on the ordinary split (better in 1 of 5 seeds) and 0.474 against 0.467 on the grouped split (0 of 5); the seed spread is about 0.1, so the trained readout is close and the ridge slightly better, not a win for either. Trained to convergence it is worse (0.577), so the stopping epoch is the regulariser. The test cohorts were already used by earlier experiments, so this is exploratory; two-sensor masks were not tried. We kept the ridge.

**Q41. Why is the ridge not simply the learned network?**
It is the same linear readout in closed form: W_ridge = A_H (A_OᵀA_O + λI)⁻¹A_Oᵀ is the exact minimizer of ‖A_H − W A_O‖² + λ‖W‖², so training with that penalty to convergence returns it (`test_penalized_training_converges_to_the_ridge_readout_so_the_two_routes_are_one_model`), unpenalized error correction from zero converges to the λ → 0 limit A_H A_O⁺, and stopping early acts like λ. The live code (`recovery.py::recover`) solves the ridge per cue from the stored keys; it does not run an LMS-trained network, and we do not claim it does. The two routes meet only in that limit: the validation-selected, early-stopped weights we store are NOT numerically identical to the ridge (they give slightly different estimates, 0.465 against 0.461), so say “close”, never “the same”. An accuracy gain was not expected and none was found.

---

## 9. The 11-slide speaking route (10:00 planned, under 12:00)

The main deck is `slides/presentation ai based.pptx` (11 slides, navy theme, built by `slides/build_slides.py`; the earlier light version is `slides/presentation.pptx`, built by `slides/build_slides_light.py`). The slides carry only what can be explained aloud; derivations, qualifications, the demo command and the fallback file names are in the speaker notes and in this guide; the technical backup is a separate file, `slides/presentation_backup.pptx` (12 slides: ridge derivation, gate numbers, PS4 and the assumed pressure floor, Exercise 3, sweeps, numerical rank, grouped split, real-cycle keys, limits, reproducibility, data overview). The notes of each main slide carry the same times and speakers as the table below (checked by `tests/test_defense_guide.py`). Loutchiana presents slides 1–6 and Charbel presents slides 7–11, including the live demo. Planned content is 10:00; the remaining time to 12:00 is for transitions and one question. Do not plan to fill it.

| Time | Slide | Speaker | Say | Must be able to explain |
|---|---|---|---|---|
| 0:00–0:20 | 1 Title: Memory Neural Networks for Missing Sensor Recovery in Hydraulic Control Systems | Loutchiana | one sentence of purpose | scope: simulated outage, known sensor, supervisory proposal |
| 0:20–1:00 | 2 A sensor reading is unavailable | Loutchiana | the missing sensor is known; a control workflow needs a trustworthy value or a warning | why the sensor is an input (we do not detect failures) |
| 1:00–1:50 | 3 Our solution | Loutchiana | idea before equations: working sensors → associative memory → proposed value + ACCEPT/FLAG → supervisor; the slide says only that a fixed memory expects a complete input and mask-aware recall uses the working sensors | Chapter 2 link (notes only): a fixed associative-memory matrix M (Chapter 2 does treat partial and noisy cues); a zero-filled missing sensor can look like a real zero, and our mask-aware recall uses only the observed sensors |
| 1:50–3:00 | 4 How the recovery module works | Loutchiana | an editable diagram, three rows: stored before use (nine patterns, trained-memory weights, fixed scale and decision settings); one known outage (working sensors + mask, mask-aware ridge proposal, ACCEPT / FLAG) with a small blue comparison branch (no decision of its own); offline reveal after the decision. Scaler, λ and τ are in the notes, not on the slide | **T1** what is fitted on which split; why nothing hidden is used at run time |
| 3:00–4:00 | 5 Memory neural networks: three learning rules | Loutchiana | three memories: how each learns and recalls, and its issue | **T2** cross-talk and the general hand example, B ≠ A, (1, 0.6); the η bound (flip at 2, growth above); η = 0.5 not converged after 2000 epochs |
| 4:00–5:10 | 6 Reading the memory when a sensor is missing | Loutchiana | one observed cue feeds two cards: mask-aware ridge (live, carries ACCEPT / FLAG) and trained neural memory (tested, no gate); neither sees the missing value | **T3** the equation c = (A_OᵀA_O + λI)⁻¹A_Oᵀz_O, ẑ_H = A_H c; what λ does; why hidden values never enter |
| 5:10–6:00 | 7 Decision logic | Charbel | score s, τ from 6,160 validation scores, then the validity policy | **T4** calibration without hidden values; s measures familiarity, not accuracy; policy v2 and the assumed floor; model_id versus policy |
| 6:00–6:40 | 8 Simulation protocol | Charbel | real measurements, simulated outage, split before fitting, same cue for all methods | leakage rules; what five seeds do and do not show |
| 6:40–8:15 | 9 Live demo | Charbel | TS3: proposal, decision, Enter, reveal | read every number on screen (Section 4 of this guide) |
| 8:15–9:25 | 10 Evidence, and a failure on purpose | Charbel | main comparison and grouped check; PS4 FLAG; one limitation | 814 of 30,940 cases had a large error; about 38% of large-error cases pass the gate (the slide shows only 'About 38%'; the exact denominator and the mean across five seeds are in the notes), and separately 303 of those 814 pass, 37.2% pooled; 131 / 71 negative PS4 means still ACCEPT; PS4 two-state sensor |
| 9:25–10:00 | 11 Conclusion | Charbel | built, worked, how a future control system could use it | what is not done (failed-sensor detection, valid ranges, closed loop) |

Time per speaker: Loutchiana 5 min 10 s (slides 1–6), Charbel 4 min 50 s (slides 7–11, including the 1 min 35 s live demo, which he runs).

### Technical center: slides 4–7 (what each partner must be able to say aloud)
**T1 Architecture (Loutchiana).** Slide 4 draws four visibly different stored items (all in `RecoveryModel`): the nine stored patterns (P, unit keys A; k-means, 3 per pump state, training cycles; cyan), the ridge and decision settings (λ = 0.1, gate τ = 0.464, validity policy; validation; white outline), the scaler μ, σ of the 28 features (1,323 training cycles; grey) and the validation-selected trained readout weights (`RecoveryModel.learned`: W, 2 × 26 per sensor, learned on the stored TRAIN pairs, η and stopping epoch from validation; dashed blue). Available at run time for one 60 s cycle: the 28 features, the mask (known missing sensor: two NaN), the standardization: ONE observed cue. The cue feeds the live ridge path (reconstruct, decide, proposal with ACCEPT / FLAG: `recover()`) and, as a comparison branch with no gate of its own, the trained readout (`learned_estimate()`). Evaluation only: the outage is simulated, the measured value is revealed afterwards and scores both. Q3, Q17, Q20.
**T2 Memories (Loutchiana).** Correlation M = B Aᵀ: cross-talk vⱼ = Σ b_k (a_kᵀ aⱼ); general hand example (B ≠ A) a₁ = (1,0,0), a₂ = (0.6,0.8,0) → b₁ = (1,0), b₂ = (0,1) recalls (1, 0.6); the same keys with B = A recall (1.36, 0.48, 0) = a₁ + 0.6 a₂ by correlation and (1, 0, 0) by the pseudo-inverse. Pseudo-inverse M = B A⁺: for B = A a projector with A A⁺ A = A, so stored keys are recalled exactly at any rank, dependent or not (independence matters only for arbitrary B); ours are dependent (rank 8 of 9), which only rules out the Gram formula and makes A_OᵀA_O singular; the 0.561 is the error on a zero-filled cue, which is not a stored key. Error correction: residual × (1 − η‖a‖²); η = 0.5 not converged, η = 1 converges. Which uses B = A: the three FULL-PATTERN baselines (correlation, pseudo-inverse, error correction); the newly trained masked readout learns A_O → A_H with the same error-correction rule (slide 6), which is not B = A. Q4, Q5, Q12, Q15, Q16.
**T3 Reconstruction (Loutchiana).** A fixed M must be fed 0 at the hidden coordinates and cannot tell it from a real 0. Mask-aware ridge: c = (A_OᵀA_O + λI)⁻¹A_Oᵀz_O, ẑ_H = A_H c; derivation (gradient = 0) is backup slide B1. Worked cue: TS3, ‖c‖ = 2.44, estimate 39.01 °C. Slide 6 shows the trained path beside it: stored TRAIN pairs → validation-selected error-correction weights W_{H,O} → the same observed cue z_O → estimate W_{H,O} z_O (no gate). The trained readout learned the stored associations and was close on held-out cues; ridge remained live (slide 10, Q40, Q41); the early-stopped weights are not numerically identical to the ridge. Q6, Q13, Q14.
**T4 Decision (Charbel).** s = RMS distance of observed readings to the nearest stored pattern; τ = 80% quantile of 6,160 validation scores; frozen; no hidden value, no test cycle. ACCEPT only if s ≤ τ and policy v2 passes (finite, std ≥ 0, ≤ 2 missing, assumed pressure floor). Familiarity, not accuracy. Q7, Q8, Q23, Q28, Q36–Q39.
Each of you must also be able to answer the other's technical questions; swap roles once in rehearsal.

### Optional expansions (only if you are ahead)
1. Slide 6: show the same cue for PS4: ‖c‖ = 16.4, estimate −5.2 bar (flagged) — **Loutchiana**.
2. Slide 7: mention that τ does not change when test cycles or hidden validation values are replaced by random numbers (`results/gate_calibration.json`) — **Charbel**.
3. Slide 9: run `--preset ps4_failure` as the second live case — **Charbel**.

### If you are behind
Drop the expansions; on slide 10 read only the ridge number and the PS4 FLAG; never cut the limitation card or the scope sentence on slide 2 and 11.

### Two-partner timed rehearsal (copy these)
1. On the presentation laptop, in the project folder, open `slides/presentation ai based.pptx` in slideshow mode and a terminal in the same folder; keep `slides/presentation_backup.pptx` closed but ready.
2. One partner starts a timer at 0:00 and calls the checkpoints in the first column; the other follows the deck. Stop and note every checkpoint missed by more than 10 seconds.
3. At slide 9 run for real, with the keyboard: `python demo/live_demo.py --pause --preset typical_accepted`; before Enter the screen shows two proposals, the ridge (live, with ACCEPT / FLAG) and the trained neural memory (tested candidate, no decision): read both aloud and say which one decides (the slide shows no measured value); press Enter yourselves, then read the measured value, each method's error and the section marked TESTED COMPARISON. Slide 8's eight-cell replay is `python demo/live_demo.py --replay --save` (7 ACCEPT, 1 FLAG: a demo trace, not an acceptance rate).
4. After the run each partner answers five blind questions from Section 8 for the other's rehearsal list, without notes.
5. Repeat until the whole talk is within 10:30 and no checkpoint is missed.

---

## 10. Commands to verify everything yourself

```
python -m pytest tests -q                     # all tests
python src/recovery_audit.py                  # runtime path vs benchmark (about 1 min)
python src/gate_calibration.py                # threshold calibration record and no-leakage checks
python report/walkthrough.py                  # the TS3 and PS4 traces of Section 4
python demo/live_demo.py --pause --preset typical_accepted
python demo/live_demo.py --pause --preset ps4_failure
python demo/live_demo.py --replay --save        # offline replay of eight held-out cycles (results/live_demo_replay.txt)
python src/masked_learning_experiment.py        # the exploratory five-seed comparison (about 3 minutes)
python report/build_report.py                 # rebuild the report (prints NOT FINAL while placeholders remain)
python slides/navy_figures.py                # the navy slide diagrams and charts
python slides/build_slides.py                 # the 11-slide main talk
python slides/build_backup.py                 # the technical backup deck
```

## 11. Open items before you present (only you can do these)
- fill `project_meta.json`: individual contributions and the submission date (the report shows visible placeholders until then; there is no AI-statement placeholder, the statement is optional; the cover slide no longer shows a date box);
- compare Chapter 2 Exercise 3 (slides 17–18) with the original PDF, then set `course_pdf_exercises_checked` to true;
- confirm the professor's page and time limits (we assumed at most 8 pages and 15 minutes);
- one real-keyboard rehearsal of `--pause`.
