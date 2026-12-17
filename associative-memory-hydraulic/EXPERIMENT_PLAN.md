# Plan for the two added experiments (written 16 December 2026, before any of their scores were computed)

This file fixes the design of the accept/flag experiment and of the key-choice comparison **before their numbers exist**. It is a dated, honest record, not a pre-registration:
the ordinary and grouped test cohorts of every seed were already used by the earlier experiments, so everything below is **exploratory** on those reused cohorts. The settings are
also stored in `config.json` (`gate`, `key_ablation`). Nothing below was changed after the first run.

## Question

Can stored hydraulic sensor patterns recover a known missing sensor on held-out measured cycles, and can the same memory flag an unfamiliar cue before it offers its estimate to a
*proposed* supervisory system? Missing sensors are simulated. This is not a tested real-time controller, and an accepted estimate is not certified control feedback.

## Experiment A: accept/flag gate on the existing nine centroid keys

* Same nine stored centroids, same simulated sensor masks (hidden mean and standard deviation of one sensor, or of two), same test cycles and same cues as the main experiment.
* **Score** (needs no hidden value): the root-mean-square distance, over the *observed* features only, between the cue and its nearest stored centroid `P` (the pre-normalization
  signatures used by the nearest-signature baseline). `score = min_j sqrt(mean_{i observed} (x_i - P_ij)^2)`. A large score means the cue is unlike every stored pattern.
* **Threshold**: one number per setup (seed and split type), chosen on **validation cycles only**: the 80th percentile of the score over all validation cycles with one hidden sensor
  (14 masks), no noise (`gate.target_accept_fraction = 0.8`). The same threshold is then applied to every test condition (one and two hidden sensors, ordinary and grouped splits).
  Nothing is searched on the test cycles. 80% is a pre-set coverage target, not an optimum.
* **Reported** (per seed, then mean and standard deviation over the 5 seeds): accepted fraction; hidden-feature RMSE and MAE of accepted and of flagged cases, for every method;
  the 95th percentile of the per-case hidden RMSE among accepted cases; the share of accepted cases whose hidden RMSE exceeds 1.0 (`gate.bad_case_rmse`, one standard deviation);
  the share of all such "bad" cases that the gate flags; the rank correlation and the AUROC between the score and the per-case error. References: accept everything, accept a random
  subset of the same size (200 draws), and an oracle that accepts the cases with the smallest true error (an unreachable bound). A risk-coverage curve over all thresholds is shown.
* **Conditions**: ordinary split and grouped split, one and two hidden sensors, no noise (primary); one hidden sensor with noise 0.5 on the observed features with the *same*
  threshold (secondary stress); every sensor separately (per-sensor exceptions, including PS4); and the single PS4 failure case of the report.
* **Success criterion, stated in advance**: the score is useful only if accepted cases have clearly lower hidden-feature error than flagged cases and than a random subset of the same size,
  in most seeds, in both split types. If it does not, we keep the negative result, say that the gate is not useful on these data, and do not attach a trust label to any estimate.

## Experiment B: nine real training cycles instead of nine centroids (only after A)

* Same splits, scalers, masks, cues, methods, baselines, `eta`, epochs and the validation-only choice of the ridge `lambda`. Only the nine stored keys change.
* **Rule for the real keys** (training cycles only): for each centroid, in column order, take the training cycle of the same pump state that is nearest to it (Euclidean distance in
  the 28 standardized features) and has not already been taken. These nine real cycles replace the centroids as `P`; `A` is `P` with unit-length columns and `B = A`.
* **Compared**: singular-value spectrum, numerical rank (the three cutoffs of the report), condition number, key similarity (mean absolute and signed cosine), cross-talk (error of the
  correlation memory on the stored keys), clean-key recall error of the pseudo-inverse and of error correction, hidden-feature RMSE of every method (paired by seed against the
  centroid keys), and the same accept/flag result of Experiment A with the nearest stored real cycle as the reference. Ordinary and grouped splits, 5 seeds.
* **Question answered, not a hoped-for result**: does choosing real cycles remove the by-construction dependence (numerical rank 8 of 9) and does hidden-feature recovery or the gate follow?
  A null or negative result is reported as such.

## Not done, on purpose

No autoencoder, no classifier, no toy closed-loop controller, no threshold search on test cycles, no claim that an accepted estimate is safe.
