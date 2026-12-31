# Memory Neural Networks for Missing Sensor Recovery in Hydraulic Control Systems

Neural network project (linear associative memories). One question: **can stored hydraulic sensor patterns recover a known missing sensor on held-out
measured cycles, and can the same memory flag an unfamiliar cue before it offers its estimate to a proposed supervisory system?** We implement the correlation memory, the pseudo-inverse memory and
the iterative error-correction rule from scratch in NumPy and test them on a measured hydraulic test rig (UCI "Condition monitoring of hydraulic systems", 2,205 laboratory cycles).

**The missing and noisy readings are simulated** on clean held-out cycles; the dataset has no naturally missing values and no controller commands. This is an offline evaluation of one module,
not a tested real-time controller and not a claim about deployed reliability. An accepted estimate is not certified control feedback.

## Current project status

Code, results, report and slides are regenerated from one source tree (Python 3.12.10, NumPy 2.4.6, pandas 2.3.3, scikit-learn 1.7.2, Matplotlib 3.10.0; the exact environment is in
[requirements-tested.txt](requirements-tested.txt)). The headline benchmark table reproduces the earlier saved run exactly (`summary.csv`, 222 rows, maximum difference 0.0).

## What is here

| Path | Contents |
| --- | --- |
| `src/memory.py` | the memories: `M_corr = B Aᵀ`, `M_pinv = B A⁺`, error correction `M ← M + η (b_k − M a_k) a_kᵀ` (refuses `η‖a‖² ≥ 2`), Gram-Schmidt, and two extensions labelled as ours: the mask-aware ridge and the truncated pseudo-inverse (`rank=`) |
| `src/selective.py` | **our accept/flag gate** (distance of the observed cue to its nearest stored pattern, threshold from validation cycles) and its metrics |
| `src/verify.py` | the method checks: hand example, worked examples of the classical memories (with the error split into cross-talk and noise effect), update rule, convergence, Gram-Schmidt |
| `src/data.py`, `src/prepare.py` | feature extraction, leakage-safe splits, scaler, stored signatures (centroids, or nearest real training cycles), simulated faults |
| `src/evaluate.py`, `src/figures.py` | experiments and figures |
| `config.json` | the fixed experiment configuration (a documented protocol, not a pre-registration; see its `protocol_note`) |
| `project_meta.json` | Author names and submission date |
| `run_all.py` | one command that regenerates every number and figure |
| `src/recovery.py` | **runtime recovery API**: `recover(model, x_physical, missing)` returns the ridge estimate in physical units (mean and std), the repaired vector (observed readings copied through), ACCEPT/FLAG, score, threshold and model identity; bad inputs raise or FLAG, never a silent ACCEPT |
| `src/masked_learning.py`, `src/masked_learning_experiment.py`, `results/masked_learning_*.csv` | **tested comparison**: the error-correction rule learns a 2 × 26 observed → hidden readout per one-sensor mask from the stored TRAIN keys (learning rate and stopping epoch chosen on validation cycles); `recovery.py::learned_estimate` applies the stored weights to the same masked cue, and the demo shows that estimate before the reveal beside the ridge, labelled a tested candidate with no ACCEPT/FLAG decision; the five-seed comparison is exploratory (reused test cohorts). **Ridge stays the live estimator**; `recover()` and its ACCEPT/FLAG decision do not use the readouts |
| `src/recovery_audit.py` | runs the real `recover()` over every test cycle and sensor; writes `results/recovery_audit.csv` with the invalid-output rate next to the saved benchmark |
| `demo/live_demo.py` | **live demo**: choose a held-out cycle and one or two missing sensors, see the proposal and decision, then reveal the withheld measurements and the classical-memory comparison (offline, from `results/live_demo_bundle.npz`) |
| `demo/offline_demo.py` | static fallback: prints the saved values of one held-out case (no data, no training, no internet) |
| `tests/` | the test suite (mathematics, no leakage, identical validation cues, gate score and threshold, real-cycle keys, fair corruption, reproducibility) |
| `results/` | `results.json`, `summary.csv`, `paired.csv`, `raw_records.csv`, `svd_cutoff.csv`, `gate_*.csv`, `key_choice_main.csv`, `demo_case.json`, `demo_transcript_*.txt`, `figures/` (generated) |
| `report/walkthrough.py`, `src/gate_calibration.py` | the step-by-step trace of one cycle (asserted equal to `recover()`), and the gate-threshold calibration record with its no-leakage checks (`results/gate_calibration.json`) |
| `src/negative_mean_check.py` | **post-hoc, exploratory** diagnostic of negative estimated MEANS (PS4 only), under decision policy `validity-v1` (before) and `validity-v2+assumed-pressure-floor` (after), by band; writes `results/negative_mean_diagnostic.json`. The v2 floor, −1.01325 bar, is an **assumption** (a gauge sensor at standard atmosphere), not a guaranteed limit: the dataset does not say whether PS4 is gauge or absolute, and estimates between the floor and 0 still receive ACCEPT (131 ordinary, 71 grouped). `model_id` identifies the stored model only; `RecoveryResult.policy` names the decision rules |
| `src/ps4_zero_state.py` | why PS4 is the hardest sensor: it reads exactly zero (mean and std) in 56% of cycles, tied to the cooler condition; writes `results/ps4_zero_state.json` |
| `report/build_report.py`, [Word report](report/report.docx), [IEEE PDF](report/report.pdf) | **the submission report**: two-column IEEE-style, eight-page limit (currently 7 pages): architecture figure, the dataset, construction and error-correction learning of the memory (with the learning curves and a table of what is fitted and chosen on which data), a new outage, a measured TS3 / PS4 example with both estimates and errors, the five-seed comparison of all methods, the error of each of the 14 sensors, sensitivity to design choices, the accept/flag decision with its risk-versus-coverage curve, a discussion of the trained W against ridge, and a related-approaches section. Numbers come from `results/` via `report/claims.py`, `report/livenums.py` and the saved bundle; figures from `report/ieee_figures.py`. Export the PDF from the DOCX with Word |
| `slides/build_slides.py`, [main presentation](slides/presentation%20ai%20based.pptx), `slides/navy_figures.py`, `slides/navykit.py` | **the main talk (navy theme)**: 11 slides in a fixed order (title, problem, solution, architecture, classical memories, mask-aware reconstruction, decision logic, simulation protocol, live demo, evidence and failure, conclusion), planned 10:00 inside a 12:00 limit; slides 4–7 are the technical center; speaker notes carry timings and an A/B split. The earlier light version is `slides/build_slides_light.py` → `slides/presentation.pptx` (with `slide_figures.py`, `slidekit.py`) |
| `slides/build_backup.py`, `slides/presentation_backup.pptx` | the **technical backup** as a separate deck (ridge derivation, gate numbers, PS4 and the assumed pressure floor, worked examples, sweeps, numerical rank, grouped split, real-cycle keys, limits, reproducibility, data overview) |

## Run it

```
python -m venv .venv && .venv/Scripts/activate        # or: source .venv/bin/activate
pip install -r requirements-tested.txt                 # exact tested environment (requirements.txt gives lower bounds only)
# 1. get the data (76.6 MB) into its own folder; it is untrusted downloaded data, so it is kept apart from the code
mkdir -p data/raw
curl -L -o data/raw/hydraulic_systems.zip "https://archive.ics.uci.edu/static/public/447/condition+monitoring+of+hydraulic+systems.zip"
python -I -c "import zipfile; zipfile.ZipFile('data/raw/hydraulic_systems.zip').extractall('data/raw/extracted')"
# 2. per-cycle features (about 10 seconds)
python -I src/prepare.py --raw data/raw/extracted --out data/processed/features.npz
# 3. verification, experiments (5 seeds, gate and key-choice comparison; about 2 minutes) and figures
python -I run_all.py
# 4. report, slides, tests, demo
python -I report/build_report.py
python -I slides/build_slides.py
python -m pytest tests -q
python -I demo/offline_demo.py                  # static fallback
python demo/live_demo.py                        # live recovery, then reveal (needs numpy; plain python, because -I ignores user-site packages)
python demo/live_demo.py --replay --save        # offline replay of eight held-out cycles through the same recover() path (results/live_demo_replay.txt)
python src/masked_learning_experiment.py        # the exploratory five-seed comparison of the trained readout with the ridge (about 3 minutes)
python src/recovery_audit.py                    # runtime path vs the saved benchmark (about 1 minute)
python src/ps4_zero_state.py                    # the PS4 zero-state analysis (about 1 minute)
python report/ieee_figures.py                   # the report's column-width figures
python report/build_report.py                    # report.docx (then export to PDF and count the pages)
python slides/navy_figures.py                   # navy slide diagrams and charts
python slides/build_slides.py                   # main presentation (11 slides)
python slides/build_backup.py                   # presentation_backup.pptx (technical backup)
```
`-I` runs Python in isolated mode, which ignores user-site packages: install the requirements into the active environment (a virtual environment), not with `pip install --user`. The zip's SHA-256 we used is
`24128aad2ee45eea7e6b63ebbd9992cdf25d0483a2cebefbfc13bc69079af1f2`. Large raw data stays out of Git (`.gitignore`). Generated files that the submission needs and that Git must track:
`results/svd_cutoff.csv`, `results/gate_*.csv`, `results/key_choice_main.csv`, `results/demo_case.json`, `results/demo_transcript_*.txt` and the figures `fig13` to `fig19`.

## Testing

Run `python -m pytest tests -q` (167 tests in 10 files; all pass on this version). What they check:

| Test file | What it verifies |
| --- | --- |
| `tests/test_memory.py`, `tests/test_cutoffs_and_exercise.py` | the mathematics of the memories against hand calculations: correlation cross-talk, pseudo-inverse recall `A A⁺ A = A`, the error-correction update and its convergence range, singular-value cutoffs |
| `tests/test_pipeline.py` | data handling and the experiment protocol: no leakage between TRAIN, VAL and TEST, fair corruption, reproducibility (synthetic stand-in data only) |
| `tests/test_selective.py` | the ACCEPT / FLAG gate: the score uses no hidden value, the threshold uses validation cycles only, identical cues for every method |
| `tests/test_recovery.py` | the run-time `recover()` call: equals the benchmark's mask-aware ridge, observed readings copied through, no access to hidden truth, bad inputs, physical units |
| `tests/test_masked_learning.py`, `tests/test_learned_runtime.py` | the trained observed-to-hidden readout W: its algebra, leakage safety, relation to ridge, storage in the model and use at run time |
| `tests/test_live_demo.py` | the demo computes the proposal before the withheld measurements are read; the real TS3 and PS4 examples run offline |
| `tests/test_documents.py`, `tests/test_navy_deck.py` | the report (two-column, at most eight pages, no leftover markup, numbers match the saved results) and the talk files |

When the report is built, every qualitative claim in its text is also asserted against the saved results; a claim the data do not support stops the build.

## The experiment in one paragraph

Each 60-second cycle becomes 28 features (mean and standard deviation of the 14 physical sensors; the virtual CE, CP, SE channels are excluded). Cycles are split into train, validation and test before
scaling (an ordinary stratified split, plus a stress test that holds out whole operating conditions). The scaler and the q = 9 stored signatures (k-means centroids, 3 per pump state, unit-length columns of
A, with B = A) use training cycles only. On test cycles we hide both the mean and the std of one or two sensors, optionally add noise to the observed features, and compare six methods on exactly the same
corrupted cues: zero fill (training mean), the nearest stored signature, the correlation memory, the pseudo-inverse memory, the error-correction memory, and our mask-aware ridge extension
(λ chosen on validation cycles only). The gate scores every cue by its distance, over the observed features, to the nearest stored pattern and accepts it when that is below a threshold chosen on validation cycles.
A second comparison replaces the nine centroids by the nearest nine real training cycles. Everything is repeated over 5 seeds.

## Honest limits

- Simulated faults on clean cycles; one rig; features are cycle means and standard deviations, not raw signals. No controller, plant model or closed loop is evaluated.
- Within one seed and split type, every sweep (q, similarity, noise, rank, key choice, gate) reuses the same test cohort and the failure case is picked from test outcomes, so those analyses are descriptive or exploratory. Test cohorts differ between seeds (two ordinary splits share 79 to 101 test cycles) and between ordinary and grouped splits. The main settings were not pre-registered; λ, the truncation rank and the gate threshold are chosen on validation cycles only.
- 5 seeds describe consistency of the sign; they are not a significance test or independent evidence.
- The stored centroids are **linearly dependent by construction** (the scaler is fitted on the training cycles and each key is a cluster mean, so Σ nⱼ‖Pⱼ‖Aⱼ = 0 up to the k-means tolerance): numerical rank q − 1. `numpy.linalg.matrix_rank` (cutoff max(p,q)·ε ≈ 6.2e-15) and plain `numpy.linalg.pinv` (default rcond 1e-15) both keep a rounding-level singular value (about 2e-14); our own 1e-10 diagnostic tolerance does not. The report (Section 3.9) analyses this; real-cycle keys remove it (Section 3.11).
- The gate separates accepted from flagged cases on average but ranks individual cases weakly, gives almost no assurance for PS4 (PS4 reads exactly zero in 56% of cycles, 0% at full cooler efficiency; accepted ridge errors are 0.32 when the truth is zero and 0.91 when it is not, see `results/ps4_zero_state.json`), and cannot tell noise from unfamiliarity.
- Numbers that depend on rounding (the computed pseudo-inverse residual, the condition number) change in later digits with the library versions.

## Authors and data credit

Names and the submission date are in [project_meta.json](project_meta.json). The dataset’s measurement paper is Helwig, Pignanelli and Schütze (I2MTC 2015,
doi 10.1109/I2MTC.2015.7151267); the sensor-fault paper listed in its documentation is Helwig and Schütze (SENSOR 2015, D8.1) and is context only.
