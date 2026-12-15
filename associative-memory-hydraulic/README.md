# Associative Memory for Recovering Missing Hydraulic Sensor Readings

Course project, Neural Networks (linear associative memories, Professor Kanaan's Chapter 2). We implement the correlation memory, the pseudo-inverse memory and the
iterative error-correction rule from scratch in NumPy, and test how key similarity, the number of stored patterns, and missing or noisy readings affect recall on a
measured hydraulic test rig (UCI "Condition monitoring of hydraulic systems", 2,205 laboratory cycles).

**The missing and noisy readings are simulated** on clean held-out cycles; the dataset has no naturally missing values. This is sensor-validation research on one laboratory rig,
not a controller and not a claim about deployed reliability.

## Current project status

The code, report and slides are substantial drafts, but the deliverables need the corrections in [PROJECT_STATUS_AND_NEXT_STEPS.md](PROJECT_STATUS_AND_NEXT_STEPS.md) before submission. The [full course-focused strategy](PROJECT_MASTER_PLAN.md) is the dated original plan; its initial statement that no code exists is historical.

## What is here

| Path | Contents |
| --- | --- |
| `src/memory.py` | the memories: `M_corr = B Aᵀ`, `M_pinv = B A⁺`, error correction `M ← M + η (b_k − M a_k) a_kᵀ`, Gram-Schmidt, and our mask-aware ridge extension (labelled as ours) |
| `src/verify.py` | the course checks: the hand example, the professor's exam exercise (exact fractions), the update rule, convergence, Gram-Schmidt |
| `src/data.py`, `src/prepare.py` | feature extraction (mean and std per sensor per cycle), leakage-safe splits, scaler, stored signatures, simulated faults |
| `src/evaluate.py`, `src/figures.py` | experiments and figures |
| `config.json` | the frozen experiment configuration |
| `run_all.py` | one command that regenerates every number and figure |
| `tests/` | 32 tests (the mathematics, no leakage, fair corruption, reproducibility) |
| `results/` | `results.json`, `summary.csv`, `paired.csv`, `raw_records.csv`, `figures/` (generated) |
| `report/`, `slides/` | the report and the presentation, built from the results files |

## Run it

```
pip install -r requirements.txt
# 1. get the data (76.6 MB) into its own folder; it is untrusted downloaded data, so it is kept apart from the code
curl -L -o data/raw/hydraulic_systems.zip "https://archive.ics.uci.edu/static/public/447/condition+monitoring+of+hydraulic+systems.zip"
python -I -c "import zipfile; zipfile.ZipFile('data/raw/hydraulic_systems.zip').extractall('data/raw/extracted')"
# 2. per-cycle features (about 10 seconds)
python -I src/prepare.py --raw data/raw/extracted --out data/processed/features.npz
# 3. verification, experiments (5 seeds, about 30 seconds) and figures
python -I run_all.py
# 4. report and slides
python -I report/build_report.py
python -I slides/build_slides.py
python -m pytest tests -q
```
`-I` runs Python in isolated mode. The zip's SHA-256 we used is `24128aad2ee45eea7e6b63ebbd9992cdf25d0483a2cebefbfc13bc69079af1f2`. Large raw data stays out of Git (`.gitignore`).

## The experiment in one paragraph

Each 60-second cycle becomes 28 features (mean and standard deviation of the 14 physical sensors; the virtual CE, CP, SE channels are excluded). Cycles are split into
train, validation and test before scaling (an ordinary stratified split, plus a stress test that holds out whole operating conditions). The scaler and the q = 9 stored
signatures (k-means centroids, 3 per pump state, unit-length columns of A, with B = A) use training cycles only. On test cycles we hide both the mean and the std of one or
two sensors, optionally add noise to the observed features, and compare six methods on exactly the same corrupted cues: zero fill (training mean), the nearest stored
signature, the correlation memory, the pseudo-inverse memory, the chapter's error-correction memory, and our mask-aware ridge extension (λ chosen on validation cycles only).
Everything is repeated over 5 seeds.

## Honest limits

- Simulated faults on clean cycles; one rig; features are cycle means and standard deviations, not raw signals.
- The stored keys are very similar (largest cosine 0.99, condition number about 5e13), which is part of what the project studies.
- 5 seeds describe consistency; they are not a significance test. Random cycle splits can put very similar operating conditions in train and test; the grouped split tests this.
- Professor Kanaan's Chapter 2 PDF is available in the course files. The current verification uses Exercice 4 from the autumn 2021 final; the report and slides still need an exercise taken directly from Chapter 2 and removal of their outdated statement that the PDF was unavailable.

## Use of AI assistance

Complete this section according to your course's rules. If an AI assistant helped write code or text, say so here, and make sure each author can explain every equation and result.
