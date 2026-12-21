# Associative memory project: repository review and next steps

**Reviewed 15 December 2026** against the shared repository's `main` commit `d3584ef` and our [original course-focused strategy](PROJECT_MASTER_PLAN.md). This is a work plan for Loutchiana and Charbel, **not the professor's rubric or a promised mark**. The professor has not supplied detailed grading instructions; code, report and presentation are expected.

## Update after the local correction pass (uncommitted, not pushed)

A local pass fixed the "must finish" items below and reran everything on the real UCI archive (zip SHA-256 matched; `features_meta.json` reproduced byte-for-byte; Python 3.12.10, NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0). The review table above describes the repository *before* this pass; where they disagree, this section is newer. Checkbox state of the list below:

| Item | Status |
| --- | --- |
| `tune_lambda` identical validation cues for every candidate | **Done.** Cues/masks are built once (`Setup.validation_cues`). The new test fails on the old code and passes now. **No reported number changed**: λ = 0.1 is selected in every run under both procedures. The fix matters for validity, not for the table. |
| Pseudo-inverse failure explanation | **Done.** Amplification claim removed. `AA⁺` is an orthogonal projector (tested). PS4 failure: ‖output‖ 16.9 < ‖cue‖ 20.5; removing the rounding direction does not fix it (2.16 vs 2.13); the cycle is atypical (norm 20.5, median 4.5); the cause is **not isolated** and the text says so. |
| Chapter 2 "unavailable" claim | **Done.** Report, slides, README and `verify.py` now cite the course PDF (slides 3–18). Exercise 3 (slides 17–18) is reproduced and checked against the printed solution. Exercise 1 (slide 15) has **no printed solution**: our computation, to be re-derived by hand. Slide 18 prints 0.8945 for the first response entry because it multiplies its rounded matrix; exact arithmetic gives 0.8943. |
| Numerical residual and 2,000-epoch convergence | **Done, with a correction to this document's own explanation** (see "New finding"). |
| "Frozen before testing" / "test used once" | **Done.** Replaced by "fixed, documented protocol, not a pre-registration" in `config.json`, report, slides, README. |
| Reproduce, test, regenerate, check numbers | **Done locally.** 43 tests pass; two full `run_all.py` runs give byte-identical `summary.csv`, `paired.csv`, `raw_records.csv` and `svd_cutoff.csv` (`results.json` differs only by its timing field); DOCX/PPTX rebuilt, rendered and scanned for stale phrases; all 12 main-table entries match `summary.csv`. The previous run used NumPy 2.3.5; headline errors agree within 0.1%. |
| Placeholders (contributions, date; the optional AI statement has none) | **Not done on purpose.** Only the authors can fill these truthfully. Builders print "NOT FINAL" until they are replaced. |

### New finding that changes two statements above

The nine stored signatures are **linearly dependent by construction**: the scaler is fitted on training cycles, each stored signature is a k-means cluster mean, so the cluster-size-weighted sum of the signatures is 0 (relative residual about 2e-14, in all 10 runs). The numerical rank is 8, not 9; `numpy` reports 9 because the smallest singular value (2.1e-14 of the largest) is only about 3x above its default threshold. Consequences:

- `cond(A) ≈ 4.7e13` is a rounding artifact, not a property of the data. The doc's earlier "condition number" explanations are withdrawn.
- The plain `np.linalg.pinv` keeps one spurious direction (norm 1.00). That is the whole "distance 1.003" of error correction from `B A⁺`: it is **not** slow convergence caused by the condition number. Against the pseudo-inverse of the genuine rank 8, error correction is at 5.5e-3 after 2,000 epochs (η = 0.5, training error 3.8e-4, limit reached) and converges (error < 1e-10, epoch 1,960, distance 9e-10) with η = 1.
- Error correction's small edge over the plain pseudo-inverse (0.534 vs 0.561) is nearly all explained by that spurious direction: the rank-8 pseudo-inverse scores 0.536. "Stopping early acts as regularization" is **not** supported and was removed.
- The computed clean-key residual of the plain pseudo-inverse is 8.8e-4 for seed 0 (7.3e-4 in the earlier run); it is 5e-14 with the genuine rank.

### Singular-value cutoff experiment (our numerical variation; assessed as worth keeping)

Plain `B A⁺` stays the chapter baseline in every table. Keeping only the r largest singular values, with r chosen on validation cycles using the same shared cues as λ (hidden-feature RMSE, one sensor hidden, test cycles, 5 seeds): plain 0.561 → rank 8 (rounding direction removed) 0.536 → validation-chosen rank (4, 6, 5, 4, 4) **0.490 ± 0.097**. It beats the plain pseudo-inverse in 5/5 seeds and the nearest signature (0.505) in 4/5, but not the mask-aware ridge (0.461, 0/5). It is explainable in one slide, adds no architecture, and is labelled as ours. `results/svd_cutoff.csv`, report §3.9, slide 14.

### Main metrics now (test cycles, standardized units, mean over 5 seeds)

| Hidden-feature RMSE | zero fill | nearest | correlation | pseudo-inverse | error correction | mask-aware ridge (ours) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 sensor hidden | 0.976 | 0.505 | 2.248 | 0.561 | 0.534 | 0.461 |
| 2 sensors hidden | 0.976 | 0.506 | 2.037 | 0.586 | 0.558 | 0.465 |

Whole-vector RMSE with nothing hidden: pseudo-inverse 0.293 vs nearest signature 0.490.

## Decision: which folder is the project?

Submit and develop **`associative-memory-hydraulic/`**. It directly implements the Chapter 2 linear associative memories and the measured hydraulic-sensor experiment agreed in our plan. The separate root folder `memory neural networks/` contains an unfinished Duffing oscillator/PID project whose plan proposes LSTM/GRU and control; it is a different research question and should **not** be mixed into this report or presentation. Keep it separate until both students and the professor explicitly choose a change of topic.

## What is already present

| Area | Repository evidence | Review |
| --- | --- | --- |
| Course methods | `src/memory.py`: correlation `BAᵀ`, pseudo-inverse `BA⁺`, iterative error correction, QR/Gram–Schmidt check, and a clearly labelled mask-aware ridge extension. | Substantial implementation; the last method is *our extension*, not a chapter formula. |
| Data and protocol | `src/prepare.py`, `src/data.py`, `src/evaluate.py`, `config.json`: 2,205 UCI laboratory cycles, 14 physical sensors, 28 mean/std features, train/validation/test splits, training-only scaling and prototypes, one/two simulated missing sensors, five seeds, and a grouped-condition stress test. | The primary task is reconstruction of simulated missing readings, not detection of actual field failures or controller design. |
| Evaluation | `results/summary.csv`, `paired.csv`, `results.json`, and 12 figure PNGs. There are training-mean and nearest-prototype baselines and masked/full-vector errors. | The results exist in Git, but the raw data and `features.npz` are intentionally excluded. We did not independently reproduce the full UCI run in this review. |
| Deliverables | `report/report.docx` and `slides/presentation.pptx`, plus scripts that build both from saved results. | Files exist, but they have submission blockers listed below. The binary documents and slides have not had a visual page-by-page inspection here. |
| Checks | 32 `test_*` functions in `tests/`; `src/verify.py` has 14 numerical checks. | I ran the 14 verification checks on a local snapshot: all passed; Python syntax compilation passed. I could not run pytest here because pytest is not installed, so the 32 tests are **present, not independently confirmed passing**. |

**Actual reported result, one hidden sensor, standardized masked-feature RMSE, mean across five seeds:** training-mean fill **0.976**, nearest stored signature **0.505**, correlation **2.248**, pseudo-inverse **0.561**, error correction **0.534**, mask-aware ridge **0.461**. The nearest-signature baseline beats the pseudo-inverse on this target in all five seeds; the chapter method still demonstrates why correlation cross-talk is severe. The mask-aware method wins in this reported setting, but should remain clearly separated from the chapter's three methods. Source: `results/summary.csv` and `results/paired.csv`.

## Must finish before submission (highest priority)

- [ ] **Replace placeholders and confirm the deliverables.** `report/build_report.py` and `slides/build_slides.py` still generate `[Student A]` and `[Student B]`, the old date “2 December 2026,” and incomplete author/contribution and AI-assistance sections. Use the real names, actual individual contributions, course name, and submission date. Rebuild `report/report.docx` and `slides/presentation.pptx`; open both and inspect every page/slide for equations, figure legends, cropped text, references and speaker notes. Do not merely edit generated files and leave the builders outdated.
- [ ] **Use the professor's actual Chapter 2 PDF.** The README, report and slide 4 currently claim the Chapter 2 slides were unavailable. They *are* available in our course files (`FL & ANN - Master AI 2021-2022 - Neural Networks - Chapter 2.pdf`). Correct all three locations and regenerate the documents. Map definitions/formulas to slides **3–14**, and reproduce **one exercise actually on slides 15–18** (for example Exercise 1 or 2) in the explanation and, ideally, in `src/verify.py`. The 2021 final Exercise 4 can remain as a separately identified supplemental verification. Check the slide exercise's numbers directly against the PDF. This is the clearest way to show the assigned course, not just generic memory-network research.
- [ ] **Correct the failure explanation.** `report/build_report.py` section 3.8 and `slides/build_slides.py` slide “Which sensors? And a failure” say the pseudo-inverse projection amplifies small input changes because the keys are almost parallel. For ideal auto-association `P=AA⁺` is an orthogonal projector and `||Pε||₂≤||ε||₂`; that amplification claim does **not** follow. A damaged held-out cue is also outside the span of stored keys, and projection can redistribute missing-coordinate error to another coordinate while increasing *masked-sensor* error. Describe the observed PS4 failure without assigning a cause that the experiment did not isolate. The large `cond(A)` is a real **numerical sensitivity** concern for computing `pinv`, which needs a separate diagnostic before claiming it caused this failure.
- [ ] **Report numerical and convergence limits accurately.** For the main seed, `rank(A)=9` and `cond(A)≈4.68×10¹³`; the reported Frobenius clean-key recall error for the computed pseudo-inverse is **0.000733**, not exactly zero in floating point. The chapter's statement `BA⁺A=B` is exact under full column rank in exact arithmetic; report the empirical residual separately. With `η=0.5`, error correction hits the **2,000-epoch limit** and remains about **1.003** (Frobenius norm) from the computed pseudo-inverse; don't say it converged to it on the hydraulic case. The separate well-conditioned toy verification does converge.
- [ ] **Fix the validation comparison, then regenerate every derived artifact.** In `src/evaluate.py::tune_lambda`, the same RNG is advanced across candidate `lambda` values. At `sigma=0.5`, different candidates are scored on *different noise samples*. Reset to the same validation corruption for every candidate (or precompute cues/masks once). Add a focused test asserting identical cues for all candidates. Then rerun `run_all.py`, the report builder, the slide builder and the tests; replace saved result files and figures consistently. Recheck the rankings and text assertions after the rerun; the figures and numerical claims currently in Git are from the old code.
- [ ] **Remove unverified process claims.** `config.json`, report and slides say settings were frozen before any test evaluation and “test used once,” but the repository has one initial commit containing both code and results; its history cannot establish that timeline. Present a **documented, fixed configuration and reproducible protocol**. If the protocol was genuinely predeclared elsewhere, cite that dated record. Otherwise do not claim advance registration or one-time test inspection.
- [ ] **Finish reproducibility and final sign-off.** On one student's machine, run the README commands from a clean environment with the real UCI archive, confirm its SHA-256 and expected directory layout, check the generated `features_meta.json`, run `python -m pytest tests -q`, regenerate results, report and slides, and compare the key table with the regenerated output. Install packages from `requirements.txt`. Record Python/library versions and the exact run command. `README.md`'s “32 tests” means 32 defined tests until the suite actually passes.

## Suggested division of the remaining work

This is a **proposal**, not an assertion about who wrote the existing code. Record the real contributions in the report.

### Loutchiana: your concrete part

1. Open the course Chapter 2 PDF, check slides 3–18, and write a **one-page oral derivation** of `A, B, M` shapes, `M_corr=BAᵀ`, the cross-talk term, `M_pinv=BA⁺`, the independent-key condition, and the chapter's error-correction update. Work one genuine slide exercise on paper; compare it with the code. Own the correction of the false “slides unavailable” wording in the report and slides.
2. Rewrite and shorten the report's *question → chapter method → fair experiment → observed results → failure → limitations* story. Add proper source references and the exact authors/contributions/AI-assistance wording that truthfully applies. In the results, explain **why the nearest baseline beats pseudo-inverse on hidden sensors** and where the course memory still helps; do not claim a 16/18/20 score.
3. Prepare your presentation section: the small `0.6` cross-talk calculation, Gram matrix, main six-method RMSE chart, and the PS4 failure/limits. Be able to answer why the missing sensor is set to the training mean, what is simulated, why `q<p`, why full rank matters, and what `η` and the 2,000-epoch stop mean. Make a printed/offline demo fallback.
4. After Charbel regenerates results, independently check the report and PowerPoint against `results/summary.csv`; run through the presentation together, time it, and try swapping roles for one question. Confirm the professor's actual deadline, duration, language and any rules about AI use; update this checklist accordingly.

### Charbel: proposed code and reproducibility part

1. Make validation noise identical across `lambda` candidates; add the targeted test. Check `pinv` sensitivity to a reasonable singular-value cutoff on **validation** data, without silently changing the main chapter baseline.
2. Rerun the UCI pipeline and all figures after fixes, keep hashes/seeds, and rebuild the generated DOCX/PPTX. Check `pytest` on a clean install and help verify the reported residual/rank and the grouped split sizes.
3. Explain the implementation to Loutchiana (especially unit normalization of stored columns of `A`, `B=A`, corruption masks, and train/validation/test roles); jointly agree on actual contribution statements.

**Both:** review the other person's section, sign off on the same final numbers and equations, and rehearse substantive technical questions. Do not claim authorship of work you did not do.

## Grade-oriented priorities after the blockers

| Target (planning only) | Evidence to make it credible | Current position / next move |
| --- | --- | --- |
| Strong complete submission (16-target) | Working, reproducible implementation; Chapter 2 derivation and one actual slide exercise; measured cycles with simulated faults; fair baselines; honest results; readable report/slides; both students explain the code. | Most implementation and plots exist. Fix the **must-finish** list and rehearse before adding a feature. |
| Stronger course-focused work (18-target) | Chapter's iterative error correction with learning curve, a numerical comparison and limits; repeated seeds, grouped stress test, explained failure. | These are already in the repository. Correct the slide/source claims, convergence language and validation fairness so the evidence withstands questions. |
| Exceptional attempt (20-target) | One extra *defensible* insight, checked against data and communicated clearly. | Best small upgrade: compare `pinv`'s singular values and a few **validation-chosen** cutoffs for stable recall at fixed `q`; test whether the PS4 masked-coordinate result actually changes. Keep the original `BA⁺` as the chapter baseline, state that truncation is a numerical extension, and report if it fails. Alternatively choose one well-separated-key selection experiment at the same `q`, with training-only selection and the same test cues. Choose **one** of these, not a new LSTM/Hopfield project. |

No mark can be guaranteed without the professor's rubric and the quality of the final delivery. The current scope is already ambitious enough; accurate course mathematics and a confident explanation are likely more valuable than another architecture or GUI.

## Final demonstration checklist

- [ ] `python -I run_all.py` reproduces the key numbers (after preparing the real data).
- [ ] Clean-key correlation and pseudo-inverse examples match one slide problem, with matrix dimensions and unit-key assumptions stated.
- [ ] On one test cue, show the **same** hidden mask to training mean, nearest signature, correlation, pseudo-inverse, error correction and mask-aware ridge; label the last one as our extension.
- [ ] Show the hidden-feature metric and the full-vector metric separately; zero hidden sensors have **no masked-feature error**.
- [ ] State the core measured result with uncertainty across five seeds; show a failure rather than hiding it.
- [ ] Report, slide deck and README agree on names, date, source availability, data protocol, results, limitations and contributions.
- [ ] Both people can explain every displayed formula and answer what changes when stored keys are similar, dependent, or noisy.

## Sources used in this review

Our dated [full research and grade strategy](PROJECT_MASTER_PLAN.md); Professor Kanaan, *Neural Networks, Chapter 2*, supplied course PDF, slides 3–18; [UCI hydraulic systems dataset](https://archive.ics.uci.edu/dataset/447/condition%2Bmonitoring%2Bof%2Bhydraulic%2Bsystems); repository `main` commit `d3584ef` and the code/results paths named above. This review inspected source and saved result tables, and ran the 14 numerical checks locally. It did not verify the rendered DOCX/PPTX or independently rerun the full UCI experiment.


## QA status after the second local pass (16 December 2026, uncommitted, not pushed)

One source tree, regenerated in the pinned environment of `requirements-tested.txt` (NumPy 2.4.6, pandas 2.3.3, scikit-learn 1.7.2): 61 tests pass; `summary.csv` reproduces the previously committed file exactly. Design of the two added experiments: `EXPERIMENT_PLAN.md`.

| Audit item | Status |
| --- | --- |
| Exercise 3 error interpretation | **Fixed.** The total error VECTOR is the sum of a cross-talk vector (norm 0.2581) and a noise-effect vector (norm 0.0344); their norms do not add (0.2925 is not 0.2883; corrected 19 December 2026); the noise itself grows 1.27x (code, tests, Fig. 3, report, slide 5). Not yet compared with the original PDF: set `course_pdf_exercises_checked` in `project_meta.json` once done. |
| Three numerical cutoffs | **Fixed.** plain `pinv` 1e-15 (sigma_min is 21x above), `matrix_rank` 6.2e-15 (3.4x above), our diagnostic 1e-10; code constants, facts, Fig. 13, report, slides, tests. Dependence weights corrected to n_j‖P_j‖ with the k-means caveat. |
| Learning rate, "exact only", QR wording | **Fixed.** `error_correction_memory` refuses eta‖a‖² ≥ 2; correlation-memory and pseudo-inverse conditions qualified; QR helper documented. |
| Grouped, PS4, best-method claims | **Fixed.** Grouped claims use means, per-seed counts and the paired spread (plain pinv beats nearest in 1/5 and 0/5 seeds); PS4 count labelled seed 0 only; pump-state explanation is a hypothesis; whole-vector claims replaced by the measured comparisons (0.000 for copying the clean cue; 0.367/0.369/0.373 with two hidden; 0.518 vs 0.519 at sigma 1). |
| Figures | **Fixed.** Axes contain every curve, signed Gram scale, honest legends, descriptive-scope labels, repeating table headers, larger figures on slides. |
| Authorship, references | **Open on purpose** for names, date, contributions (`project_meta.json`; the AI statement is optional and has no placeholder). Reference corrected: three authors for the I2MTC measurement paper, Helwig and Schütze for the SENSOR 2015 sensor-fault paper. |
| Reproducibility | **Done.** `requirements-tested.txt`, `mkdir -p data/raw` in the README, the untracked generated assets are listed (not committed), cohort-reuse wording corrected in `config.json`, report and README. `python -I` needs the packages in the active environment, not the user site. |
| Added: accept/flag gate | Accepted error below flagged and random-subset error in every seed, both splits, 1 and 2 hidden sensors, four estimators; weak per-case ranking; PS4 almost no separation; PS4 failure case flagged. Report 3.10, slides 18-19. |
| Added: nine real training cycles | Rank 9 and condition number 22 to 46, recovery and gate essentially unchanged (ridge slightly worse). Report 3.11, slide 20. |
| Added: offline demo | `python -I demo/offline_demo.py`; static fallback `results/demo_transcript_*.txt` and `fig18`/`fig19`. Report 3.12, slide 21. |

Still to do together: fill `project_meta.json`, rebuild both documents, compare Exercise 3 with the original PDF, check the exports in the Office viewer used for the defense (only LibreOffice was used here), confirm deadline, format, duration and AI rules, rehearse.
