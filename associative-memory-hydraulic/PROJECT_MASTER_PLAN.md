# Memory neural networks: course-focused strategy for a strong project

> **Historical planning document (2 December 2026).** The implementation has since been added to this repository. Its opening statement that no code/results exist is now outdated. For the current audit, owners, blockers and next steps, read [PROJECT_STATUS_AND_NEXT_STEPS.md](PROJECT_STATUS_AND_NEXT_STEPS.md). The 16/18/20 tiers are goals, not guaranteed grades.

**Updated 2 December 2026.** Two students; code, report and PowerPoint are expected. The professor provided no detailed project brief or marking rubric. **The project deadline is unknown**; the earlier reference to “this weekend” belonged to a different task. **16, 18 and 20 below are planning targets, not predicted or guaranteed marks.** No code or experimental result has yet been produced by this plan.

## Recommendation

**Title:** *Associative Memory for Recovering Missing Hydraulic Sensor Readings*.

**Research question:** How do the **similarity between stored keys**, the **number of stored patterns**, and **missing/noisy input readings** affect recall in the linear associative memories taught in Professor Kanaan’s Neural Networks Chapter 2?

Use a tiny, hand-checkable example and a small pattern visualization to explain the theory. Make the **main experiment** a measured hydraulic-sensor case study: compress each recorded operating cycle to simple per-sensor statistics; store a modest number of training-cycle signatures; hide one or two sensors in held-out cycles; reconstruct the hidden values. Compare the chapter’s **correlation** and **pseudo-inverse** memories against simple fill and nearest-stored-example baselines. Add the chapter’s **iterative error correction** after the first two work. This is a well-bounded project for two people with a normal project schedule; choose a small sensor subset first, then expand only when the plots and explanation are sound.

The official [UCI Condition monitoring of hydraulic systems dataset](https://archive.ics.uci.edu/dataset/447/condition%2Bmonitoring%2Bof%2Bhydraulic%2Bsystems) contains **2,205 measured 60-second laboratory cycles** and no naturally missing values. **The missing/noisy sensors in our experiment are simulated on held-out clean cycles**; do not call them real sensor failures. The dataset’s authors have studied sensor-fault compensation on this rig with **different** statistical/LDA methods, giving an application reference without making our course-based method a copy of theirs: [Helwig et al. (2015)](https://www.ama-science.org/proceedings/details/2077). This is sensor validation research, **not** a controller or proof of deployment reliability.

**My judgment:** Aim to complete the **18-target** column below. It contains the 16-target essentials plus one extra method **from the professor’s chapter**, not a pile of unrelated architectures. The 20-target column lists evidence that could make the work exceptional; choose a coherent subset. It is possible for the measured method to lose to a simple baseline; an accurate explanation of that result is more defensible than claiming an invented improvement.

## 1. Show the professor’s course, explicitly

Source: *FL & ANN – Neural Networks – Chapter 2, Single-Layer Networks*, supplied course PDF. Its **p. 4 explicitly says the following treatment considers linear associative memory only**. Chapter 3 covers MLP/RBF, while Chapter 4 concerns system identification/control by ANNs; neither is required to implement this assigned memory topic.

| Course pages | Exact concept | What must appear in our project |
| --- | --- | --- |
| **3–4** | Distributed memory; auto-association versus hetero-association; a noisy/partial key; linear `b=Ma` | Define a stored sensor signature `a`, its clean target `b=a`, and the corrupted test cue `a′`. Briefly contrast one-step linear recall with recurrent Hopfield. |
| **5–7** | `q` pairs, `A∈R^(p×q)`, `B∈R^(m×q)`, `M∈R^(m×p)`; correlation `M_corr=BAᵀ` for **unit-length stored keys** | Derive the shape of every matrix, implement from scratch, and show one multiplication from the course or a hand example. |
| **8–9** | `M_corr a_j=b_j+v_j`; cross-talk `v_j` from other, nonorthogonal keys | Display `AᵀA`, a cross-talk calculation and one observed failure due to similar stored signatures. Explain why orthonormal keys would have zero clean cross-talk. |
| **10** | Gram–Schmidt orthogonalization of keys as a preprocessor | Explain as a course alternative and, if implemented, transform **test cues with the same learned linear preprocessing**. It is closely related to solving the same full-rank linear system; do not sell it as an unrelated new architecture. |
| **11–12** | Error correction `M←M+η(b_k−Ma_k)a_kᵀ`, `η>0`; auto-association case | Add a small **training-error-versus-epoch** plot and verify the update on one stored pair. State learning rate, update order and stopping rule. This is our preferred higher-grade extra method because it comes from the chapter. |
| **14** | Pseudo-inverse `M_pinv=BA⁺`; if stored keys are independent, `M_pinv A=B`. The slide also motivates it by auto-associative noise immunity. | Use `np.linalg.pinv` numerically; state the rank condition. Test the slide’s noise-robustness motivation in **our specific experiment** by comparing clean stored-key recall and noisy held-out recall. Do not turn a course motivation into a universal guarantee. |
| **15–18** | The professor’s numerical association/noise exercises, including a worked solution on pp. 17–18 | Reproduce **one** slide exercise as a code verification and explain its response/error in the professor’s notation. Do not present the verification as our empirical result. |

**Important insight:** In an auto-associative full-column-rank case, sufficiently converged error-correction learning from `M=0` can approach the same projector as `AA⁺`. This adds an excellent **learning/convergence explanation**, but may not produce a distinct final denoising score. The key difference to report is *how* it gets the mapping, not a promised accuracy improvement. Similarly, correctly applied Gram–Schmidt/QR whitening is closely related to the pseudo-inverse solution; avoid counting equivalent mathematics as three independent breakthroughs.

### One calculation both teammates must explain

Let `a₁=(1,0,0)ᵀ`, `a₂=(0.6,0.8,0)ᵀ`, `b₁=(1,0)ᵀ`, `b₂=(0,1)ᵀ`. Both keys have unit length. Then `BAᵀ a₁=(1,0.6)ᵀ`: the extra `0.6` is **cross-talk**. If the key columns are independent, `BA⁺ a₁=(1,0)ᵀ`. A noisy cue can change both outputs, so exact clean mapping is **not** proof of superior noisy recall. Verify these calculations in our code and relate them to pp. 8–9 and 14.

## 2. Our planning tiers for 16, 18 and 20

| Evidence area | **16-target: convincing complete project** | **18-target: strong course-based project** | **20-target: exceptional attempt** |
| --- | --- | --- | --- |
| Course mathematics | Correct `A/B/M` shapes, unit keys, correlation and pseudo-inverse, one worked numerical check, cross-talk/independence explanation. | Add the **pp. 11–12 error-correction rule** and its measured learning curve; explain why the final answer can resemble pseudo-inverse. | Analyze the **p. 10 orthogonalization** connection or a carefully chosen theoretical prediction against observed results, with stated assumptions. Do not add it merely as a fourth button. |
| Implementation | Own readable Python functions, a documented setup, a reproducible run and visible reconstruction. | Separate data, memory and evaluation code; numerical checks for clean-key mapping and matrix dimensions; both people understand it. | Clear reproducibility package: frozen configuration/seeds, regenerated figures from results, source attribution and robust error handling. |
| Evaluation | Official measured cycles; one or two **simulated** missing sensors; held-out cycles; missing-feature reconstruction error; training-mean and nearest-prototype comparisons. | Several corruption levels and repeated seeds; plot error **versus** sensor loss or key similarity; display a failure and why it happened. | A predeclared additional stress test, e.g. **grouped operating conditions** versus an ordinary cycle split, or a clearly labeled mask-aware extension. Report variability, sensitivity and when a simple baseline wins. |
| Communication | Focused report, clear labelled plots, honest limits, concise presentation; both students can explain `BAᵀ` and `BA⁺`. | Tell a connected story from the chapter’s equation to a noisy sensor cue and an observed result; include references and live/offline demo. | Defend design choices, exceptions, and limits without exaggerating field reliability; show how each conclusion follows from a figure or calculation. |

**These columns are a self-check, not the professor’s marks.** A correct 16-target package can earn less if the presentation or implementation is weak, and an 18/20-target feature cannot compensate for a broken core. For a high-mark strategy, finish the 16 column, then the *single* 18-column learning-rule extension, then choose **one** deep 20-column experiment. A polished GUI, multiple generic classifiers, or a transformer will not demonstrate this chapter better.

## 3. Specific experiment that can actually be built

1. **Pilot the data:** use a small subset of physical pressure/flow/temperature/power/vibration sensors; compute each sensor’s mean and standard deviation per 60-second cycle. Check that all feature rows align with `profile.txt`; inspect pump-condition and stability counts. Exclude the derived/virtual CE, CP, SE channels from the first missing-physical-sensor claim. The primary task is **reconstructing hidden sensor statistics**, not pump classification.
2. **Hold out cycles:** set aside train, validation and test cycles *before* scaling or prototype selection. Fit each feature’s mean/std on training cycles only. Document the limitation that random cycle splits may include very similar operating conditions in all sets.
3. **Construct the memory:** choose a small number `q<p` of representative **training** signatures (initial pilot: perhaps three per pump state), normalize the **stored** standardized columns to unit length to make `A`, and set `B=A`. Report `rank(A)`, `AᵀA`, and any nearly dependent keys. Retain pre-normalization standardized training prototypes for the nearest-prototype baseline. Do not normalize a damaged test cue using its original clean norm.
4. **Implement the course:** `M_corr=B@A.T`, `M_pinv=B@np.linalg.pinv(A)`, and only after these work, the chapter’s iterative error-correction update. Check exact clean recall where the rank assumptions make it valid.
5. **Inject failure fairly:** in copies of validation/test cycles only, hide **both mean and std** for a chosen sensor; encode the missing standardized features as zero for the *fixed-matrix* methods, and keep the mask. For offset/noise experiments, perturb held-out **raw sensor samples before feature extraction**, if this extra step is chosen. Save clean targets for scoring, never for choosing the memory or treating a missing value as observed.
6. **Compare honestly:** zero fill after training-only standardization is the training-mean baseline. A nearest stored **pre-normalization** prototype selected using the available feature coordinates is another. Use exactly the same corrupted cues and random seeds for all methods. Evaluate **MAE/RMSE on the features of the hidden sensors** for actual outages, plus a full-vector error for every condition, in standardized units; inverse-transform if reporting pressure in bar or temperature in °C.
7. **Explain results:** plot full-vector error for zero, one and two missing sensors, and masked-sensor error for **one and two**; there is no masked-sensor error when nothing is masked. Show an actual failure. If a simple baseline wins, investigate whether few prototypes, similar keys, or operating-regime variation explain it. If time allows, compare a separate grouped-condition split, ensuring the target states still occur in training and evaluation.

**Optional one-method research extension beyond the chapter:** with observed rows of `A` and cue `x`, solve `c=(A_obsᵀA_obs+λI)⁻¹A_obsᵀx_obs` and reconstruct `A c`; tune `λ` on validation faults. This adapts to the mask, whereas the course’s `b=Ma` uses a fixed `M`. Explain that it is **our extension**, not a formula from Kanaan’s Chapter 2. Do this only if it answers a real observed weakness and both presenters can derive the least-squares idea.

## 4. What GitHub projects taught us

| Inspect | Borrow this idea | Do not borrow this claim |
| --- | --- | --- |
| [KeAWang/associative-memory-blog, `crosstalk.py`](https://github.com/KeAWang/associative-memory-blog/blob/main/crosstalk.py) | Controlled **outer-product versus least-squares** comparison and multiple fixed seeds. It is the closest code analogue to `BAᵀ` versus `BA⁺`. | It stores random abstract keys and includes nonlinear/attention experiments; none supplies our hydraulic results or replaces the course derivation. |
| [EPFL-LCN Hopfield exercise](https://github.com/EPFL-LCN/neuronaldynamics-exercises/blob/master/doc/exercises/hopfield-network.rst) | Vary noise and similar stored patterns; show a **failure**, not just a demo that works. | Hopfield’s iterative binary rule/energy/capacity are a **different model** from the one-step linear memory explicitly studied on our course pp. 3–14. |
| [designmukesh/hydraulic-condition-monitoring](https://github.com/designmukesh/hydraulic-condition-monitoring) | One-sensor-at-a-time processing and alignment of UCI cycle rows. | Generic classification scores are **not** evidence that our associative memory reconstructs a missing sensor. |
| [luciaparvaz/hydraulic-predictive-maintenance](https://github.com/luciaparvaz/hydraulic-predictive-maintenance) | A grouped operating-condition sensitivity check. | The dataset does not give real remaining-life trajectories, and its results are not our results. |
| [MatiasCarabella/hopfield-prototype](https://github.com/MatiasCarabella/hopfield-prototype) | A clean interactive visual could inspire a demo. | Source inspection found that the two UI training modes labelled Hebb and “Pseudoinverse” both sum outer products; **verify equations in source**, do not repeat the UI’s label. |

These projects are **research references**, not code to present as ours. Check a repository’s license before copying code and cite any adapted idea. The deep generative/modern Hopfield repos found in search are interesting background, but their objectives and mathematics would distract from the professor’s exact Chapter 2 learning rules.

## 5. Deliverables and division of work

| Deliverable | Contents and quality check |
| --- | --- |
| **Code repository** | `README.md`, data source/instructions, requirements, `data.py`, `memory.py`, `evaluate.py`, a frozen configuration, and a single run command that regenerates figures. Keep downloaded large raw data outside Git. |
| **Report** | Research question; professor’s definitions and derivation; one verified exercise; UCI data provenance and simulated fault protocol; splits, stored keys, baselines and metrics; plots/results; what failed and why; limitations; references and contributions. Each equation must match code. |
| **PowerPoint** | Problem/application → course `a→b` and 2×2/3×2 worked example → cross-talk versus pseudo-inverse → experiment design and fair baseline → results and failure → course error correction and learning curve → limits/conclusion. Adjust number of slides to the eventual duration. |
| **Defense** | Each partner can answer: why stored keys are unit length; what `q≤p` and rank mean; why pseudo-inverse has exact clean recall but not a universal noisy-recall guarantee; how missing sensors were simulated; whether the mean/nearest baseline wins; what p. 11’s `η` update changes. |

**Two-person split:** Partner A handles the chapter derivation, numerical checks and memory implementations. Partner B handles the UCI cycle-feature pipeline, corruption masks, baselines and figures. Both jointly freeze the experiment before test evaluation, inspect the actual failures, write/review the report, and present substantial technical slides. Exchange code explanations before rehearsal. Python is a practical default given the cited implementations; if the professor requires MATLAB, the same matrix formulas can be implemented there without changing the research question.

**Decision gates:** (1) two formulas and hand example correct; (2) a small aligned measured-data pilot; (3) complete held-out baseline comparison; (4) chapter error-correction learning plot; (5) one deeper analysis if time. If data handling becomes unexpectedly difficult, the controlled symbol experiment can become the main case study, **but state that it uses designed patterns** and build a particularly strong course-theory and robustness analysis. The original project deadline and presentation length should be obtained before scheduling these gates; neither has been provided for this project.

## Sources for the final report

- **Course authority:** Hadi Y. Kanaan, *Artificial Intelligence Based Control Systems, Part II: Neural Networks, Chapter 2: Single-Layer Networks*, supplied PDF, pp. 3–18. Use the slide values and notation for the verified exercise.
- **Data and motivation:** [UCI hydraulic dataset](https://archive.ics.uci.edu/dataset/447/condition%2Bmonitoring%2Bof%2Bhydraulic%2Bsystems); [Helwig, Pignanelli & Schütze (2015), sensor-fault paper](https://www.ama-science.org/proceedings/details/2077). The latter is contextual prior work, not our model.
- **Mathematical/numerical implementation:** [NumPy `pinv` documentation](https://numpy.org/doc/stable/reference/generated/numpy.linalg.pinv.html); [1991 comparison of associative memories under noise](https://experts.umn.edu/en/publications/linear-algebra-approach-to-neural-associative-memories-and-noise-/) for careful interpretation of noise behavior.
- **Code inspirations:** the primary GitHub repositories in §4; cite specific files used, if any, and disclose adaptation accurately.
