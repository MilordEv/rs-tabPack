# TabPack at a reduced scale: candidate count, implementation checks, and separate architecture extensions

**Research Seminar report — working draft, 30 November 2026**  
Alexander Mandrov and Ivan Tsarikov

This is an English content draft, not a finished submission. It includes the locally verified Higgs seed-10 follow-up; historical and new selections retain separate provenance. Final MLRC formatting and participant review remain outstanding. The supplied paper and seminar PDF were checked directly. The presentation is unchanged.

## Abstract

We study the relationship between the number of initial candidates in TabPack† and predictive quality, training time, and GPU memory on California Housing and Higgs Small. This Tier 3 project is a reduced-scale investigation rather than a replication of the paper's complete 17-dataset benchmark. On California, two complete paired selection series show that increasing the candidate count from 16 to 64 reduces mean test RMSE from 0.421243 to 0.416197, while main-stage training time and peak allocated memory increase by factors of 3.51 and 3.88. On Higgs, N=64 improves accuracy over N=16 by 0.3570 percentage points at selection seed 0, but only 0.0374 points at seed 10. Main-stage time rises 4.68× and 3.60×, and memory 3.75× and 3.89×, respectively. The direction repeats, but the gain varies markedly between these selections. Three retrainings conditional on each selection quantify retraining variation, not variation of the full selection procedure. A separate same-GPU comparison finds a small observed gap between our implementation and the reference implementation, without establishing statistical or numerical equivalence. We preserve the results and distinguish prediction-level reproducibility from missing historical training artifacts. Activation, width, and post-hoc compression studies are reported as separate exploratory extensions.

## 1. Research question and scope

The main question is: **what predictive and computational trade-off is observed when the initial candidate count of TabPack† is reduced from 64 to 32 or 16?** The motivation is Figure 8 (paper p. 9), which plots relative improvement over MLP, averaged over 17 datasets, at candidate counts 16/32/64/128. Our two-dataset absolute metrics test the direction at 16/32/64; they do not numerically reproduce that normalized aggregate. The dagger in TabPack† denotes feature embeddings (paper p. 6), not the conservative evaluation protocol. We examine two datasets and a limited set of selection seeds; we do not claim to reproduce a 17-dataset average, the paper's full benchmark, or its hardware-specific speedups.

TabPack trains a collection of base MLPs with sampled hyperparameters using a packed representation. Candidate training, validation-driven early stopping, and online greedy selection produce an ensemble of retained checkpoints. Multiple checkpoints can originate from one initial candidate. Consequently, the initial candidate count, the number of selected checkpoints, and the number of distinct source models are different quantities. Increasing the initial pool affects optimization and selection as well as the resources needed to represent and train the pool.

Our own implementation is examined in a separate comparison with the pinned reference code. The author code was available and studied during implementation; this is not a clean-room Tier 2 project. Tier 3 means a reduced scale while retaining the claim and discussing transfer (seminar p. 8). Architectural changes are extensions of the project; they do not replace the main candidate-count question. In particular, the comparison of one large MLP against a working-scale N=16 ensemble remains future work, although a small N=2 pilot has been completed.

## 2. Data and experimental protocol

### 2.1 Data and preprocessing

We use fixed, predefined splits from the pinned TabM data archive, revision `c2d6629df1192e714e2b35ac4c6df925d938adb0`.

| Dataset | Task | Numerical features | Train / validation / test |
|---|---|---:|---:|
| California Housing | Regression | 8 | 13,209 / 3,303 / 4,128 |
| Higgs Small | Binary classification | 28 | 62,751 / 15,688 / 19,610 |

File-level provenance and checksums are recorded in the repository's data manifests. The full source archive's checksum comes from hosting metadata; the complete remote archive was not independently downloaded and hashed. Preprocessing is fitted on the training split only, with preprocessing seed 0. The project uses a reconstructed TabM-style noisy quantile transform; exact equivalence to the authors' original preprocessing has not been established. California RMSE is expressed in the original target units. Higgs accuracy and log loss are calculated from averaged class probabilities.

Validation controls early stopping and ensemble selection. Test labels do not enter those decisions in the recorded procedures. However, the project has already inspected this test set across several experiments. The follow-up studies are therefore exploratory and are not evaluations on an untouched final holdout.

### 2.2 Selection and conditional retraining

For the primary study, each configuration first performs a complete selection and then retrains the selected configurations using evaluation seeds 1, 2, and 3. A shared selection-seed label permits comparisons across candidate counts under the sampling protocol; it does not guarantee identical initial weights when tensor shapes differ.

The preserved California T4 archive contains complete N=16/32/64 series for selection seeds 10 and 20, plus an additional N=64 result for seed 0. The extra row is reported in the detailed results but excluded from the paired aggregate. Higgs has locally verified N=16/32/64 results at selection seed 0 and an additional N=16/64 pair at seed 10. N=32 still has one selection. The three evaluation runs per configuration are conditional on one selection; treating them as independent selections would exaggerate the replication level.

We report population standard deviation (`ddof=0`) across conditional retrainings where available. For California's paired summary, we first average the three retrainings within each selection and then average the two selection-level means. We do not attach a confidence interval or a significance claim to this two-selection summary. Runs on Apple MPS are retained separately and are not pooled with T4 observations.

### 2.3 Measurement boundaries

The primary tables report main-selection wall time and CUDA peak allocated memory. They exclude the combined cost of all conditional retrainings. GPU synchronization and the stage-specific timing boundaries are documented in each runner and archived configuration. CUDA peak allocated and reserved memory are statistics of the PyTorch allocator; neither is total device memory.

The later implementation comparison uses its own explicit timing boundary: train/validation transfer, training, logging, and selected-predictor materialization are included; shared preprocessing and subsequent serialization are excluded. We compare its implementations within the same T4 session rather than combining its timings with the historical model-count table. Equal parameter counts alone do not establish equal training time, inference latency, or memory consumption.

## 3. Primary model-count results

![Candidate-count quality and cost](main_quality_cost.png)

*Figure 1. Historical T4 results. California shows two selection-level series and their mean; Higgs shows seed 0. Error bars are conditional retraining SD, not uncertainty across selections. Cost is normalized to N=16 and covers the main stage only. The separate seed-10 follow-up appears below.*

| Dataset | Initial N | Test quality | Independent selection count | Main time, s | Main peak allocated, MiB |
|---|---:|---:|---:|---:|---:|
| California | 16 | RMSE 0.421243 | 2 | 109.37 | 178.73 |
| California | 32 | RMSE 0.418383 | 2 | 197.77 | 352.76 |
| California | 64 | RMSE 0.416197 | 2 | 384.32 | 693.45 |
| Higgs | 16 | Accuracy 0.729492 ± 0.000568 | 1 | 208.91 | 378.84 |
| Higgs | 32 | Accuracy 0.730478 ± 0.000907 | 1 | 455.29 | 710.79 |
| Higgs | 64 | Accuracy 0.733061 ± 0.000610 | 1 | 978.15 | 1421.97 |

California's N=64 minus N=16 RMSE differences are −0.005401 and −0.004690 for selection seeds 10 and 20. Both point in the same direction. The aggregate relative RMSE reduction is 1.20%, accompanied by 3.51 times the main-stage training time and 3.88 times the peak allocated memory. These limited observations support a measured quality–cost trade-off, not a universal scaling law.

In the locally preserved Higgs seed-0 series, N=64 improves accuracy by 0.003570, or **0.357 percentage points**, compared with N=16. Main-stage time and peak allocated memory increase by factors of 4.68 and 3.75. This historical table has one Higgs selection per size; the locally verified seed-10 pair is reported separately below.

Table 14 in the supplied paper gives the following reference values, each summarized across ten seeds (caption p. 19; California p. 19, Higgs p. 20). The conservative main-selection/retraining distinction is described in paper Section 4.2, p. 7.

| Dataset | Paper TabPack†, N=64 | Our primary N=64 | Our minus paper |
|---|---:|---:|---:|
| California | RMSE 0.4176 ± 0.0028 | RMSE 0.416197; two selection means | −0.001403 RMSE |
| Higgs | Accuracy 0.7317 ± 0.0010 | Accuracy 0.733061 ± 0.000610; one selection | +0.001361 accuracy |

California's two N=64 selection results are 0.415851 ± 0.001180 and 0.416543 ± 0.001401, each SD across three conditional retrainings. The paper's 0.4233 ± 0.0024 California row belongs to MLP† HPE, not TabPack†.

The verified Higgs paper reference is accuracy 0.7317 ± 0.0010 for TabPack† with 64 candidates and ten evaluation seeds. Our historical N=64 value is approximately 0.136 percentage points higher. This numerical gap is not evidence that our reproduction outperforms the paper: evaluation seed counts differ, preprocessing agreement is unestablished, and the complete protocols are not identical. The appropriate conclusion is a limited consistency check, with the gap and its possible protocol causes stated explicitly.

### Verified Higgs follow-up: selection seed 10

The [preserved archive and independent CPU replay](../higgs_additional_20261130/report.md) confirm a complete N=16/64 pair with three conditional retrainings per size. All six predictors passed GPU and CPU replay.

| Initial N | Accuracy, mean ± conditional SD | Mean log loss | Main time, s | Main peak allocated, MiB |
|---|---:|---:|---:|---:|
| 16 | 0.729611 ± 0.000479 | 0.525378 | 277.12 | 371.03 |
| 64 | 0.729985 ± 0.000042 | 0.524943 | 998.40 | 1442.53 |

The gain is **+0.0374 percentage points**, versus seed 0's +0.3570 points: the direction repeats, but the magnitude is about 9.5 times smaller. Main-selection time and peak allocated memory rise 3.603× and 3.888×; total training time, including retrainings, rises 2.052×. Seed 10's N=64 accuracy is 0.1715 percentage points below the paper's 0.7317 reference, while historical seed 0 is above it. This further cautions against interpreting either paper gap as superiority.

Sessions and source fingerprints remain separate, without pooled mean/SD or significance claims; N=32 has no new selection. The runner fingerprint changed through a recorded log-loss tolerance correction, not a training-call change, but unrecorded runtime equivalence is not established. Two selections and conditional SD cannot establish a stable effect size or identify the cause of the paper gap.

## 4. Independent implementation comparison

On California/N=16, both implementations performed one selection and three conditional retrainings on the same T4, using the same sampled hyperparameter pool. Different RNG consumption means seed labels do not pair exact weights or batches; selected ensembles may differ.

| Implementation | Test RMSE, mean ± conditional SD | Main training, s | Retrainings total, s | Training total, s |
|---|---:|---:|---:|---:|
| Reference | 0.420049 ± 0.000512 | 81.37 | 124.75 | 206.13 |
| Own | 0.422246 ± 0.000486 | 97.17 | 119.97 | 217.14 |

The own implementation has mean RMSE higher by 0.002197, or approximately 0.523%, and total measured training time higher by 5.34%. It satisfies the preconfigured operational point limits of an RMSE gap no larger than 0.005 and a total-time ratio no larger than 1.10. These limits are not statistical equivalence or non-inferiority tests.

Initialization/RNG, tie handling and BF16 differences remain; this run does not isolate their effects. The reference ran first, so timing describes a fixed-order session. Different selected ensemble sizes affect parameters and inference latency. All six predictors passed independent CPU replay with archived source at absolute tolerance 1e−5.

## 5. Separate exploratory extensions

The following results are not additional independent replications of the main model-count study. They use our implementation on California and their own frozen protocols.

- **Activation, N=16:** nine full selections compare ReLU, GELU, and SiLU with three seeds. Mean test RMSE is 0.421892, 0.430354, and 0.431176, respectively. ReLU is better on validation and test and faster in all three paired comparisons. The shared hyperparameter sampler was not separately optimized for each activation, so this is not a universal ranking.
- **Width, N=16:** nine fresh selections compare 256, 384, and 512 with three seeds, including new width-384 controls. Mean paired changes from 384 are +0.195% RMSE, −40.1% training time, and −34.9% peak allocated memory for width 256; and −0.081%, +73.6%, and +44.5% for width 512. Both alternatives improve test RMSE in two of three seeds. Width 256 is a promising resource trade-off, while the small average improvement at 512 does not establish a compelling advantage.
- **Post-hoc compression:** 1/2/4-checkpoint subsets are selected from three saved ReLU ensembles without retraining. Four checkpoints retain 43.4% of the full logical parameters on average, with 0.720% higher test RMSE. This studies the already selected final pool, not the role of greedy selection over all original candidates.
- **N=2 pilot:** activation, width, and a parameter-matched single MLP were evaluated on MPS. Those observations are not pooled with N=16/T4. The N=16 large-single-network comparison is still unrun and remains a separate future block.

The new width-384 control reproduces the earlier activation ReLU test metrics at the same three seeds. These repeated seed labels do not create six independent selections. Parameters, checkpoints, physical padding, training effort, and inference latency are all kept distinct in the extension reports.

## 6. Reproducibility and limitations

The repository distinguishes three levels of evidence: recalculating metrics from stored predictions; replaying saved predictors with archived source and preprocessing; and reproducing the entire training run. They are not interchangeable.

| Artifact group | Preserved evidence | Limitation |
|---|---|---|
| Historical California T4 | Predictions, seven summaries, selection hashes; 21 test RMSEs checked; all four recorded source files recovered for the extra N=64/main-seed-0 run | No predictor weights or completion manifests. `run_multiseed.py` remains unrecovered for the six paired main-seed-10/20 runs; full model replay is unavailable |
| Historical Higgs T4 | Original ZIP, 15 completion manifests, nine evaluation records; all nine predictors replayed on CPU; all five recorded source files recovered with exact SHA-256 matches | Retraining from scratch is not established by a metric or inference check; original preprocessing parity with the paper remains unestablished |
| Comparison and newer extensions | Weights, predictions, source/environment snapshots, manifests, local reports, verified release assets | CPU replay establishes preserved inference behavior within tolerance, not identical training across platforms |

A fresh November 30 audit checked eight archives, recalculated 21 California RMSE values and nine Higgs accuracy/log-loss records, verified all ten summary means/SDs, and replayed all nine historical Higgs predictors on CPU. The maximum probability difference was 2.98e−7, with no changed argmax decisions. Repeating the audit from a clean checkout with only the original ZIP inputs produced four byte-identical output files. The first isolation check used an existing Python environment. A subsequent [fresh-environment check](../reproducibility_20261130/fresh_environment/README.md) installed the pinned requirements from PyPI into a new macOS arm64 Python 3.12.14 venv with no package cache, passed pip check, and reproduced the same four outputs byte-for-byte from clean commit e72dfb3. Both checks concern CPU analysis/inference, not retraining or a fresh CUDA installation. The [audit](../reproducibility_20261130/report.md) and [isolation evidence](../reproducibility_20261130/isolation_notes.md) record the exact boundary.

The [historical source recovery](../reproducibility_20261130/recovered_historical_sources/README.md) matched all five recorded Higgs source files. The runner was recovered by reversing only a log-loss tolerance edit, yielding the exact recorded SHA-256; its training call was unchanged. All four recorded files for California's extra N=64/seed-0 run were recovered. The missing `run_multiseed.py` concerns the six paired seed-10/20 runs. Historical ZIPs, weights and active runners were unchanged, and training was not repeated. Recorded-file identity does not establish recovery of unrecorded inputs; the stricter historical tolerance may reject cross-platform rounding.

The seed-10 Higgs ZIP passed local SHA-256, CRC, all 119 payload hashes and all 33 frozen-input checks. Ten completion manifests and the six-predictor grid were verified. Independent CPU replay used all 19,610 test rows; the maximum probability difference was 2.98e−7, below the fixed 1e−5 tolerance. These checks establish preserved inference behavior, not a new training reproduction.

Archive checksums and server-side publication verification guard against silent loss or replacement. Generated result directories are not ordinary Git blobs; the immutable ZIP assets are preserved in the private repository's releases, while compact evidence and reports are versioned. Access to the private repository is needed to obtain them.

Direct dependencies are pinned, but the root requirements file does not lock every transitive package. Archived environment snapshots are therefore part of the evidence. Cross-platform reconstruction of initial weights is checked only under matching platform and PyTorch conditions where specified; final saved predictions remain independently replayable within the documented tolerance.

The small number of independent selections, prior inspection of test data, reconstructed preprocessing, differing measurement boundaries, and missing historical California artifacts limit the conclusions. We do not infer significance from conditional SD, infer total GPU memory from allocator peaks, or infer equal compute from equal parameters.

## 7. Discussion: testable explanations for gaps

| Hypothesis | Test that would distinguish it | Evidence so far |
|---|---|---|
| Selection/retraining variability contributes to the paper-versus-project gap | Repeat complete selections at fixed N and preprocessing, keeping conditional seeds distinct | California has two paired selections with the same 16→64 direction. Verified Higgs gains are +0.3570 and +0.0374 percentage points at seeds 0 and 10. No cause is isolated. |
| Reconstructed preprocessing changes the metrics | Compare original author-preprocessing output/checksums and train with both under one fixed protocol | Train-only processing and file provenance are checked; exact author-preprocessing parity is unverified. |
| Implementation and selection behavior contribute to the gap | Same data/GPU comparison, then controlled ablations of RNG, ties, and arithmetic | The full own-versus-reference comparison measured +0.002197 RMSE for ours. CPU numerical probes exist; no single cause is established. |

The first and third explanations have partial empirical checks, not causal confirmation. The reduced two-dataset scope itself also prevents transferring a positive trend to the paper's complete benchmark. No statistical significance or equivalence claim follows from these small samples.

## 8. What was easy and what was difficult

Fixed numerical-feature splits and available reference code made the reduced experiment practical. Predictions allow metric recomputation; newer snapshots allow CPU replay. Difficulties included separating selections from retrainings, packed-model numerics, historical preservation and Colab transfers. A duplicate-driver incident was excluded from the clean comparison and an execution lock added. These project events do not establish individual unaided work.

## 9. Conclusions and remaining work

A larger initial pool can improve quality while substantially increasing time and memory. On Higgs, the verified N64−N16 gains are +0.3570 and +0.0374 percentage points for seeds 0 and 10: a repeated positive direction, but a roughly 9.5-fold difference in magnitude. The quality–cost trade-off varies across these observations; neither a stable gain nor statistical significance is established. The implementation comparison finds a small observed gap without proving equivalence.

The first seed-10 attempt lost runtime access because of Colab GPU limits; its outcome remains unknown. A retry completed N=16/64 at 15:07 Moscow on 30 November. Its archive is now preserved locally, and all six predictors passed independent CPU replay. The retry does not create another independent seed. The unchanged ZIP is [published in the private release](https://github.com/MilordEv/rs-tabPack/releases/tag/higgs-additional-2026-11-30); its server-reported size and SHA-256 match the local archive.

No further training is needed to close this pair. Another selection seed would require a separate budget; human review and final report formatting remain. The historical clean-checkout and fresh macOS CPU audits are separate from the new archive import and CPU replay. The large single-network comparison remains an extension requiring a fixed parameter target, validation-only tuning budget and measured time/memory.

## 10. Agent audit and disclosure

The recorded mode is agent-assisted. Codex agents assisted with code and verification tooling, experiment orchestration, artifact handling, analysis, and drafting; the team directed the scope. Tools include Python/PyTorch, NumPy, scikit-learn, Matplotlib, Colab, Git and GitHub CLI, plus local PDF extraction/rendering during this review. The reference implementation is pinned to `efc02e2b4d123bc9b4c54268fb758664de844138`; original reproduction runs use it. Own model/training modules do not import it, but were developed with access to it and reference tests. Borrowed-code provenance is recorded in `vendor/SOURCE.json`.

The audit records an incorrect earlier attribution of California RMSE 0.4233 to TabPack†, corrected to 0.4176; confused interpretations of checkpoint counts and conditional seeds were also clarified. Automated artifact checks distinguish generated results from unsupported notebook claims. Unresolved items include a strict CPU BF16 parity expected failure, tie-handling differences, missing historical California weights and the six paired runs' source runner, and exact preprocessing parity. This draft does not attribute any fix to manual human work without evidence.

`agent_logs/codex_text_export.json` contains 44 conversation turns from five fetched API pages as counted on November 30. This text-only export excludes tool calls, outputs and screenshots; it is not a complete current-session trace. The team must check coverage and update its record. Participants must review the code, protocol, conclusions and references, and confirm their contributions. Git authorship and AI drafts do not establish individual human effort. These reviews and complete disclosure are not claimed here.

## 11. Communication with the authors

No author correspondence is evidenced in the materials reviewed for this report. Contact is encouraged by the seminar (p. 11), not stated as a condition that an exchange must occur. Any actual exchange should be documented; none is invented here.

## Evidence and references

1. Yury Gorishniy, Akim Kotelnikov, Ivan Rubachev, and Artem Babenko. *TabPack: Efficient Hyperparameter Ensembles for Tabular Deep Learning*. Proceedings of the 43rd International Conference on Machine Learning, PMLR 306, 2026. Reviewed source: supplied arXiv:2607.05380v1 PDF, dated 6 July 2026 on p. 1. The title page itself contains this ICML/PMLR citation; no version conflict was found. [Publication link recorded by the project](https://proceedings.mlr.press/v306/gorishniy26a.html); the online landing page was not re-fetched in this review.
2. [California results and provenance](../../docs/CALIFORNIA_RESULTS.md); [Higgs results and provenance](../../docs/HIGGS_RESULTS.md); [Higgs protocol](../../docs/HIGGS_STUDY.md).
3. [Implementation comparison protocol](../../docs/COMPARISON_PROTOCOL.md) and [artifact-based report](../comparison_20261129/report.md).
4. [Activation report](../activation_20261129/report.md), [width report](../width_20261129/report.md), [compression report](../compression_20261129/report.md), and [N=2 pilot](../../docs/ARCHITECTURE_RESULTS.md).
5. [Archive catalogue and verification commands](../../results/archives/README.md), [experiment log](../../docs/EXPERIMENT_LOG.md), and [agent audit](../../docs/AGENT_AUDIT.md).
6. [Current remaining-work plan](../../docs/NEXT_STEPS.md). See [requirements review](requirements_review.md) for the verified seminar checklist and page references. The rendered draft has six pages; final MLRC-template compliance and human approval remain pending.
