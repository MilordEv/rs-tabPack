# Experiment log

## 14 December 2026 — TabPack vs. a single MLP

The [California Housing study](../reports/single_mlp_20261214/report.md) ran on
a Colab T4 with three fresh selections (10, 20, 30) and four MLP trials per
selection. All six test RMSEs were recomputed from predictions. Replaying the
saved weights on CPU gave a maximum absolute prediction difference of 9.54e-7.
The [verification record](../results/archives/single_mlp_20261214.json)
identifies the archive, software versions and selected trials.

## 16 November 2026: preparation and independent rerun

- The original [Colab notebook](https://colab.research.google.com/drive/1UbbcJ1SNbPizCaVSt0rrBaNcaBzhyvfY)
  contains the earlier Higgs code and its displayed summary. The old predictions
  and weights have not been recovered.
- The six historical California RMSE values were recomputed from the saved
  predictions and matched their recorded values.
- At the initial preparation stage, the 13 then-existing model and optimizer
  tests passed on CPU. The later November 16 suite ran 18 tests: 17 passed
  and one strict BF16 comparison was an expected failure, described below.
  Small CPU and Apple MPS smoke tests checked the new pipelines; smoke scores
  are not research results.
- A complete California run with 16 initial models, one selection seed (0) and
  three conditional retraining seeds (1, 2, 3) obtained test RMSE
  **0.423031 ± 0.001175** (population SD). Its artifacts are in
  `results/full-102cff9ce3bc13508dcc/` in this working copy. This is one
  selection, so it does not establish the effect of model count.
- That run used Apple MPS with `PYTORCH_ENABLE_MPS_FALLBACK=1`: the greedy
  selection's `nonzero_static` operation fell back to CPU. The stored MPS
  memory snapshots are not peaks. Its timing cannot be compared directly
  to the historical T4 measurements. Environment details and a `pip freeze`
  snapshot accompany the run.
- On the same MPS setup, 32 initial models and selection seed 0 produced
  **0.417247 ± 0.000775** across the three conditional retrainings. The
  checked run is `results/full-05641bd37330257caaa8/`; one selection per size
  is insufficient to establish a stable improvement.
- A separate T4 run with 64 initial models and selection seed 0 completed in
  the [working Colab copy](https://colab.research.google.com/drive/1_FdpYq68UfYHISGFjPMxKjaKzIOXJm8l):
  **0.416535 ± 0.001439**, main run 328.74 s, peak allocated 671.90 MiB.
  The notebook shows the saved summary; its archive is stored locally; its SHA-256 matches the Colab value and available prediction, selection-hash and summary checks pass. Do not mix T4 and MPS timings.
- The same working Colab displays completed selection-seed 10 results:
  16 models **0.421252 ± 0.001445**, 32 models **0.416717 ± 0.000693**,
  and 64 models **0.415851 ± 0.001180**, each with three conditional
  retrainings. The transferred archive has a matching SHA-256; available prediction, selection-hash and summary checks pass.
- The transferred archive also contains a complete selection-seed 20 series:
  16 models **0.421233 ± 0.000577**, 32 models **0.420048 ± 0.002692**,
  and 64 models **0.416543 ± 0.001401**, each with three conditional
  retrainings. Thus it contains seven configurations and two complete paired
  selection series, not three. Available predictions verify the metrics, but
  predictor weights, completion manifests and the exact `run_multiseed.py`
  source are absent.
- A separate Higgs Small T4 series completed for 16/32/64 candidates. Colab
  verification and the exact displayed accuracy, timing and archive hash are
  recorded in `docs/HIGGS_RESULTS.md` and `docs/HIGGS_EXPERIMENT_LOG.md`;
  the local archive SHA-256 matches; independent checks pass for 15 manifests, nine accuracies and three summaries. Three log-loss recomputations differ by at most 5.96e-8 and pass a 1e-7 absolute tolerance; the numerical cause was not established.

## 16 November 2026: activation extension on California Housing

The independent implementation was run with two initial base models, width
384, and the same sampled hyperparameters and seed for ReLU and GELU. Each row
is a separate full selection and training run on the predefined California
split. Selection used validation; RMSE below is on test. This is an extension
of the model-count question, not a reproduction of the paper's Figure 8.

| Selection seed | ReLU RMSE | GELU RMSE | GELU − ReLU | Selected checkpoints ReLU / GELU | Final logical parameters ReLU / GELU |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.426310 | 0.438767 | +0.012458 | 3 / 3 | 743,763 / 743,763 |
| 1 | 0.465405 | 0.469578 | +0.004173 | 5 / 7 | 190,005 / 266,007 |
| 2 | 0.438706 | 0.463690 | +0.024984 | 4 / 4 | 942,020 / 806,596 |

Mean test RMSE ± population SD (`ddof=0`) is **0.443473 ± 0.016313** for
ReLU and **0.457345 ± 0.013355** for GELU. The paired GELU−ReLU difference
is **+0.013872**, with sample SD **0.010477** (`ddof=1`, three pairs).
These results are exploratory: three seeds, two initial models and one dataset
are insufficient to establish a general activation ranking. The test set has
already been examined in the project. Different checkpoints from the same base
model may be selected, explaining why the final ensemble may contain more than
two members. Its final size and parameter count are outcomes of selection, not
fixed controls.

The runs used Apple MPS with `PYTORCH_ENABLE_MPS_FALLBACK=1`; GPU memory peaks
were not measured, and time cannot be directly compared with CUDA/T4. Results,
predictions, selected hyperparameters, model states and per-cell checksum
manifests are in `results/architecture/mps-two-model-activations/`. All six
prediction files were checked against their recorded RMSE. The SHA-256 of
`config.json` is `c2afaaebad710f8deea7cc0332ed6ee72b34ba25508e5c11e6b4dd131395f925`;
that of `summary.csv` is
`6dcba830eb1ed8fb0be5a8cd67a97ccd0b80e9c946cbf1b68d3ff6280ce71ee4`.
These results are included in the verified local results archive; generated
results directories are ignored by Git and must be preserved separately.

The same two-initial-model pilot also completed SiLU, widths 256/512 and a
parameter-matched single network. The complete paired table and protocol are
in `docs/ARCHITECTURE_RESULTS.md`; `docs/CALIFORNIA_RESULTS.md` separates
the independent architecture seeds from the conditional main-study seeds.
The 16/32 MPS main results and all completed local architecture outputs are
preserved in `results/archives/tabpack-verified-local-20261116-complete-architecture.zip`,
SHA-256 `0b03be703b922e29ce39f8eda0d2f296b1a37518c59ade4b3b9eceb9ba219940`.
It does not contain the remote Colab outputs.

### CPU numerical checks against the author implementation

At identical copied weights, three heterogeneous small ReLU models matched the
author's forward pass, gradients and three Muon/AdamW steps in the existing CPU
FP32 and BF16 tests (`tests/test_reference_parity.py`). A new comparison of
greedy selection agreed on 30 fixed random continuous candidate pools. This
does not establish full training parity: dropout sequences, stopping dynamics,
GPU backends and end-to-end quality and speed remain unverified.

Two limitations were found and have reproducible tests:

- Exact score ties are resolved differently. For zero target and candidate
  predictions `[[1, 2], [0, -3], [-2, -1], [-2, 3]]`, with maximum size 2,
  our greedy selection chooses indices `[0, 1]`; the author's chooses `[0, 2]`
  by the individual candidate score. Both ensembles have the same current
  validation RMSE, but different predictions can change later online selection.
  Whether this affected any completed experiment is unknown: saved histories
  contain selected member IDs and scores, but not the competing predictions
  or all candidate scores at each greedy step. They cannot establish whether
  the relevant ties occurred.
- On CPU with eight features, depths 1/3/2, widths 64/128/384 and embeddings
  8/16/32, identical starting weights and BF16 Muon, maximum parameter
  differences after steps 1, 2 and 3 were approximately `1.49e-8`, `1.49e-8`
  and `8.85e-6`; maximum gradient differences were `0`, `2.98e-8`, `2.98e-8`.
  A strict absolute tolerance of `2e-6` therefore fails at step 3. The test is
  marked expected failure pending investigation; the origin of the small gradient
  differences and their impact on full training remain open. No trainer was changed while
  the experiments were running.

  A follow-up CPU probe supports BF16 rounding sensitivity as the immediate
  mechanism in this particular case. At step 3, Muon inputs differed by at most
  `1.16e-9` in FP32, but casting to BF16 produced four unequal entries in the
  first backbone matrix and one in the second; the third had none. When the
  same gradient tensor was supplied to both optimizers before every step, the
  maximum weight difference remained `1.49e-8` throughout all three steps.
  This does not prove an effect on final scores or full-run equivalence; the
  corresponding MPS and CUDA behavior has not been checked by this probe.

Further outputs should be added here only after their saved predictions and
summaries have been checked. The independent multi-selection and architecture
studies are exploratory and should report paired selection-level results.


## 29 November 2026: documentation reconciliation

The README, agent audit and result documentation now distinguish the historical
checkpoint results, the verified November 16 T4 series, and the N=2 architecture
pilot. The four preservation archives were published in the private GitHub
release `experiment-block-2026-11-16`; checksums and download instructions are
tracked in `results/archives/`. Earlier claims that the new Higgs artifacts
were not checked locally have been corrected. This documentation update did
not run training or modify any historical metrics. The presentation is outside
the scope of this update. New own-versus-author GPU results require a separate
execution record after their artifacts are verified.


## 29 November 2026: completed and locally verified same-GPU comparison

The clean full run on Tesla T4 (PyTorch 2.7.1+cu126), started around 16:44 UTC,
completed main selection plus three conditional retrainings for each of two
implementations. Shared settings: California full splits, 16 candidates,
preprocessing/HP seed 0, and nominal retraining labels 1–3. The initial
duplicate-driver attempt was stopped and its measurements excluded.

The GPU verifier checked six prediction files and replayed the saved
predictors. Author RMSE was **0.420049 ± 0.000512**, own RMSE
**0.422246 ± 0.000486** (population SD). The mean gap was +0.002197;
total measured time was 206.13 s versus 217.14 s (ratio 1.05344). These satisfy
the preconfigured operational point limits, not statistical equivalence.
`docs/COMPARISON_RESULTS.md` records costs, ensemble sizes and limitations.

The user downloaded `tabpack-comparison-20261129-verified.zip`; it is preserved
locally at `results/archives/tabpack-comparison-20261129-verified.zip` and
extracted under `results/comparison/imported-20261129/`. Local checks confirmed
110,826,215 bytes, SHA-256
`085ab8eab33f7048a7f3cf310584dd22f9dfc7bb130d4a5a903676b38f9497c0`
matching Colab, and valid CRC for all 233 ZIP entries. The unchanged archive
is now published in the private
[comparison-block-2026-11-29 release](https://github.com/MilordEv/rs-tabPack/releases/tag/comparison-block-2026-11-29).
The server-reported asset digest and size match these local values.

The local CPU verifier passed at 17:38:20.771328 UTC using archived source:
10 completion manifests, 21 source files, 8 canonical data files and all six
prediction files checked. RMSEs recomputed from saved arrays matched exactly.
CPU inference replay differed by at most `9.5367431640625e-7` per prediction
(tolerance `1e-5`), with maximum absolute RMSE delta `3.517670710273535e-9`.
GPU replay had maximum difference 0. Neither check is a fresh full training
replication.

`reports/comparison_20261129/report.md` is the final local artifact-based
report. The separately labelled UI-observation report in
`reports/comparison_20261129_ui/` is retained with a superseded notice for
historical provenance. The presentation was not changed.


## 29 November 2026: publication and activation-study start

The comparison implementation, verified results and documentation were pushed
to `main` at commit `4d55fffcfce368cb74fbf62a45d34632a987c5d6`. The
[comparison release](https://github.com/MilordEv/rs-tabPack/releases/tag/comparison-block-2026-11-29) was published with
`draft=false`; its `tabpack-comparison-20261129-verified.zip` asset is
110,826,215 bytes and has server digest
`sha256:085ab8eab33f7048a7f3cf310584dd22f9dfc7bb130d4a5a903676b38f9497c0`.
These match the independently checked local archive. The November 16 release
and its original manifest remain separate.

The new activation implementation was pushed at `a15afc7`. Its full study
started around **18:05:43 UTC (21:05:43 Moscow)**: California, N=16, width 384,
ReLU/GELU/SiLU, three full selections at seeds 10/20/30 per activation,
rotated order and no conditional retraining. The fixed design is in
`docs/ACTIVATION_PROTOCOL.md`; the standalone notebook is
`notebooks/TabPack_activation_study.ipynb`.

Local checks ran 35 tests: 34 passed and the known strict BF16 parity check
was an expected failure. The Colab preflight ran nine activation-study tests,
all passing. These are technical checks; no full activation result or
conclusion is asserted by this start record. The presentation was not changed.


## 29 November 2026: nine activation selections completed and GPU verified

All nine full N=16 activation trainings completed: California, own implementation,
width 384, ReLU/GELU/SiLU, selection seeds 10/20/30, no conditional retraining.
The full training stage took 1531.9225 seconds. Mean test RMSE ± population SD
was 0.421892 ± 0.003383 (ReLU), 0.430354 ± 0.001945 (GELU), and
0.431176 ± 0.001048 (SiLU). Both alternatives had higher validation/test RMSE
and longer training time in all three paired seeds. Mean paired test gaps were
+0.008461 (GELU−ReLU) and +0.009284 (SiLU−ReLU). These are exploratory
observations under the fixed common HP sampler, not a general superiority claim.

GPU verification passed for nine models and 18 validation/test prediction
arrays; maximum inference replay difference was 0. The report initially failed
because an inherited matplotlib inline backend was unavailable in the isolated
venv. The report script now selects Agg before importing matplotlib; report
generation then succeeded without retraining.

The archive `/content/tabpack-activation-20261129-verified.zip` was created in
Colab: 113537786 bytes, SHA-256
`fd27232b6ba5b5e3e9408cb27c23ded90c347b333417a56586a43e8b4e71ece0`.
At this record's creation, local preservation, independent local verification
and publication of the activation archive are pending confirmation. The block
is not yet claimed closed under the protocol's preservation requirements.
`docs/ACTIVATION_RESULTS.md` records quality, cost, selected-checkpoint diversity
and limitations. The expected local report path after import is
`reports/activation_20261129/report.md`. The presentation was not changed.


### Activation archive: local preservation and CPU verification

The unchanged activation archive is now preserved at
`results/archives/tabpack-activation-20261129-verified.zip` and extracted under
`results/activation/imported-20261129/`. Its 113537786-byte size and SHA-256
`fd27232b6ba5b5e3e9408cb27c23ded90c347b333417a56586a43e8b4e71ece0`
match Colab; all 250 ZIP entries passed CRC validation.

Independent CPU verification passed for nine models and 18 validation/test
arrays, with 22 source files and eight data files checked. Maximum ensemble
prediction difference was `1.430511474609375e-6`; maximum member prediction
difference was `5.9604644775390625e-6`, both within the fixed `1e-5`
tolerance. Maximum RMSE change was `7.208547481152294e-9`. This is saved-model
replay, not a new full training replication. The local artifact-based report
is `reports/activation_20261129/report.md`. At this local-verification stage,
archive publication was still pending; the subsequent publication record
below supersedes that status. The earlier pending-preservation record above
also describes a previous stage.


### Activation block: release published and completion criteria satisfied

GitHub API confirmed the private
[activation-block-2026-11-29 release](https://github.com/MilordEv/rs-tabPack/releases/tag/activation-block-2026-11-29) with `draft=false` and target
commit `ff0f4eeb5bdb4ddf2a7d29a8c26cfd6c00fd3df5`. Its
`tabpack-activation-20261129-verified.zip` asset has `state=uploaded`,
size 113537786 bytes and digest
`sha256:fd27232b6ba5b5e3e9408cb27c23ded90c347b333417a56586a43e8b4e71ece0`.
Both match the independently verified local archive.

All criteria for this activation block are complete: nine full selections,
GPU and independent CPU artifact checks/replay, local preservation, an
artifact-based report with all seeds and plots, and verified remote archive
publication. This closes only the specified N=16 activation extension.
N=16 width, single-network and other additional hypotheses were not run or
closed by this block. The presentation was not changed.


## 29 November 2026: post-hoc compression computed and locally verified

The pre-fixed `docs/COMPRESSION_PROTOCOL.md` was applied to the three saved
ReLU predictors from the completed N=16 activation study. Parent selection
seeds 10/20/30 contain 10/6/17 final checkpoints. Exact sizes 1/2/4/full give
12 conditions; no training or weight updates were performed. Offline greedy
selection uses only validation predictions and persists all selections before
test evaluation. It does not revisit the original 16-candidate pool.

Mean test RMSE at sizes 1/2/4/full is 0.436338 / 0.435176 / 0.424936 /
0.421892. Mean relative degradation is +3.420% / +3.150% / +0.720% / 0%.
Four checkpoints retain mean 43.4% of logical parameters and 42.6% of file
size, calculated as averages of within-seed ratios. Their individual test
RMSE changes are +0.823%, +0.395% and +0.942%. The validation-only 1% rule
chooses size 4 for seeds 10/20 and full for seed 30; K=4 has +1.072%
validation degradation on seed 30, so test outcomes did not override it.

Actual reduced predictors were exported; full parents retain their original
packing and subsets use minimal shape bounds. Independent CPU verification
passed: 12 conditions, 24 validation/test prediction arrays, 102 manifest
files, independently recomputed selections/policy, canonical labels and
exported checkpoint weights. Maximum ensemble replay difference is
1.1920929e-6 at fixed tolerance 1e-5. Fingerprint:
`fbfe4d3cf76619f085ebf4371812b626d8078e99021b9b2a140406d4a62a7636`.
Artifacts are in `results/compression/20261129-cpu/`; report/plots and compact
evidence are in `reports/compression_20261129/`.

At this record's creation, the local study and independent verification are
complete; separate archive publication is still pending. This does not yet
claim closure of the publication criterion. Inference latency and GPU peak
memory were not measured, and prior training cost is not recovered. The
analysis is exploratory on three already selected ensembles, with reused
validation and historically inspected test. No other hypothesis or
presentation work was included.


### Compression archive publication completed

The self-contained ZIP (65,150,312 bytes, 122 entries) passed CRC and all
121 payload hashes. After isolated extraction, all 12 predictors and 24
validation/test arrays replayed using archived source/data only. Seven report,
table and plot outputs regenerated byte-identically. The private GitHub
release `compression-block-2026-11-29` targets commit `9236fce8e983f464e6234be9dbafd27fd25fccb7`.
The API confirmed draft=false, uploaded asset state and matching size/SHA-256:
`654e93d0dafaf04c673d930d4d6754c907c436a513ec828b49510c81f9370a4a`.
All completion criteria of this bounded compression study are now satisfied.

## November 29–30: N=16 width grid completed on T4; delivery pending

Nine fresh full selections completed for ReLU widths 256/384/512 at pool
seeds 10/20/30 on one Tesla T4. Full-stage elapsed time was 1115.016 seconds.
The job finished at 2026-11-29 21:00:56 UTC (November 30, 00:00:56 Moscow).
GPU verification replayed all nine models and 18 validation/test arrays,
including individual checkpoints, with zero maximum discrepancy. It also
reconstructed all nine initialization hashes in the original environment.

Mean test RMSE is 0.422705 / 0.421892 / 0.421535 for 256/384/512.
Relative to fresh width-384 controls, mean paired changes for 256 are
+0.195% RMSE, -40.1% training time and -34.9% peak allocated memory.
For 512 they are -0.081%, +73.6% and +44.5%. Both alternatives improve
test RMSE in two of three seeds, and worsen it on seed 20. The historical
N=2 width-256 3/3 trend was not reproduced as a consistent improvement;
device and seed differences prevent attributing that change solely to N.

These metrics were read from the completed Colab output, copied locally and
checked against its canonical compact-record SHA-256
`bb6727aea505f8f8f153ad29df7080de070426ac3cf4335798fd3afa095853dc`.
The preliminary report and plots under `reports/width_20261129_remote/`
explicitly distinguish this check from local model replay. New width-384
test metrics equal the historical activation ReLU metrics exactly, but those
runs are not pooled into six independent observations.

Colab produced `tabpack-width-20261129-t4-verified.zip`, 129,882,724 bytes,
251 entries, CRC passed, SHA-256
`fa631730e69cd08441cdaeed091c05172831d8fe3b1b739a2ee969ede32f8a47`.
The whole ZIP has not been transferred locally. Local SHA-256/CPU replay and
GitHub archive publication remain pending; the entire block is therefore
not yet closed under its protocol. No presentation, Higgs or single-network
experiment was included. See `docs/WIDTH_RESULTS.md` for the exact next step.


## 2026-11-30 — Width archive received and independently verified

The user supplied `tabpack-width-20261129-t4-verified.zip`. Import preserved
its exact bytes as `results/archives/tabpack-width-20261129-verified.zip`:
129,882,724 bytes; SHA-256
`fa631730e69cd08441cdaeed091c05172831d8fe3b1b739a2ee969ede32f8a47`.
CRC, safe paths and exact hash coverage passed (251 entries, 250 payload files).
Independent archived-code CPU replay passed for nine predictors / 18 split
arrays. Maximum ensemble/member differences were 9.5367431640625e-7 /
2.1457672119140625e-6, below the unchanged 1e-5 tolerance. Maximum RMSE
difference was 6.644856664905774e-9. Cross-platform initialization hash checks
were explicitly skipped on macOS; all nine passed in the original GPU environment.
The final report was rebuilt under `reports/width_20261129`; an independent
agent checked 135/135 preliminary numeric fields, nine unique-model counts
and both figures against the archive. No scientific source, protocol, original
ZIP or presentation was changed. Archive publication remains the final step.


### Width publication verified — 2026-11-30

The unchanged archive is published in the private [width release](https://github.com/MilordEv/rs-tabPack/releases/tag/width-block-2026-11-29),
targeting result commit `a0154cb9fd04b058c80119559d6be095058746a7`. GitHub API readback confirmed
`draft=false`, asset `state=uploaded`, 129,882,724 bytes and server digest
`sha256:fa631730e69cd08441cdaeed091c05172831d8fe3b1b739a2ee969ede32f8a47` matching the local ZIP. Publication evidence is recorded in
`results/archives/width_20261129.json`. The width block now meets its completion
criteria: full runs, GPU replay, local preservation, independent CPU replay,
final analysis and verified remote archival. Earlier pending entries describe
historical stages and are superseded by this entry. The N=16 single-network
experiment remains outside this completed block.


## 2026-11-30 — Main-study consolidation and bounded Higgs follow-up

A separate clean-copy audit checked eight published archives, 21 California
RMSEs, nine Higgs accuracy/log-loss records, 15 Higgs completion manifests and
all ten mean/SD summaries. All nine historical Higgs predictors were replayed
on CPU from archived weights/preprocessing and pinned vendor, with maximum
probability difference 2.980232238769531e-7 and zero changed argmax labels.
A fresh macOS arm64 Python venv installed pinned dependencies from PyPI with
no system-site packages or wheel cache; pip check passed and all four audit
outputs matched the prior isolated run byte-for-byte. This is inference and
analysis reproducibility, not repeated training; missing historical California
weights and runner remain missing. Evidence: reports/reproducibility_20261130/.

The consolidated Russian report, graph and English six-page PDF draft were
prepared and checked against the exact supplied paper/seminar PDFs. Source
requirements, gaps, borrowed implementation and incomplete agent-log coverage
are explicit in reports/main_summary_20261130/requirements_review.md. Human
contribution review and final MLRC formatting remain outstanding. No
presentation changes or messages to the authors were made.

The additional Higgs pair uses N16/N64, main seed 10, conditional seeds1/2/3.
The source was frozen in 7213e6744add93d837a2678fed9f8982f6b961e3. Colab
allocation initially stalled; T4 became available around 09:10 UTC. Before any
new full-training result was inspected, the latest-start cutoff was moved
from 09:10 to 09:15; the hard driver deadline is 09:53, within the user's hour
ending 09:55. The decision is saved with the run. GPU smoke and predictor replay
passed; full N16 started 09:13:33 UTC. Launch is not a completed result. Current
execution metadata: results/archives/higgs_additional_execution_20261130.json.
The prepared deterministic input ZIP and actual uploaded ZIP differ only in
ZIP metadata; all 33 payload source/data files match exactly.


## 2026-11-30 — Higgs retry completed on GPU; local transfer pending

After access was restored, a fresh T4 session repeated the same main seed10,
N16/N64 and conditional seeds1/2/3. It is not a third independent seed.
All 33 frozen input files matched before launch. The driver ran from
11:34:32 UTC to 12:07:11 UTC, exited0, completed both selections/retrainings
and replayed all six predictors on GPU. N16/N64 stage durations were
638.0667/1302.1233 seconds, including their runner overhead.

Colab packaged120 entries (87,077,062 bytes), CRC passed, SHA256
`1c2f66383aa213519497971f6e6b7782572a10114c65d7851d14ffbcdf0bdc49`.
Both files.download and Files-panel Download produced no local file.
The exact archive remains in Colab, including a hash-checked copy at
/content/tabpack-higgs-additional-20261130-verified.zip for manual download.
Drive was not mounted and permissions were not broadened.

Visible summary metrics were preserved separately under
reports/higgs_additional_20261130_ui/; means and conditional SD were
recomputed locally from those six displayed evaluation rows. They indicate
N64-N16 accuracy +0.0374 percentage points, smaller than historical+0.3570.
This is UI evidence, not a local archive/predictor verification; it is not
included in the primary verified aggregate. The original failed attempt
remains recorded unchanged. Local replay, final analysis and release-asset
publication await transfer. No presentation or large-MLP changes were made.

The retry notebook now accepts a Files-panel input with the same hash/path
checks; both upload branches were exercised against the frozen archive.
A separate reviewer found no material issue. The summary renderer is ready
for the importer's verified analysis.json, retaining historical output
byte-identically when that input is absent. The PDF renderer now respects
local Markdown image paths instead of always substituting the original chart.


## 2026-11-30 — Higgs follow-up preserved, independently verified and published

The user supplied tabpack-higgs-additional-20261130-verified.zip. Its trusted
SHA-256 matched the Colab record; the importer preserved the original bytes,
checked120 ZIP entries/119 payload hashes and33 frozen source/data files,
validated all completion manifests and replayed all6 predictors on local CPU.
The largest probability difference was2.980232238769531e-7, below1e-5.
The previous UI-only metrics agree with the archived summaries; independent
local replay establishes the stronger evidence boundary used by the final report.

The unchanged87077062-byte ZIP is published in the private release
https://github.com/MilordEv/rs-tabPack/releases/tag/higgs-additional-2026-11-30
at result commit fa9ffd8b7f9a2393ff4046e9d055e6053669bd1e. GitHub API readback
confirmed draft=false, uploaded state and matching size/SHA-256. Metadata:
results/archives/higgs_additional_20261130.json (complete; no pending steps).

N64-N16 accuracy is+0.0374 percentage points at selection seed10, compared
with historical+0.3570 at seed0. Main time3.603x, total training2.052x and
main peak allocated3.888x. The series remain separate by provenance; no
pooled SD or significance claim is made. The consolidated report, figures,
English PDF and project status were updated. This bounded follow-up block
is complete; no further training is required to close it. Human review and
the separate large-single-MLP experiment remain distinct. Presentation unchanged.
