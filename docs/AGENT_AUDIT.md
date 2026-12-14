# Agent audit

## 14 December 2026 — Single MLP comparison

The team chose the experiment and launched the Colab run. Codex packaged
the existing training code and data in a standalone notebook, checked the
downloaded archive, recalculated the metrics, replayed six predictors on
CPU and prepared the [results](../reports/single_mlp_20261214/report.md).

## Earlier work

Updated 29 November 2026 to reflect the verified November 16 block and the
completed same-GPU comparison. Its archive is preserved locally, SHA-256 and
ZIP integrity checked, and all six saved predictors replayed successfully on
CPU using archived source. The unchanged archive is published in the private
[November 29 comparison release](https://github.com/MilordEv/rs-tabPack/releases/tag/comparison-block-2026-11-29);
its server-reported SHA-256 and size match the local copy.

## Scope of AI assistance and borrowed code

The project used Codex in an agent-assisted workflow: the agent prepared and
revised experiment code, notebooks, analysis, documentation and presentation
materials, while the team steered scope and requested checks. The presentation
is outside the current November 29 update scope. The original reproduction
uses the authors' TabPack implementation pinned in `vendor/SOURCE.json` to
commit `efc02e2b4d123bc9b4c54268fb758664de844138`.

The project's own architecture/optimizer and training/ensemble modules are
`src/tabpack_own.py` and `src/own_training.py`. They do not import the authors'
implementation. The author code was studied during implementation and is used
as the reference in comparison runs and numerical tests. This is **not a
clean-room reimplementation** and the project remains Tier 3.

Git identifies authors of committed packages, not personal hours or unaided
human contributions. Recent agent-assisted work must not automatically be
assigned to either participant. `agent_logs/` contains a text-only conversation
export, not a complete tool trace; the team still needs to finalize its human
contribution and AI-use statement.

## Verified experimental evidence

- **California T4:** seven configurations — selection seeds 10 and 20 at
  16/32/64 candidates, plus selection seed 0 at 64. All 21 recorded test RMSEs
  were recomputed from predictions, and seven selection hashes and seven
  summaries checked. This is two complete paired selection series, not three.
- **Higgs T4:** a fresh 16/32/64 series with one selection seed per size and
  three conditional retrainings. Independent local checks passed for 15
  completion manifests, nine saved prediction accuracies and three summaries.
  This evidence is separate from the older transcribed Higgs checkpoint result.
- **Architecture pilot:** California, two initial candidates, three independent
  paired seeds, own implementation on Apple MPS. It covers ReLU/GELU/SiLU,
  widths 256/384/512 and a parameter-matched single network. The block review
  checked 21 prediction files representing 18 unique variant/seed results and
  27 cell manifests. These experiments are completed at N=2, but do not establish
  behavior at N=16/32/64.
- Four preservation ZIPs are available in the private repository's
  [November 16 release](https://github.com/MilordEv/rs-tabPack/releases/tag/experiment-block-2026-11-16).
  Their byte sizes and server SHA-256 digests matched local files at publication.
  Download instructions and checksums are in `results/archives/README.md`.

See `docs/CALIFORNIA_RESULTS.md`, `docs/HIGGS_RESULTS.md`,
`docs/ARCHITECTURE_RESULTS.md` and `reports/block_review_20261116/analysis.json`.
These checks support the recorded metrics; they are not a claim that every
historical training run can be reconstructed exactly.

## Implementation checks and unresolved differences

The recorded November 16 test run executed **18 tests: 17 passed and one was
an expected failure**. The November 29 comparison-stage local suite expanded
to 26 tests: **25 passed and one expected failure**. Its clean Colab source
snapshot ran 25 tests: **24 passed and one expected failure**; it did not
contain the later execution-lock test. The subsequent activation-study local
suite ran **35 tests: 34 passed and one expected failure**; the Colab
activation preflight ran nine tests, all passing. These are distinct source
snapshots and test counts. The checks cover packed/exported prediction agreement,
gradient and input independence, stopped-model freezing, checkpoint selection,
parameter counts and numerical comparisons against the pinned reference.

- Small CPU FP32 and BF16 forward/update tests passed at copied weights.
- Greedy selection agreed on 30 fixed random continuous candidate pools.
  Exact score ties are known to resolve differently: a documented example
  selects `[0, 1]` in our implementation and `[0, 2]` in the reference.
  Equal validation scores can still yield different predictions and later
  selection trajectories. Whether ties affected completed runs is unknown.
- At realistic California dimensions, the CPU BF16 comparison differs by up
  to approximately `8.85e-6` after three optimizer steps, exceeding the strict
  `2e-6` test tolerance. This is the expected failure. A follow-up probe with
  identical supplied gradients reduced the difference to about `1.49e-8`;
  this does not establish complete training equivalence or the effect on scores.
- The November 16 block did not contain a full same-GPU comparison. On
  November 29, eight training stages on T4 and verification of six prediction
  files completed. Mean RMSE was 0.420049 for the author implementation and
  0.422246 for ours; total training-time ratio was 1.05344. The operational
  point checks pass, but statistical/numerical equivalence is not established.
  The downloaded archive is now preserved and independently verified locally,
  including CPU inference replay; see `COMPARISON_RESULTS.md`.

## Corrections and reproducibility limits

- An earlier reading attributed California RMSE 0.4233 ± 0.0024 to TabPack†;
  that value belongs to MLP† HPE. The TabPack† reference is 0.4176 ± 0.0028
  in paper Table 14. Different preprocessing, seed counts and hardware limit
  direct comparison with the authors' numbers.
- Ensemble selection considers current model states and retained states from
  the previous ensemble. A selected ensemble can contain several checkpoints
  from the same base model; its size can exceed the initial candidate count.
- The original collaborator notebook lacked outputs supporting its claimed
  CPU runs. Those claims were not treated as experimental evidence.
- The older Higgs summary is a transcription without recovered historical
  predictions or weights. It must not be confused with the separately preserved
  and locally verified November 16 T4 series.
- Three Higgs log-loss recomputations differ by at most `5.96e-8`. The runner
  now uses absolute tolerance `1e-7` for float32 probabilities, while retaining
  `1e-12` for float64. Historical metrics were not changed; the precise cause
  of the discrepancy was not established.
- The November 16 California T4 scale archive lacks predictor weights, completion manifests and the exact
  historical `run_multiseed.py` source. A current replacement runner is not
  the missing historical source. Prediction checks do not recover those files.
- Exact agreement with the authors' original preprocessing is not established.
  Direct dependencies are pinned, but a complete transitive lock is not yet
  part of the repository.
- MPS CPU fallback prevents treating its times as GPU-only measurements;
  available MPS memory snapshots are not peak memory. MPS and T4 times must
  not be compared directly. A parameter-matched single network is not matched
  for tuning budget, wall time, physical padding or memory.
- Repeated inspection of the same test set makes the architecture study
  exploratory. Conditional retraining SD is not uncertainty across independent
  ensemble selections, and three paired seeds do not establish equivalence.

The earlier proposed 44% experimental remainder and 45–70 person-hour estimate
were withdrawn because they counted an unagreed N=16 architecture expansion as
unfinished work. The uncommitted contribution-plan draft is not an agreed
assignment or a measurement of individual effort.


## November 29 execution incident

The Colab UI started duplicate drivers during the initial comparison attempt.
Both were stopped, and the affected measurements were moved to
`interrupted_duplicate_attempt` and excluded from the comparison. Before the
clean rerun at approximately 16:44 UTC, `nvidia-smi` showed no GPU processes.
The current runner now uses an `fcntl` execution lock to reject another driver
in the same checkout. This guards that specific duplicate-process failure;
it does not establish that unrelated workloads cannot use the GPU. Only the
clean rerun contributes to the measured result table. It passed GPU verification.
The user subsequently downloaded the archive; local SHA-256/ZIP verification
and CPU replay then passed. The earlier UI-observation report is retained with
a superseded notice rather than presented as the final artifact-based report.


The comparison's saved timing-boundary shorthand says "excludes artifact I/O".
Progress printing and `Tee.flush` occur inside the measured interval, so the
accurate interpretation is: excludes preprocessing and post-training
result/model serialization; includes per-epoch progress logging. Historical
run configuration bytes are retained unchanged, and the result documentation
clarifies this boundary rather than rewriting provenance.


The locally preserved November 29 archive is
`results/archives/tabpack-comparison-20261129-verified.zip` (110,826,215 bytes;
SHA-256 `085ab8eab33f7048a7f3cf310584dd22f9dfc7bb130d4a5a903676b38f9497c0`).
All 233 ZIP entries passed CRC checking. Local verification checked 10
completion manifests, 21 source files, 8 data files and all 6 prediction files.
Saved-array RMSEs matched; CPU replay differed from GPU predictions by at most
`9.5367431640625e-7` (tolerance `1e-5`), with maximum absolute RMSE change
`3.517670710273535e-9`. GPU replay had zero maximum difference. These are
inference checks of preserved weights, not a new full training replication.
The comparison code/report package was pushed to `main` at commit
`4d55fffcfce368cb74fbf62a45d34632a987c5d6`. The unchanged archive was then
published in [comparison-block-2026-11-29](https://github.com/MilordEv/rs-tabPack/releases/tag/comparison-block-2026-11-29)
with draft status false. The asset size and server SHA-256 matched the local
file. The separate activation-study implementation was pushed at `a15afc7`;
its full run was in progress from approximately 18:05:43 UTC. Passing
activation preflight tests is not a claim of completed experimental results.

## Activation block: full training completed on November 29

All nine full selections (California, own implementation, N=16, width 384,
ReLU/GELU/SiLU, seeds 10/20/30) completed on the same T4. The full stage took
1531.9225 seconds. GPU verification replayed nine saved predictors on both
validation and test, including every selected checkpoint: 18 split arrays,
with zero maximum replay difference. No training was repeated after viewing
the test results. This block evaluates full selections directly, without
conditional retrainings.

The report initially failed because Colab exported an inline Matplotlib
backend absent from the isolated venv. The reporting script now sets
`MPLBACKEND=Agg` before importing Matplotlib. An existing-smoke subprocess
test with an invalid inherited backend passed, and the embedded notebook
sources were rebuilt and checked. Only reporting was rerun on Colab; the
training source snapshot and experimental artifacts were unchanged. The
original failure and successful recovery are retained in the logs/status.
The correction was pushed at `1586bb4`.

The completed archive is 113,537,786 bytes with SHA-256
`fd27232b6ba5b5e3e9408cb27c23ded90c347b333417a56586a43e8b4e71ece0`.
Standard `files.download` did not produce a local Downloads file, and browser
control was handed to the user for a manual download. The user subsequently
provided the archive. Its SHA-256 and size matched Colab, and all 250 ZIP
entries passed CRC checks. It was preserved unchanged under `results/archives`
and extracted separately into `results/activation/imported-20261129`.
Google Drive was not mounted. Independent CPU verification passed for all
nine predictors and 18 validation/test split arrays, including every selected
checkpoint. It checked 22 source files and 8 canonical data files. Maximum
CPU replay differences were `1.430511474609375e-6` for ensemble predictions
and `5.9604644775390625e-6` for checkpoint predictions, below the fixed `1e-5`
tolerance; maximum RMSE change was `7.208547481152294e-9`. The local report and
plots were regenerated from these verified artifacts. The unchanged ZIP
contains GPU verification; additional CPU evidence is preserved in the Git
report directory. The unchanged archive was then published in the private
[activation-block-2026-11-29 release](https://github.com/MilordEv/rs-tabPack/releases/tag/activation-block-2026-11-29).
GitHub API confirmed `draft=false`, asset `state=uploaded`, size 113,537,786
bytes and a server SHA-256 identical to the local file. The release targets
`ff0f4eeb5bdb4ddf2a7d29a8c26cfd6c00fd3df5`, which contains the local report
and CPU evidence. All activation-block completion criteria are satisfied;
this does not close the separate width or large-single-network hypotheses.
See `results/archives/activation_20261129.json` and
`docs/ACTIVATION_RESULTS.md` for this explicitly scoped status.


## Post-hoc compression block completed on November 29

The user authorized a bounded one-hour continuation. The scope was frozen
in protocol commit `39376b2` before evaluation: California ReLU, the three
existing N=16 parent selections, exact subset sizes 1/2/4/full. Three agents
prepared the runner/tests, independent verifier/report, and protocol/results
documentation; the orchestrator reviewed, executed and integrated the work.
No training, Colab session, presentation edits or unrelated hypotheses were
added. Untracked CONTRIBUTIONS_AND_PLAN.md and NEXT_STEPS.md were preserved.

Eight tests passed before execution. Selection decisions for every seed were
saved before test-array evaluation. All 12 reduced/full predictors were
exported with original checkpoint weights. Independent verification checked
102 manifest files, exact checkpoint tensors, canonical labels, greedy paths,
parameter counts and 24 validation/test arrays. Maximum ensemble replay
difference was 1.1920928955078125e-6; maximum checkpoint replay difference
was 2.6226043701171875e-6, below the fixed tolerance 1e-5.

K=4 yielded mean test RMSE 0.424936 vs full 0.421892, mean paired relative
degradation +0.720%, and mean retained logical parameters 43.4%.
The frozen validation-only policy selected 4/4/full, with mean paired test
degradation +0.406% and retained logical parameters 68.4%. These are
exploratory observations, not proof of equivalence. Latency and GPU memory
were not measured, and past training costs are unchanged.

The 65,150,312-byte archive passed CRC for 122 entries and 121 per-file hashes.
An isolated extraction replayed all models with archived source/data; seven
regenerated report/table/plot files were byte-identical. Additional isolated
verification is committed separately; the ZIP was not altered after packaging.
Code, results and evidence were published at `9236fce8e983f464e6234be9dbafd27fd25fccb7`.
The private release is
[compression-block-2026-11-29](https://github.com/MilordEv/rs-tabPack/releases/tag/compression-block-2026-11-29).
GitHub confirmed draft=false, uploaded asset state and matching size/SHA-256
`654e93d0dafaf04c673d930d4d6754c907c436a513ec828b49510c81f9370a4a`.
See results/archives/compression_20261129.json for machine-readable evidence.
This closes only the specified post-hoc compression block.

## N=16 width extension: preparation and launch on November 29

After the user asked to continue, a separate width block was selected:
California Housing, ReLU, widths 256/384/512, selection seeds 10/20/30,
16 initial candidates and nine fresh full selections including all width-384
controls. Historical activation measurements are not pooled with these runs.
The frozen protocol and execution pipeline were committed at
`b524a557caf0336ec9266fd37bfd8fcf60097723` before full training began and
published while the full job was running.

Three agents prepared the runner/notebook, independent verification/report,
and protocol review. Eight tests passed. A local CPU smoke completed all nine
reduced conditions and replayed all 18 validation/test arrays. The first
smoke preceded a portability correction and is preserved separately; neither
smoke is a full scientific result. The final smoke passed with the corrected
pipeline. Its graphics were inspected; smoke-only wording imperfections are
not used as scientific findings.

Before full training, verification found that Linux and macOS initial-weight
hashes differ under the same nominal seed. The verification now reconstructs
initial hashes strictly only with matching OS, processor architecture and
PyTorch version, recording skips explicitly. Initial/final parameter counts
and replay of the actual final models remain mandatory on both platforms.
This correction was made before full training, not in response to test RMSE.

Colab supplied a new Tesla T4 runtime. The isolated environment uses Python
3.13, torch 2.7.1+cu126, numpy 2.2.6, scikit-learn 1.6.1 and matplotlib 3.11.2.
The uploaded 694,091-byte input bundle contains 42 files and has SHA-256
`8dfc90d8042d88a0a68ca4d2c8a6e5e9e3bc21977783c447bad1dec54b567b97`.
It was checked in Colab before extraction. Driver PID 5246 started at
20:41:47 UTC. Tests, GPU smoke and GPU smoke replay passed before the full
stage. Full conditions run sequentially with a rotated width order.

A tiny file was used to test delivery before training. Neither Colab's
`files.download` nor its file-panel download produced a confirmed local file.
An explicit data-link export was rejected by browser URL policy; that path
was not pursued further. Google Drive was not mounted and no new credential
permissions were requested. The local importer was prepared and three archive
integrity tests passed; it requires a trusted job SHA-256, full GPU evidence,
safe isolated extraction, CPU replay and report regeneration. These launch
facts alone do not establish completion or local preservation of the full run.

The full job subsequently completed all nine selections in 1115.016 seconds.
GPU verification passed for nine models, 18 split arrays, all nine original
initialization hashes, 25 source files and eight canonical data files. Ensemble
and checkpoint replay differences were zero. Report generation and archive
CRC also passed. The 129,882,724-byte ZIP remains in Colab; no local model
replay or archive publication is claimed. Archive SHA-256 reported by Colab:
`fa631730e69cd08441cdaeed091c05172831d8fe3b1b739a2ee969ede32f8a47`.

The displayed compact metrics were copied into
`reports/width_20261129_remote/observed_metrics.json`. Reconstructed canonical
JSON matched the SHA-256 displayed in Colab:
`bb6727aea505f8f8f153ad29df7080de070426ac3cf4335798fd3afa095853dc`.
This validates transcription of the visible numbers, not transfer of weights.
An agent independently recomputed paired comparisons, generated the explicitly
preliminary report and two figures; the orchestrator reviewed both images and
checked the numbers against the Colab-generated full report. The limitation
is prominently preserved before the report table and on both graphics.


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
