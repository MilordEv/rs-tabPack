# TabPack: reduced-scale reproduction

Research Seminar project by Alexander Mandrov and Ivan Tsarikov. We study how reducing the number of base MLPs in **TabPack†** affects predictive performance, training time and GPU memory. The starting claim is the average trend in [Figure 8 of Gorishniy et al., ICML 2026](https://proceedings.mlr.press/v306/gorishniy26a.html). This is a **Tier 3** reduced-scale study, not a reproduction of the complete 17-dataset benchmark.

The primary question remains the effect of the number of base models. An
additional, required extension studies activation functions, hidden width and
a parameter-matched single network. These experiments do not reproduce the
17-dataset average in Figure 8.

## Current status and remaining work

**14 December · [TabPack vs. one large MLP](reports/single_mlp_20261214/report.md).**
On California Housing, TabPack (16 initial candidates) had lower test RMSE in all
three paired runs at matched final parameter counts. Mean RMSE was 0.421892
for TabPack and 0.453718 for the single MLP. The MLP was faster at inference
(0.947 vs. 2.774 ms per batch of 512). [Per-run data](reports/single_mlp_20261214/per_run.csv)
and [archive verification](results/archives/single_mlp_20261214.json) are available.

The [current status](docs/PROJECT_STATUS.md) covers the primary study and the
architecture experiments. The [November 30 summary](reports/main_summary_20261130/report.md)
and [English report draft](reports/main_summary_20261130/final_report_draft.md)
predate the December experiments. A [PDF draft](reports/main_summary_20261130/final_report_draft.pdf)
and [source/requirements review](reports/main_summary_20261130/requirements_review.md)
are available; final MLRC formatting and human approval remain pending. See the [updated plan](docs/NEXT_STEPS.md)
for the remaining review and writing tasks.
The [fresh macOS CPU environment check](reports/reproducibility_20261130/fresh_environment/README.md)
installed pinned requirements from PyPI and reproduced all four audit outputs
byte-for-byte; it does not replay training or a fresh CUDA setup.
The additional Higgs N16/N64 pair (selection seed 10, conditional seeds 1/2/3)
is now preserved locally and independently verified: GPU and CPU replay both
passed for six of six predictors. Its accuracy gain is **+0.0374 percentage
points**, with **3.603×** main-stage time and **3.888×** peak allocated memory
for N64 versus N16. The historical seed-0 gain was +0.3570 percentage points;
the direction repeated, but the magnitude varied substantially. The two
selections are reported separately, without pooled means or SD. N32 still has
only selection seed 0. See the [verified follow-up report](reports/higgs_additional_20261130/report.md)
and [published archive](https://github.com/MilordEv/rs-tabPack/releases/tag/higgs-additional-2026-11-30).
The release asset's size and server SHA-256 match the local archive;
[verification metadata](results/archives/higgs_additional_20261130.json) records completion.
This follow-up block is closed. The presentation is unchanged.

## Experiment workflows

Current notebooks follow the same linear layout as the team's MLDM-2026 homework:
question → data → explicit settings → training → verification → tables/plots → export.
Training code is ordinary Python in `src/` and `scripts/`, without embedded copies
of those files inside notebook strings. See the [notebook guide](docs/NOTEBOOK_STYLE.md).

Start with [three full implementation comparisons](notebooks/TabPack_full_comparison.ipynb),
[California model counts](notebooks/TabPack_Tier3.ipynb), or the
[Higgs N16/N64 follow-up](notebooks/TabPack_Higgs.ipynb).
Open them from a local checkout. In Colab, upload the notebook and the small
[`tabpack-notebook-code.zip`](notebooks/tabpack-notebook-code.zip) through Files;
the notebook verifies its checksum before importing code. No Drive mount or
GitHub token is needed. Data are fetched in a separate visible step.

Rebuild all 13 notebooks (including dated filenames) and their matching source ZIP together:

```bash
python scripts/build_notebooks.py
```

This builds files only; it does not train models. The pinned upstream source
must first be present (`python scripts/fetch_upstream.py`). Every notebook uses
the same compact workflow layout. Dated filenames remain usable for old links;
their original versions are linked from Git history, and exact training sources
remain in result archives.

- [California scale study](docs/SCALE_STUDY.md): 16, 32 and 64 models with
  independent, paired selection seeds, followed by conditional retrainings.
- [Packed versus sequential epochs](docs/EPOCH_STUDY_PROTOCOL.md): an additional
  controlled execution experiment; [notebook](notebooks/TabPack_epoch_study.ipynb).
  Both modes finish all active models' epochs before the same validation and
  ensemble selection. Six complete T4 selections and GPU replay are finished:
  mean RMSE packed/sequential 0.420400/0.422035; fixed-work lifecycle speedup
  5.348× for packed. The [archive-based report and charts](reports/epoch_study_t4/report.md)
  include independent CPU replay of all eight main predictors. The unchanged
  archive is preserved locally and in a private GitHub Release;
  [verification and limitations](reports/epoch_study_t4/verification.md).
- [Architecture extension](docs/ARCHITECTURE_STUDY.md): ReLU, GELU, SiLU,
  different widths and a single network selected using validation only.
- [Activation study at N=16](docs/ACTIVATION_PROTOCOL.md): a bounded
  ReLU/GELU/SiLU experiment with three full selection seeds per activation;
  [Colab notebook](notebooks/TabPack_activation_study.ipynb).
- [Post-hoc ensemble compression](docs/COMPRESSION_PROTOCOL.md): exact 1/2/4-checkpoint subsets of three saved ReLU ensembles, without retraining; [results](docs/COMPRESSION_RESULTS.md).
- [N=16 width study](docs/WIDTH_PROTOCOL.md): ReLU widths 256/384/512, three matched pool seeds and fresh width-384 controls; [Colab notebook](notebooks/TabPack_width_study.ipynb). All nine trainings, GPU replay and independent local CPU replay passed; [verified results](docs/WIDTH_RESULTS.md) and [report](reports/width_20261129/report.md). The unchanged archive is published in the private [release](https://github.com/MilordEv/rs-tabPack/releases/tag/width-block-2026-11-29); server size and SHA-256 match. This width block is complete.
- [Higgs Small study](docs/HIGGS_STUDY.md): `python scripts/fetch_higgs_data.py`, then
  `python scripts/run_higgs.py --device cuda --n-models 16`. The data source
  and SHA-256 checksums are in `data/higgs/SOURCE.json`. The completed T4
  16/32/64 series has checked prediction artifacts; the older historical
  checkpoint summary below remains a separate transcription.

On Apple Silicon, `--device mps` is available with
`PYTORCH_ENABLE_MPS_FALLBACK=1`. Some operations execute on CPU, and MPS peak
memory is not measured; do not compare its timing directly to a CUDA run.
`--quick` or `--smoke` runs are pipeline checks, not research results. Save
the generated result folders outside the ephemeral runtime: they are ignored by
Git. Training, environment setup and data downloads are distinct from the
saved-table command below.

See [California results](docs/CALIFORNIA_RESULTS.md), [Higgs results](docs/HIGGS_RESULTS.md),
[architecture results](docs/ARCHITECTURE_RESULTS.md) and the
[experiment log](docs/EXPERIMENT_LOG.md) for evidence and limitations.
[The architecture Colab notebook](notebooks/TabPack_architecture_study.ipynb)
provides short, readable cells for the extension and saves an artifact archive.

## Independent implementation and comparison

**6 December full comparison is complete and preserved locally:** three fresh
selections per implementation, three retrainings per selection (24 training
stages). All three archives passed SHA-256, CRC and file-manifest checks;
all 18 predictors passed independent local CPU replay using archived source
and weights. The three unchanged archives are now in the private
[verified release](https://github.com/MilordEv/rs-tabPack/releases/tag/full-comparison-2026-12-06);
server sizes and SHA-256 match the local files. The [artifact-based report](reports/full_comparison_20261206/report.md)
contains the final table and chart: author RMSE 0.420578 ± 0.000956, own RMSE
0.421196 ± 0.000893 (SD across three selection means). The own implementation
has lower RMSE in 1/3 repeats; statistical equivalence is not established.
See the [preservation record](docs/FULL_COMPARISON_RECOVERY_20261206.md) and
[current notebook](notebooks/TabPack_full_comparison.ipynb). The dated recovery
filename now opens the same compact workflow and links its original version.

The [5 December full-repeat comparison](reports/full_comparison_20261205_ui/report.md)
has completed three fresh selections per implementation with three retrainings
after each (24 training stages total), with successful GPU verification observed.
The archive was not transferred before Colab expired; the GPU weights are lost.
The numerical UI record remains available. A local CPU recovery attempt was stopped before the first epoch completed;
it produced no completed training stage. This loss led to the separately
preserved 6 December recovery series above. Its
[protocol](docs/FULL_COMPARISON_PROTOCOL_20261205.md) and
[compact notebook](notebooks/TabPack_full_comparison_20261205.ipynb) describe the
full-repeat procedure; its original self-contained version remains in Git history.
The one-selection protocol below describes the earlier
bounded experiment.

The earlier bounded comparison protocol is [California N=16, three conditional
retrainings](docs/COMPARISON_PROTOCOL.md). It uses full fixed splits and a
common GPU; the notebook defaults below match this reduced-scale protocol. With a compatible
CUDA environment and the pinned source/data fetched, run from the repository root:

```bash
python scripts/run_comparison.py --suite reproduction --device cuda --n-models 16 --seeds 3
```

The source runner's artifact schema 2 saves exact source snapshots, installed
versions, preprocessing, selected predictors and completion manifests. It
compares each implementation's independently selected ensemble. Equal integer
seed labels do not mean identical weights or batch sequences. See the protocol
for measurement boundaries, operational thresholds and completion checks.

Open [`notebooks/TabPack_comparison.ipynb`](notebooks/TabPack_comparison.ipynb) locally, or upload it and the matching code ZIP to Colab, then select T4. The notebook compares our implementation with the authors' code. By default `PAPER_MODE=False`: it uses 16 candidates and three conditional retrainings. Setting `PAPER_MODE=True` requests 64 candidates and ten retrainings, outside the current bounded protocol. `RUN_ABLATIONS` is off; enabling it adds activation, width and parameter-matched single-network experiments.

A dedicated [Colab version](notebooks/TabPack_comparison_Colab.ipynb) is available beside it with the same experiment code.

For the HSE cluster, prepare the isolated environment and download source/data on a login node with Python 3.11–3.13, then open the notebook from that checkout in a Slurm GPU allocation. The prepared environment, source and data are reused without internet access. The source command above runs the current 16-candidate protocol; `python scripts/run_comparison.py --paper --device cuda` requests the larger paper-scale experiment. Both implementations must be measured on the same GPU; timings from different GPUs are not directly comparable.

- `src/tabpack_own.py` — our model and optimizer.
- `src/own_training.py` — our training and ensemble selection.
- `scripts/run_comparison.py` — common quality and speed comparison.
- `scripts/build_notebooks.py` — rebuild active notebooks and their matching source ZIP.
- `src/notebook_tools.py` — environment, script invocation, tables and artifact export.
- `tests/` — correctness checks, including numerical comparison with the reference.

Run tests with `python -m unittest discover -s tests -v`. The latest local
29 November activation-study suite ran **35 tests: 34 passed and one strict
BF16 parity check was an expected failure**. Its Colab preflight ran nine
activation-study tests, all passing. The earlier comparison-stage local check
ran 26 tests (25 passed, one expected failure); its clean Colab snapshot ran
25 tests (24 passed, one expected failure), without the later execution-lock test.
The historical 16 November suite had 18 tests (17 passed, one expected failure).
These counts refer to different source snapshots. Exact-score tie handling also differs from the reference; see
the [agent audit](docs/AGENT_AUDIT.md) and experiment log. Rebuild active
notebooks with `python scripts/build_notebooks.py` after source changes. Generated comparison runs are ignored by Git; preserve research
results deliberately. The November 29 same-GPU comparison has completed;
its archive is preserved locally, its SHA-256 and ZIP integrity verified,
and all six predictors replayed successfully on CPU using archived source.
See [comparison results](docs/COMPARISON_RESULTS.md) and the
[locally generated report](reports/comparison_20261129/report.md).
The experiment measures differences; it does not establish statistical or
numerical equivalence.

## Same-GPU comparison, 29 November 2026

| Implementation | Test RMSE, mean ± conditional SD | Total measured training, s | Main peak allocated, MiB |
|---|---:|---:|---:|
| Author | 0.420049 ± 0.000512 | 206.13 | 179.51 |
| Own | 0.422246 ± 0.000486 | 217.14 | 185.97 |

California, 16 candidates, one selection and three conditional retrainings per
implementation, same T4. Own-minus-author mean RMSE is +0.002197 and total
training-time ratio is 1.05344. The configured operational point limits pass;
statistical equivalence is not established. All eight training stages and GPU
verification of six prediction files are complete. The archive is now
preserved locally and independently verified, including CPU replay of all six
saved predictors. The unchanged archive is published in the private
[November 29 comparison release](https://github.com/MilordEv/rs-tabPack/releases/tag/comparison-block-2026-11-29);
its server-reported SHA-256 and size match the local file.
Details are in [comparison results](docs/COMPARISON_RESULTS.md) and the
[local report](reports/comparison_20261129/report.md).

## Activation extension: nine full trainings completed

The November 29 N=16 study completed all nine full selections on California:
ReLU/GELU/SiLU, width 384, own implementation, selection seeds 10/20/30,
common HP pools within each seed and rotated execution order, without
conditional retraining. Mean test RMSE ± population SD is **0.421892 ±
0.003383 (ReLU)**, **0.430354 ± 0.001945 (GELU)** and **0.431176 ± 0.001048
(SiLU)**. Both alternatives were worse on validation/test and slower in all
three paired seeds. This is an exploratory negative result under a common
HP sampler, not evidence of universal activation superiority.

GPU verification passed for nine models and 18 validation/test prediction
arrays, with replay difference 0. The unchanged archive is preserved locally;
ZIP integrity and SHA-256 match, and independent CPU replay passed for all nine
models and 18 validation/test arrays within the fixed tolerance. The
[local report](reports/activation_20261129/report.md) contains the complete
seed-level results and plots. The unchanged archive is published in the private
[activation release](https://github.com/MilordEv/rs-tabPack/releases/tag/activation-block-2026-11-29); GitHub's asset size and SHA-256 match the locally
verified file. This activation block is complete under its protocol criteria.
See [activation results](docs/ACTIVATION_RESULTS.md),
the [fixed protocol](docs/ACTIVATION_PROTOCOL.md) and
[standalone notebook](notebooks/TabPack_activation_study.ipynb).

## Post-hoc compression: verified and published

Three saved ReLU ensembles from the N=16 activation study were compressed to
exactly 1, 2 or 4 selected checkpoints and compared with their full parents
(10/6/17 checkpoints). No models were trained. Four checkpoints gave mean
relative test RMSE degradation **+0.720%** (maximum **+0.942%** across seeds),
while retaining mean **43.4% of logical parameters** and **42.6% of serialized
model size**. These are averages of within-seed ratios.

The fixed validation-only rule allowing at most 1% validation RMSE degradation
selected four checkpoints for seeds 10/20 and the full parent for seed 30.
The threshold was not adjusted using test results. Independent verification
passed for all 12 exported predictors and 24 validation/test arrays, including
actual checkpoint weights. The [report and plots](reports/compression_20261129/report.md)
and [result interpretation](docs/COMPRESSION_RESULTS.md) are committed.
The self-contained archive is published in the private
[compression-block-2026-11-29 release](https://github.com/MilordEv/rs-tabPack/releases/tag/compression-block-2026-11-29).
Isolated archive replay passed; GitHub size and SHA-256 match the local ZIP.

This is compression of already selected checkpoints, not a smaller initial
candidate-pool experiment or an online ensemble-size cap. Training costs are
unchanged; inference latency and GPU memory were not measured. Parameter/file
reductions do not by themselves establish a speed or memory improvement.

## Historical checkpoint results

| Dataset | Base models | Test metric, mean ± population SD | Evidence |
|---|---:|---:|---|
| California Housing | 16 | RMSE 0.420049 ± 0.000512 | Saved run artifacts, seeds 1–3 |
| California Housing | 32 | RMSE 0.419241 ± 0.000505 | Saved run artifacts, seeds 1–3 |
| Higgs Small | 16 | Accuracy 0.72949 ± 0.00057 | Transcribed Colab summary, seeds 1–3 |

Each scale has one initial configuration/ensemble selection followed by three retrainings of the selected configurations; these are **not three independent selection runs**. Runtime and peak allocated GPU memory refer to the initial run on a Tesla T4, not the sum across seeds. Authors' Table 14 gives 64-model TabPack†: California 0.4176 ± 0.0028 RMSE, Higgs 0.7317 ± 0.0010 accuracy, each over 10 seeds. Differences in preprocessing, protocol and hardware limit comparison.

These historical Higgs predictions and selected hyperparameters were not saved
in the repository, so the transcribed summary alone cannot reproduce training.
No finding of equivalence or broad transfer is claimed.

The [original Colab notebook](https://colab.research.google.com/drive/1UbbcJ1SNbPizCaVSt0rrBaNcaBzhyvfY)
was subsequently located: it contains the original Higgs classification code
and the displayed 16-model summary. The historical predictions and trained
weights were not recovered. The new Higgs runner is a separately recorded
implementation based on the same sources; its full-run results are not assumed
to match the old run.

## Verified results from 16 November 2026

The California T4 series contains two complete paired selection seeds (10 and
20), each followed by retraining seeds 1–3 at every candidate count:

| Initial candidates | Selection seed 10: test RMSE ± conditional SD | Selection seed 20: test RMSE ± conditional SD |
|---:|---:|---:|
| 16 | 0.421252 ± 0.001445 | 0.421233 ± 0.000577 |
| 32 | 0.416717 ± 0.000693 | 0.420048 ± 0.002692 |
| 64 | 0.415851 ± 0.001180 | 0.416543 ± 0.001401 |

A seventh configuration, N=64 with selection seed 0, produced RMSE
0.416535 ± 0.001439. It is not a third complete paired series. All 21 saved
RMSEs, seven selection hashes and seven summaries were checked locally.
Across the two complete pairs, 16 → 64 reduced mean RMSE by 1.20%; the ratio
of mean main-stage time was 3.51 and of mean peak allocated memory was 3.88.
These are observations on two selections, not a population-wide guarantee.
[California results](docs/CALIFORNIA_RESULTS.md) gives per-selection costs.

The separate MPS and Higgs runs are:

| Dataset and run | Initial models | Test metric, mean ± population SD | Evidence |
|---|---:|---:|---|
| California, author's implementation, MPS | 16 | RMSE 0.423031 ± 0.001175 | Local predictions checked |
| California, author's implementation, MPS | 32 | RMSE 0.417247 ± 0.000775 | Local predictions checked |
| Higgs, author's implementation, Colab T4 | 16 | Accuracy 0.729492 ± 0.000568 | Predictions, manifests and summaries checked locally |
| Higgs, author's implementation, Colab T4 | 32 | Accuracy 0.730478 ± 0.000907 | Predictions, manifests and summaries checked locally |
| Higgs, author's implementation, Colab T4 | 64 | Accuracy 0.733061 ± 0.000610 | Predictions, manifests and summaries checked locally |

Every displayed ± value above is population SD across three retrainings
conditional on one selection, **not** SD across independent selections. The
[release archives](results/archives/README.md) have SHA-256 hashes matching
the original files. California T4 lacks predictor weights, completion
manifests and the exact historical `run_multiseed.py` source. Its metric
checks do not establish complete training reproducibility. Higgs log-loss
recomputation differs by at most 5.96e-8 in three cases and passes a 1e-7
absolute tolerance. MPS CPU fallback and timing boundaries prevent a direct
runtime comparison with T4.

The completed architecture pilot uses two initial candidates and three
independent paired seeds. It includes ReLU, GELU, SiLU, widths 256/384/512,
and a parameter-matched single network; see [architecture results](docs/ARCHITECTURE_RESULTS.md).
ReLU outperformed GELU and SiLU in all three pairs; width 256 improved on
384 by a small amount in all three pairs; width 512 and the single-network
comparison were mixed. This is an exploratory result on California/MPS,
not a ranking established for larger ensembles or other datasets. Equal
logical parameter counts did not imply equal tuning, time or memory budgets.

The [block review](reports/block_review_20261116/report.html) contains the
analysis, figures and limitations; [analysis.json](reports/block_review_20261116/analysis.json)
records the underlying values and verification counts.

## Reproduce the checkpoint table from saved results

With Python 3.11 or newer, no third-party packages or GPU needed:

```bash
python scripts/make_table.py
```

This command checks the saved per-seed values against the California summaries and prints the **historical checkpoint table only**. It does **not** rerun training or regenerate the November 16 scale-study and architecture tables. `results/california/` preserves the main runs, evaluation outputs, preprocessing and predictions from the Colab archive; `results/higgs/summary.json` is a transcription with its provenance. Reported uncertainty is population standard deviation (`ddof=0`).

## Rerun California Housing in Colab

Open [`notebooks/TabPack_Tier3.ipynb`](notebooks/TabPack_Tier3.ipynb) in Google Colab, choose a GPU runtime and run cells in order. `QUICK_TEST = True` runs a small pipeline check. Set it to `False` for the 16- and 32-model experiments; add 64 only if resources permit. Download the generated results archive before the session ends. Times and results can vary by runtime and GPU.

The notebook downloads the upstream source pinned by commit and Git blob hash, and the California split files pinned by revision and SHA-256. That historical notebook uses the authors' implementation. It uses a separate virtual environment and installs the direct versions in `requirements.txt`; the historical run used Python 3.13.16 and PyTorch 2.7.1+cu126. Transitive dependencies are not fully locked, so exact environment reconstruction is still open. See the saved `config.json` files for hardware, package versions, seeds and settings.

The original historical notebook contained a self-contained copy of its code;
current notebooks call Python modules instead. The current runner has since
been extended and does not have the historical runner checksum; the historical
version is in Git at commit `04d4547`.
For a manual setup in a compatible Python 3.11–3.13 environment:

```bash
python -m pip install -r requirements.txt
python scripts/fetch_upstream.py
python scripts/fetch_data.py
python scripts/run_colab_reproduction.py --quick-test --device auto
```

For a full GPU run, replace the last command with `python scripts/run_colab_reproduction.py --device cuda --n-models 16` (or 32). The notebook installs the CUDA 12.6 PyTorch wheel separately on Linux; a generic `pip install` can select a different build. The input archive must support HTTP range requests. Do not interpret the smoke test as a research result.

## Files and disclosure

- `src/tabpack_own.py`, `src/own_training.py`: independent model, optimizer and trainer. Other `src/` and `scripts/` files prepare and compare experiments; exact upstream manifest is `vendor/SOURCE.json`.
- `data/california/SOURCE.json`: data provenance and file checksums; data are downloaded separately.
- `results/`: recorded artifacts and the Higgs summary, with limitations above.
- [`presentation/TabPack_checkpoint_en.pdf`](presentation/TabPack_checkpoint_en.pdf): an earlier English slide snapshot consisting of slide images; it has not been updated with the latest verification. The [current editable presentation](https://chatgpt.com/space/page_67cd5b8859b8819185fc143e3c49946e) is in Spaces.
- `agent_logs/`: text-only Codex conversation export, **not** a complete tool trace. Review for private information before granting access.
- `docs/AGENT_AUDIT.md`: working audit of agent involvement and known errors.

Authors' code is downloaded from [yandex-research/tabpack](https://github.com/yandex-research/tabpack), pinned to `efc02e2b4d123bc9b4c54268fb758664de844138`, under Apache-2.0 as recorded in the upstream manifest. The downloaded source and its own `LICENSE` remain in the ignored `vendor/tabpack/` directory. The original paper figures in the presentation are attributed to the authors. No project-wide license is assumed for our own material.

## Remaining work before final submission

The November 16 archives are distributed as [GitHub Release assets](https://github.com/MilordEv/rs-tabPack/releases/tag/experiment-block-2026-11-16);
[download instructions and checksums](results/archives/README.md) are tracked
in Git. The November 29 own-versus-author comparison is complete, and its
archive is preserved and verified locally at
`results/archives/tabpack-comparison-20261129-verified.zip` and in the
[November 29 comparison release](https://github.com/MilordEv/rs-tabPack/releases/tag/comparison-block-2026-11-29). Retain the documented historical November 16 California
artifact gaps. The measured comparison does not establish end-to-end
equivalence or training reproducibility across all environments.

Additional independent Higgs selections and architecture runs at N=16 are
possible extensions, not unfinished cells of the completed pilot. Complete
the English 4–6 page MLRC report, update the final presentation when authorized,
and finalize the agent disclosure and human contribution statement. The
existing agent export is not a complete tool trace. Consult the course
instructions for deadlines and peer review.
