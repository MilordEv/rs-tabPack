# TabPack: reduced-scale reproduction

Research Seminar project by Alexander Mandrov and Ivan Tsarikov. We study how reducing the number of base MLPs in **TabPack†** affects predictive performance, training time and GPU memory. The starting claim is the average trend in [Figure 8 of Gorishniy et al., ICML 2026](https://proceedings.mlr.press/v306/gorishniy26a.html). This is a **Tier 3** reduced-scale study, not a reproduction of the complete 17-dataset benchmark.

The primary question remains the effect of the number of base models. An
additional, required extension studies activation functions, hidden width and
a parameter-matched single network. These experiments do not reproduce the
17-dataset average in Figure 8.

## New experiment workflows

- [California scale study](docs/SCALE_STUDY.md): 16, 32 and 64 models with
  independent, paired selection seeds, followed by conditional retrainings.
- [Architecture extension](docs/ARCHITECTURE_STUDY.md): ReLU, GELU, SiLU,
  different widths and a single network selected using validation only.
- [Higgs Small study](docs/HIGGS_STUDY.md): `python scripts/fetch_higgs_data.py`, then
  `python scripts/run_higgs.py --device cuda --n-models 16`. The data source
  and SHA-256 checksums are in `data/higgs/SOURCE.json`. The original Higgs
  summary below remains a transcription; the new pipeline is a fresh run.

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

Open [`notebooks/TabPack_comparison.ipynb`](notebooks/TabPack_comparison.ipynb) in Colab, select T4 and run all cells. The notebook compares our implementation with the authors' code. By default it uses 64 models and ten evaluation seeds; disable `PAPER_MODE` for 16 + 3. `RUN_ABLATIONS` adds activation, width and parameter-matched single-network experiments.

A dedicated [Colab version](notebooks/TabPack_comparison_Colab.ipynb) is available beside it with the same experiment code.

For the HSE cluster, execute the Python code from notebook sections 1 and 2 in a login-server terminal with Python 3.11–3.13, then run the notebook from the same directory in a Slurm GPU allocation. The prepared environment, source and data are reused without internet access. The same experiment is also available through `scripts/run_comparison.py --paper --device cuda`. Both implementations must be measured on the same GPU; timings from different GPUs are not directly comparable.

- `src/tabpack_own.py` — our model and optimizer.
- `src/own_training.py` — our training and ensemble selection.
- `scripts/run_comparison.py` — common quality and speed comparison.
- `scripts/build_comparison_notebook.py` — rebuild the standalone notebook after changing the source.
- `tests/` — correctness checks, including numerical comparison with the reference.

Run tests with `python -m unittest discover -s tests -v`. One strict BF16 parity
check is currently an **expected failure**; see the experiment log. Rebuild the
comparison notebook with `python scripts/build_comparison_notebook.py` after
source changes. Generated comparison runs are ignored by Git; preserve research
results deliberately. Full GPU quality and speed parity of our implementation
has not yet been established.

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

## New results, 16 November 2026

| Dataset and run | Initial models | Test metric, mean ± population SD | Evidence |
|---|---:|---:|---|
| California, author's implementation, MPS | 16 | RMSE 0.423031 ± 0.001175 | Local predictions checked |
| California, author's implementation, MPS | 32 | RMSE 0.417247 ± 0.000775 | Local predictions checked |
| Higgs, author's implementation, Colab T4 | 16 | Accuracy 0.729492 ± 0.000568 | Checked in Colab; archive hash verified locally |
| Higgs, author's implementation, Colab T4 | 32 | Accuracy 0.730478 ± 0.000907 | Checked in Colab; archive hash verified locally |
| Higgs, author's implementation, Colab T4 | 64 | Accuracy 0.733061 ± 0.000610 | Checked in Colab; archive hash verified locally |

Each row uses one main selection seed and three retrainings conditional on
that selection. The SD is **not** across independent selections. The T4 California and Higgs archives are stored in `results/archives/` and their SHA-256 hashes match the Colab values. Local checks validated saved predictions and summaries; California model weights and completion manifests are not included in its archive. Higgs log-loss recomputation differs by at most 5.96e-8 in three cases and passes a 1e-7 absolute tolerance. MPS CPU fallback and timing boundaries prevent a
direct runtime comparison with T4. A two-initial-model architecture pilot with
three independent paired seeds includes ReLU, GELU, SiLU, widths 256/384/512,
and a parameter-matched single network; see [architecture results](docs/ARCHITECTURE_RESULTS.md).
It is exploratory and cannot establish the 17-dataset Figure 8 average.

## Reproduce the checkpoint table from saved results

With Python 3.11 or newer, no third-party packages or GPU needed:

```bash
python scripts/make_table.py
```

This command checks the saved per-seed values against the California summaries and prints the tables. It does **not** rerun training. `results/california/` preserves the main runs, evaluation outputs, preprocessing and predictions from the Colab archive; `results/higgs/summary.json` is a transcription with its provenance. Reported uncertainty is population standard deviation (`ddof=0`).

## Rerun California Housing in Colab

Open [`notebooks/TabPack_Tier3.ipynb`](notebooks/TabPack_Tier3.ipynb) in Google Colab, choose a GPU runtime and run cells in order. `QUICK_TEST = True` runs a small pipeline check. Set it to `False` for the 16- and 32-model experiments; add 64 only if resources permit. Download the generated results archive before the session ends. Times and results can vary by runtime and GPU.

The notebook downloads the upstream source pinned by commit and Git blob hash, and the California split files pinned by revision and SHA-256. That historical notebook uses the authors' implementation. It uses a separate virtual environment and installs the direct versions in `requirements.txt`; the historical run used Python 3.13.16 and PyTorch 2.7.1+cu126. Transitive dependencies are not fully locked, so exact environment reconstruction is still open. See the saved `config.json` files for hardware, package versions, seeds and settings.

The historical notebook contains a self-contained copy of its experiment code.
The current runner has since been extended and does not have the historical
runner checksum; the historical version is in Git at commit `04d4547`.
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

The preserved archives are distributed as [GitHub Release assets](https://github.com/MilordEv/rs-tabPack/releases/tag/experiment-block-2026-11-16); [download instructions and checksums](results/archives/README.md) are tracked in Git. Local checks of archive hashes and available predictions and summaries are complete, but the California archive does not include predictor weights or completion manifests. Repeat complete selection seeds if resources allow;
the current Higgs summary covers only one selection per scale. Lock transitive
dependencies, investigate the preprocessing and numerical differences, and
run a common baseline if feasible. Complete the English 4–6 page MLRC report,
gap analysis and agent audit; obtain a complete agent trace if required by the
seminar. Consult the course instructions for deadlines and peer review.
