# TabPack: reduced-scale reproduction

Research Seminar project by Alexander Mandrov and Ivan Tsarikov. We study how reducing the number of base MLPs in **TabPack†** affects predictive performance, training time and GPU memory. The starting claim is the average trend in [Figure 8 of Gorishniy et al., ICML 2026](https://proceedings.mlr.press/v306/gorishniy26a.html). This is a **Tier 3** reduced-scale study, not a reproduction of the complete 17-dataset benchmark.

## Independent implementation and comparison

Open [`notebooks/TabPack_comparison.ipynb`](notebooks/TabPack_comparison.ipynb) in Colab, select T4 and run all cells. The notebook compares our implementation with the authors' code. By default it uses 64 models and ten evaluation seeds; disable `PAPER_MODE` for 16 + 3. `RUN_ABLATIONS` adds activation, width and parameter-matched single-network experiments.

A dedicated [Colab version](notebooks/TabPack_comparison_Colab.ipynb) is available beside it with the same experiment code.

For the HSE cluster, execute the Python code from notebook sections 1 and 2 in a login-server terminal with Python 3.11–3.13, then run the notebook from the same directory in a Slurm GPU allocation. The prepared environment, source and data are reused without internet access. The same experiment is also available through `scripts/run_comparison.py --paper --device cuda`. Both implementations must be measured on the same GPU; timings from different GPUs are not directly comparable.

- `src/tabpack_own.py` — our model and optimizer.
- `src/own_training.py` — our training and ensemble selection.
- `scripts/run_comparison.py` — common quality and speed comparison.
- `scripts/build_comparison_notebook.py` — rebuild the standalone notebook after changing the source.
- `tests/` — correctness checks, including numerical comparison with the reference.

Run tests with `python -m unittest discover -s tests -v`. Rebuild the notebook with `python scripts/build_comparison_notebook.py`. Generated comparison runs are ignored by Git; keep research results deliberately when preparing the report. The historical results below use the authors' implementation. Full GPU quality and speed parity of our implementation has not yet been established.

## Current status

| Dataset | Base models | Test metric, mean ± population SD | Evidence |
|---|---:|---:|---|
| California Housing | 16 | RMSE 0.420049 ± 0.000512 | Saved run artifacts, seeds 1–3 |
| California Housing | 32 | RMSE 0.419241 ± 0.000505 | Saved run artifacts, seeds 1–3 |
| Higgs Small | 16 | Accuracy 0.72949 ± 0.00057 | Transcribed Colab summary, seeds 1–3 |

Each scale has one initial configuration/ensemble selection followed by three retrainings of the selected configurations; these are **not three independent selection runs**. Runtime and peak allocated GPU memory refer to the initial run on a Tesla T4, not the sum across seeds. Authors' Table 14 gives 64-model TabPack†: California 0.4176 ± 0.0028 RMSE, Higgs 0.7317 ± 0.0010 accuracy, each over 10 seeds. Differences in preprocessing, protocol and hardware limit comparison.

Higgs with 32 models and a local 64-model control have not been run. We have not run XGBoost or TabM baselines. Higgs predictions, selected hyperparameters and classification code were not saved in this repository; its summary alone cannot reproduce training. No finding of equivalence or broad transfer is claimed.

## Reproduce the checkpoint table from saved results

With Python 3.11 or newer, no third-party packages or GPU needed:

```bash
python scripts/make_table.py
```

This command checks the saved per-seed values against the California summaries and prints the tables. It does **not** rerun training. `results/california/` preserves the main runs, evaluation outputs, preprocessing and predictions from the Colab archive; `results/higgs/summary.json` is a transcription with its provenance. Reported uncertainty is population standard deviation (`ddof=0`).

## Rerun California Housing in Colab

Open [`notebooks/TabPack_Tier3.ipynb`](notebooks/TabPack_Tier3.ipynb) in Google Colab, choose a GPU runtime and run cells in order. `QUICK_TEST = True` runs a small pipeline check. Set it to `False` for the 16- and 32-model experiments; add 64 only if resources permit. Download the generated results archive before the session ends. Times and results can vary by runtime and GPU.

The notebook downloads the upstream source pinned by commit and Git blob hash, and the California split files pinned by revision and SHA-256. That historical notebook uses the authors' implementation. It uses a separate virtual environment and installs the direct versions in `requirements.txt`; the historical run used Python 3.13.16 and PyTorch 2.7.1+cu126. Transitive dependencies are not fully locked, so exact environment reconstruction is still open. See the saved `config.json` files for hardware, package versions, seeds and settings.

The notebook contains a self-contained copy of the experiment code. The identical extracted code is also available under `src/` and `scripts/`, with checksums matching the saved California run. For a manual setup in a compatible Python 3.11–3.13 environment:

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
- [`presentation/TabPack_checkpoint_en.pdf`](presentation/TabPack_checkpoint_en.pdf): a snapshot of the current English slides. The editable Spaces presentation is retained in the original task; this PDF consists of slide images.
- `agent_logs/`: text-only Codex conversation export, **not** a complete tool trace. Review for private information before granting access.
- `docs/AGENT_AUDIT.md`: working audit of agent involvement and known errors.

Authors' code is downloaded from [yandex-research/tabpack](https://github.com/yandex-research/tabpack), pinned to `efc02e2b4d123bc9b4c54268fb758664de844138`, under Apache-2.0 as recorded in the upstream manifest. The downloaded source and its own `LICENSE` remain in the ignored `vendor/tabpack/` directory. The original paper figures in the presentation are attributed to the authors. No project-wide license is assumed for our own material.

## Remaining work before final submission

Lock transitive dependencies and record a verified full rerun; restore and save the Higgs experiment and artifacts; test the preprocessing and discrepancy hypotheses; run 32-model Higgs and a common baseline if resources allow; complete the English 4–6 page MLRC report, gap analysis and agent audit; and export a complete agent trace if the seminar requires tool-level logs. Consult the course instructions for the final deadline and peer-review requirements.
