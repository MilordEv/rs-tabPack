# Higgs Small: reproduction protocol

This study tests how the number of initial TabPack† candidates affects binary-classification accuracy and training cost. It uses the pinned authors' implementation and the conservative evaluation protocol: one initial selection followed by retraining the selected configurations with different seeds. An evaluation seed measures variation **conditional on that selection**; repeat the entire command with different main seeds to measure selection variability. The main seed must differ from every evaluation seed.

## Data and provenance

The dataset is `higgs-small--default` from the pinned TabM archive and has the predefined train/validation/test sizes 62,751 / 15,688 / 19,610, with 28 numerical features. `data/higgs/SOURCE.json` records the archive revision, byte ranges and SHA-256 of each downloaded member. The archive SHA-256 is reported from Hugging Face metadata; the whole archive was not downloaded or independently hashed. `fetch_higgs_data.py` checks the member sizes and hashes and does not silently replace a differing local file. The runner also verifies the pinned TabPack source files against `vendor/SOURCE.json`.

The noisy quantile transform is fitted on the training features only, with preprocessing seed 0. Validation drives base-model early stopping and greedy online ensemble selection. Test labels do not enter training or selection. The preprocessing is a TabM-style reconstruction: exact agreement with the paper's original preprocessing is not established.

## Setup and commands

Use the project environment with `requirements.txt`, PyTorch compatible with the chosen device, and Python 3.11–3.13. From the project root:

```bash
python scripts/fetch_upstream.py
python scripts/fetch_higgs_data.py
```

A short pipeline check (not a research result):

```bash
python scripts/run_higgs.py --smoke --device cpu --n-models 2 --main-seed 0 --seeds 1 2
```

Full-scale runs on a CUDA GPU:

```bash
python scripts/run_higgs.py --device cuda --n-models 16 --main-seed 0 --seeds 1 2 3
python scripts/run_higgs.py --device cuda --n-models 32 --main-seed 0 --seeds 1 2 3
python scripts/run_higgs.py --device cuda --n-models 64 --main-seed 0 --seeds 1 2 3
```

For independent selections use other main seeds, for example `--main-seed 10`, keeping evaluation seeds distinct. With Apple MPS, use `PYTORCH_ENABLE_MPS_FALLBACK=1 python scripts/run_higgs.py --device mps ...`. MPS can run unsupported operators on CPU and its time is not directly comparable to CUDA. The runner probes the Muon BF16 path and records the effective dtype; it switches to FP32 only after an explicit unsupported-BF16 error and a successful FP32 probe.

## Metrics, timing and artifacts

The loss is per-model cross-entropy. Each member's logits are transformed to probabilities with softmax; the greedy ensemble averages probabilities and is selected by validation accuracy. Test **accuracy** and **log loss** are computed from the final averaged probabilities. Summaries report the mean and population standard deviation (`ddof=0`) over evaluation seeds. The authors' Table 14 reports 0.7317 ± 0.0010 accuracy for 64 initial models over ten evaluation seeds; differences in scale, environment and preprocessing prevent interpreting a numerical gap as a like-for-like verdict.

The timed interval covers the training call only, with device synchronization before and after. It excludes preprocessing, predictor export, test inference and file I/O. Main selection and each evaluation retraining have separate timings. CUDA peak allocated and reserved memory are allocator statistics for that interval; MPS peak memory is not measured. Compare hardware, dtype and timing boundaries before comparing runtimes.

Runs are written to `results/higgs-runs/<fingerprint>/`. `config.json` records settings, code hashes, package versions, device and measurement boundaries. Each completed attempt saves a checksum manifest; the main attempt contains the selected configurations and histories, while each evaluation attempt contains its metrics, ensemble history, model predictor and test labels/probabilities. `run.log` captures stdout, stderr and exceptions during the experiment. These artifacts may be large: preserve them outside the Colab runtime before it disconnects.

For verification, the current runner permits an absolute log-loss tolerance of `1e-7` only for float32 saved probabilities. Existing results and source hashes remain unchanged. The modified runner creates a new fingerprint and does not establish equivalence with the historical code.

## Interrupted runs

Repeat exactly the same command and environment to resume a run. The runner verifies the stored configuration, fingerprint and completed artifacts, including recalculating metrics from saved predictions and binding evaluation attempts to the selected main run. Valid completed stages are reused. A stage interrupted before its completion marker starts again in a new `attempt-*` directory; its partial predecessor remains untouched. The runner does **not** resume from an intermediate training epoch. A checksum or configuration mismatch stops execution instead of overwriting evidence. Changing code, settings or environment changes the fingerprint and creates a separate run.

## Historical Colab result

`results/higgs/summary.json` is a transcription of an earlier Colab summary,
with no preserved predictions or selected configurations in the repository.
The original Colab notebook was subsequently located and contains its
classification code, but the earlier predictions and weights were not
recovered. The new runner is a reconstructed protocol; its results must be
stored and reported separately. A successful new run cannot establish that the
historical Colab used exactly the same code or preprocessing.
