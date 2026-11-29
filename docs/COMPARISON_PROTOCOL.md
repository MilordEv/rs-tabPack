# California own-versus-author comparison protocol

This bounded comparison evaluates the complete selection-and-retraining
procedures of our implementation and the pinned author implementation on one
GPU. The settings below were fixed in the runner before the full run launched
on 29 November 2026. The clean full-run attempt started at approximately
16:44 UTC (19:44 Moscow), following an interrupted duplicate launch from the
Colab UI. Measurements from that interrupted attempt are excluded, and an
execution lock prevents duplicate processes in the run directory. This document
was first written while execution was in progress to record the fixed settings;
it is not an external preregistration or a result report. The measured outcome
and current delivery status are in [comparison results](COMPARISON_RESULTS.md). The task has a 90-minute overall budget,
including verification. No additional hypothesis sweep is part of this run.

## Fixed conditions

| Item | Setting |
|---|---|
| Dataset | Full predefined California Housing train/validation/test splits, pinned by `data/california/SOURCE.json` |
| Features and target | Shared preprocessing fitted using training data; preprocessing seed 0; RMSE reported in original target units |
| Initial candidate pool | 16 candidates, common sampled hyperparameters with sampling seed 0 |
| Architecture | ReLU, hidden width 384; depth, embedding and optimizer settings from the common candidate pool |
| Main selection | Seed label 0 independently for each implementation |
| Conditional retraining | Seed labels 1, 2 and 3 independently for each implementation's selected configurations |
| Batch sizes | Training 256, evaluation 512 |
| Stopping | Individual patience 16, ensemble patience 32; no artificial epoch cap in the full run |
| Ensemble | Greedy validation selection without replacement, maximum 32 selected checkpoints |
| Hardware | Same Colab Tesla T4 GPU, one implementation running at a time |
| Environment | PyTorch 2.7.1+cu126; remaining installed versions recorded in `config.json` and `environment-pip-freeze.txt` |
| Precision | The common Muon compatibility probe records the effective dtype; this runtime-dependent setting must be read from the saved configuration |
| Order | Author implementation first, then own implementation; each runs main selection followed by its three retrainings |
| Scope | Eight training stages total; no architecture ablations and no N=32/64 sweep |

The common integer seed labels do **not** imply identical initial weights,
dropout draws or batch permutations: implementations consume random numbers
differently. Each implementation selects its own ensemble. Differences aligned
by nominal seed are descriptive, not a matched-weight or matched-batch causal
comparison. Test scores do not select hyperparameters, checkpoints or stopping
times, and this protocol is not changed in response to observed test results.
The test set has already been inspected elsewhere in the project; this is an
exploratory follow-up, not a previously untouched final benchmark.

## Outcomes and measurement boundaries

- **Quality:** three per-seed test RMSE values, their mean and population SD
  (`ddof=0`), and own-minus-author mean RMSE difference. The three retrainings
  are conditional on one selection per method; they are not three independent
  complete selection experiments.
- **Training cost:** synchronized wall time includes train/validation device
  transfer, training and selected-predictor materialization. It excludes shared
  preprocessing and post-training result/model serialization, but includes
  per-epoch console/log writes and flushes. Report main selection, conditional retraining
  and their total separately, including the own/author total-time ratio.
- **Memory:** CUDA peak allocated and reserved memory, reset before each outer
  training stage. The own trainer's nested reset is disabled so the outer
  peak also includes its initial train/validation device transfer. This is
  PyTorch allocator memory, not total process or device memory.
- **Inference:** median synchronized batch latency after three warm-up calls,
  using 20 repeats and up to 512 rows on the same GPU. The selected ensembles
  may have different sizes, so latency reflects each resulting predictor.

The saved run configuration uses the shorter wording "excludes artifact I/O".
That historical configuration is not rewritten: the exclusion applies to
post-training serialization, while progress logging occurs inside the measured
interval and is included.

The method order is fixed, not randomized or counterbalanced. GPU load,
clocking and warm-up can influence timing; speed results are descriptive for
this session. The shared CUDA context is warmed before either method is timed.

## Preconfigured operational checks

The runner records `quality_margin=0.005` in absolute RMSE units and
`speed_ratio_limit=1.10`. Its point check passes only when:

1. mean own RMSE minus mean author RMSE is at most 0.005; and
2. total own training time divided by total author training time is at most 1.10.

These are operational preconfigured thresholds, **not** a statistical
non-inferiority or equivalence test. A passing flag does not establish equal
models or generalize to other selections, datasets or GPUs. A failing flag is
a measured discrepancy to explain, not evidence that the program failed to
complete. The runner's bootstrap intervals from three conditional observations
are descriptive only. Record all metrics even when a threshold is exceeded;
do not tune against the test set to obtain a pass.

## Preservation and completion criteria

The comparison runner uses **artifact schema 2**. Each run preserves the exact
executed project source files, the pinned upstream source and its provenance,
data provenance, the common preprocessing, initial hyperparameters, installed
package snapshot and source hashes. Main and retraining stages save selected
predictors, configuration/selection information, histories and predictions
where applicable. Completion manifests bind files and SHA-256 hashes to the
configuration fingerprint. Serialized predictors should only be loaded from
trusted project artifacts.

The comparison is complete only after all eight stages and the final experiment
manifest exist, manifest/source hashes verify, and all six test RMSEs can be
recomputed from saved predictions against the canonical test labels. Reload
checks of saved predictors provide additional evidence that the stored weights
produce the saved predictions. An archive must be preserved outside the
transient Colab runtime with its SHA-256 recorded before claiming durable
completion. If the 90-minute limit is reached earlier, report the completed
stages and remaining checks explicitly; do not label partial work as a
completed comparison.

## Run from project source

Use a compatible Python 3.11–3.13 environment with CUDA available. On a Linux
CUDA 12.6 setup, the direct versions can be installed with:

```sh
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install numpy==2.2.6 scikit-learn==1.6.1
python scripts/fetch_upstream.py
python scripts/fetch_data.py
python scripts/run_comparison.py --suite reproduction --device cuda --n-models 16 --seeds 3
```

Run from the repository root. Do not add `--paper`, `--quick`, `--max-epochs`
or `--suite all` to the full protocol command. Generated results live under
`results/comparison/` and are ignored by Git. Repeating the same command can
reuse completed phases only with matching configuration and valid completion
manifests. A source/environment change changes the fingerprint and belongs to
a separate run. Notebook-embedded copies must be rebuilt after source changes;
the current source command above is the reference for this protocol.
