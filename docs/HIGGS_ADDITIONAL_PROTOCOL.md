# Additional Higgs selection: bounded protocol

Protocol fixed on 30 November 2026 before any new results are inspected.
This is part of the primary model-count study, not the single-network extension.
The planned execution window ends at **09:55 UTC / 12:55 Moscow**. A launch is
not evidence of completion. The actual run and preservation status must be
recorded separately after verification.

## Scope

- Dataset: canonical Higgs Small splits, 62,751 train / 15,688 validation /
  19,610 test rows, 28 numerical features; byte hashes checked against
  `data/higgs/SOURCE.json` before preprocessing.
- Pinned author implementation, current `scripts/run_higgs.py` and
  `src/higgs_experiment.py`; N=16 and N=64 only.
- One new complete main-selection seed: **10**. Each selected configuration
  is retrained with evaluation seeds **1, 2, 3**. These three retrainings are
  conditional on the same selection and are not three independent selections.
- Preprocessing seed 0, train-only noisy quantile transform; identical fixed
  splits, sampler, model family, stopping rules, batch size 512 and metrics.
- One Tesla T4, sequential runs, N=16 followed by N=64. No parallel GPU load.
  Fixed order is recorded as a timing limitation; this is not a randomized
  hardware benchmark.
- No N=32, second additional main seed, architectural variants or truncated
  epochs are added inside this bounded block.

## Pairing and scientific interpretation

The sampler generates hyperparameters model by model with a seeded Python RNG.
Thus the N=16 pool is the first 16 entries of the N=64 pool at main seed 10;
verify this exact relation against saved JSON before analysis. Common pool
entries do **not** imply matched initial weights, dropout draws, batches or
training trajectories across different packed sizes. Each size selects its
own final ensemble using validation only.

The primary outcome is the difference in mean test accuracy over the three
conditional retrainings, N=64 minus N=16. Report every evaluation seed,
mean and population SD, and log loss. Main training time and CUDA allocated /
reserved peaks are separate from each retraining and from total training cost.
Do not interpret conditional SD as uncertainty across main selections.

The existing main-seed-0 pair is historical context. The current runner has
a changed source fingerprint (float32 log-loss verification tolerance), and
software/device details must be compared before combining any figures. Show
new and historical rows separately with their provenance. A second selection
improves the evidence but does not establish a stable effect distribution or
reproduce the paper's 17-dataset average. The test set has already been
inspected in this project; all conclusions remain exploratory.

## Launch commands

Run each from the frozen input root, in sequence:

```sh
python scripts/run_higgs.py --device cuda --n-models 16 --main-seed 10 --seeds 1 2 3
python scripts/run_higgs.py --device cuda --n-models 64 --main-seed 10 --seeds 1 2 3
```

## Compute budget and cutoff

Historical main-seed-0 timings from the preserved Higgs archive give about
442 seconds for N=16 and 1,727 seconds for N=64, including their three
retrainings: approximately **36.2 minutes of training** for the pair.
These are an estimate, not a runtime limit or guarantee for the new seed;
early stopping and selected ensemble sizes can change substantially.
Preparation, replay, packaging and archive delivery are additional costs.
A start after roughly 09:10 UTC leaves insufficient comfortable margin.

Do not shorten epochs or reduce evaluation-seed count after observing the
result to claim a completed protocol. If the deadline arrives before full
verification/delivery, report the exact completed stages and the pending
steps. Preserve completed attempts and logs; the existing runner can resume
checked stages only with exactly the same configuration and fingerprint.
An interrupted stage restarts in a new attempt, not from an intermediate epoch.

## Required preservation and checks

Before training, freeze the exact source tree required by the run, including
local modules, runner helpers and pinned vendor package; preserve the canonical
data files and their source record. Record source/input SHA-256, Python,
package versions, GPU, effective Muon dtype and launch commands. The existing
runner records source hashes and environment fields, but **does not itself
copy all sources or raw data into its result directory**.

For each N retain config, preprocessing, initial HP pool, main selection and
histories, all three evaluation predictor weights, predictions/labels,
metrics, timings, completion manifests and full stdout/stderr log. Note that
the current runner does not export a main-selection predictor; its saved
predictors are the conditional evaluation ensembles.

Verification must include:

1. Source/data/input hashes and all completion manifests; exact HP prefix
   pairing and requested configuration, complete canonical split sizes.
2. Recompute accuracy and log loss from all six saved prediction arrays.
   The existing float32 log-loss tolerance is 1e-7; do not silently loosen it.
3. Independently load all six saved evaluation predictors using the frozen
   source and saved preprocessing, replay test predictions, and record maximum
   differences under a predeclared absolute tolerance (1e-5 for probabilities).
   The runner's `validate_evaluation` checks saved arrays, **not weight replay**.
4. Build a readable summary and preserve the exact full archive outside the
   ephemeral Colab runtime. Record archive SHA-256 and ZIP integrity; if
   published, confirm remote bytes and server digest before claiming delivery.

No completed experiment or successful verification is claimed by this protocol.
