# Architecture extension: reproducible protocol

The primary question is still the effect of the number of base models. This
extension investigates the base model family; it does not reproduce Figure 8.

Each main seed independently samples configurations, initializes the models,
trains the full pack, selects checkpoints on validation and evaluates that
selected predictor on test. The same main seeds and sampled hyperparameters are
used for ReLU, GELU, SiLU and the homogeneous widths 256/384/512. Report
paired per-seed differences; the three runs do not make an equivalence test.
This differs from the paper's conservative protocol, which repeats training
only after one initial selection.

For each seed a single ReLU network is matched to the *logical* parameter count
of that seed's selected ensemble, including repeated checkpoints. Four sampled
optimizer configurations are candidates by default; training for every trial
is included in the reported total, and only validation chooses the winner.
Depth, dropout and embedding dimension are fixed for this single-model control,
so it is a limited tuning budget, not proof of the best single model. Record
actual physical parameters, inference latency, observed time and memory
separately; equal parameter counts are not equal compute budgets.

Example commands after fetching the pinned sources and California data:

```
python scripts/run_architecture_study.py --quick --device cpu --n-models 2 --main-seeds 0 --single-trials 1
python scripts/run_architecture_study.py --device cuda --n-models 16 --main-seeds 0 1 2 --single-trials 4
```

`--quick` is only a functional check: 256/64/128 rows, one epoch. Do not
interpret or report its numerical metrics as experimental results. `--max-epochs`
is likewise a diagnostic cap. Files include raw predictions, per-run and
summary CSV, sampled/selected settings, selection histories, model state,
matching information, single-model trials, preprocessing, hardware and hashes.
Archive the output before a Colab runtime disappears. The script can resume a
completed run after checking test labels and stored RMSE.

Apple MPS is an additional execution option. `PYTORCH_ENABLE_MPS_FALLBACK=1`
and the effective Muon dtype are recorded in config.json. Because MPS cannot
represent float64, the optimizer performs Adam bias correction on CPU in
float64 and copies the small vector back each update. This may make performance
unrepresentative; MPS peak memory is reported as unavailable. Compare timings
only under the same device and software conditions.
