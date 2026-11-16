# California Housing: independent selection study

The question is whether the number of initial base models changes the final
ensemble's accuracy and cost. We compare 16, 32 and 64 models on the same
train, validation and test splits, using the authors' pinned implementation.
For each size we repeat the *entire selection* for seeds 0, 10 and 20. Each
selection is then retrained with seeds 1, 2 and 3, as in the paper's
conservative evaluation protocol. Those three retrainings are conditional on
the selected configurations; they are not three independent selections.

Run after the pinned source and data have been downloaded and dependencies
installed (see README):

```bash
python scripts/run_scale_study.py --device cuda
```

To begin with a smaller budget:

```bash
python scripts/run_scale_study.py --models 16 32 --main-seeds 0 10 20 --device cuda
```

The script prints the mean and sample standard deviation of the selection-level
means, and the paired per-seed differences. With only three selection seeds,
these are exploratory estimates, not proof of equivalence or a significance
test. The same selection seed produces nested samples of hyperparameters
across pack sizes, although different tensor shapes need not produce identical
initial weights or batches. Preprocessing remains fixed at seed 0.

Each completed run is saved under `results/full-<fingerprint>/`, including
settings, selected configurations, histories and test predictions. The
selection-level table is written after every completed cell to a configuration-
specific `results/scale_study/<fingerprint>/per_selection.csv`. Existing complete cells can be resumed
when their fingerprints match, but outputs are local to the runtime: copy the
entire `results/` directory to persistent storage before a Colab session ends.
These output paths are ignored by Git; preserve the resulting archive explicitly.
Only one scale study can run in a checkout at a time. Do not run the underlying
California runner concurrently with the same cell in the same checkout.

Runtime and peak memory in the selection-level table describe the initial
selection only. Evaluation-time measurement has a different boundary in the
original runner and should not be mixed with selection time. Record the GPU,
CUDA and dependency versions from `config.json`; compare speed only on the same
hardware and software. Numbers printed by a smoke test are not study results.

On an Apple Silicon host, `--device mps` is an optional local fallback, for
example with `PYTORCH_ENABLE_MPS_FALLBACK=1` if required by the backend. Some
operations may execute on CPU. Muon's BF16 behavior is not independently probed
on MPS; log the software and fallback configuration and do not compare these
timings directly with CUDA. MPS memory fields are snapshots at the end of each
measurement, not peak allocations, and are not comparable to CUDA peak fields.
