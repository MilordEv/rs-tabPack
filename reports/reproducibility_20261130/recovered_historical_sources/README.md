# Exact historical source recovery — 30 November 2026

This directory preserves byte-verified historical files separately. No historical
archive, active runner, experiment record or trained model was modified. No new
training was performed to obtain this evidence.

## Higgs: five recorded source files recovered

All three historical configurations in `higgs-t4-results.zip` record the same
five `source_sha256` entries. Four current files already match their recorded
SHA-256 and also match Git history. The fifth, `scripts/run_higgs.py`, is
recovered by undoing exactly the float32 validation-tolerance change:

```python
# Remove these two lines:
# Float32 reductions can differ by one rounding step across platforms.
loss_tolerance = 1e-7 if proba.dtype == np.float32 else 1e-12
# In the following np.isclose condition, replace atol=loss_tolerance by atol=1e-12.
```

The exact whitespace-preserving replacement is recorded in `provenance.json`.
The resulting complete file hashes to
`838fba25b53a748173e2cadf815f031ba3272cc08c62e196f504989a17901dc8`,
exactly matching all three historical configs. This establishes byte identity
under the usual SHA-256 assumptions, not merely functional similarity.
The old and current runner differ only in this saved-probability validation
condition; the training call is unchanged. The recovered strict tolerance
may reject cross-platform float32 rounding, so this snapshot is evidence,
not a replacement for the current verification runner.

## California: the additional N=64 / main-seed-0 source is available

The configuration `full-eea638bc565df923e2a3/config.json` records
`run_colab_reproduction.py`, not `run_multiseed.py`. Git commit
`04d4547fd8fb689c4104b2f4d079f212b7b69636` contains its exact runner:
SHA-256 `8d88be020df16ffbca9e8d40720a8625f84cedd816bfe1e33dee993616e851de`.
All four source files recorded by that configuration are preserved here and
match their recorded hashes.

The six paired main-seed-10/20 California configurations instead reference
`run_multiseed.py`, SHA-256
`3d45f9c334ec78aa887d8f01e23e63ffd7d426f7ad261c1c7cf5b4e68055be96`.
That file was not recovered: no exact Git object, notebook or source snapshot
was found. Bounded literal reconstructions did not match and are not saved.
The limitation therefore applies to those six runs; California predictor
weights and completion manifests remain unavailable for the archived series.

`SOURCE_SHA256SUMS.json` covers the nine preserved files. `provenance.json`
links each to the original configurations and records the reconstruction.
This recovers declared source files only. It does not establish a fresh
installation, reproduce training, restore missing weights, or prove that all
unrecorded runtime inputs have been recovered.
