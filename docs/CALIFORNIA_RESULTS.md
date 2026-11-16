# California Housing: current verified results

Snapshot as of 16 November 2026. The raw artifact checks below concern only
results available locally. The separate T4 archive has been transferred and checked as described below.

## Main question: number of initial base models

The following two runs use the pinned author's implementation. Each has one
initial selection (seed 0), followed by three conditional retrainings (seeds
1–3). The ± values are population SD across those retrainings, not uncertainty
across independent selections.

| Initial models | Test RMSE, mean ± SD | Hardware | Local evidence |
|---:|---:|---|---|
| 16 | 0.423031 ± 0.001175 | Apple MPS, CPU fallback enabled | `results/full-102cff9ce3bc13508dcc/` |
| 32 | 0.417247 ± 0.000775 | Apple MPS, CPU fallback enabled | `results/full-05641bd37330257caaa8/` |

All six RMSE values were recomputed from stored test predictions and matched
the per-seed records. These two rows alone do not establish a stable effect of
model count: there is only one selection per size. The fallback includes CPU
execution for at least `aten::nonzero_static`. MPS memory readings are end
snapshots rather than GPU peaks, and these times cannot be compared with T4.

The working Colab displayed a 64-model, seed-0 T4 summary and seed-10
summaries for 16/32/64 models. The local archive has matching SHA-256; 21 saved RMSEs, seven selection hashes and seven summaries were checked independently. See `docs/EXPERIMENT_LOG.md` for the displayed figures and
provenance. They are separate from the MPS table above.

## Extension: base-model architecture

This experiment uses the team's own implementation, two initial models, the
same fixed split, and three independent paired selection/training seeds
0, 1 and 2. These SD values are across independent full runs and therefore
must not be compared as if they were the conditional SDs above. Validation
selects ensemble members and single-network hyperparameters; the test set
has already been examined in the project.

| Variant | Test RMSE, mean ± population SD | Mean paired difference vs ReLU 384 | Mean recorded training time, s |
|---|---:|---:|---:|
| ReLU, width 384 | 0.443473 ± 0.016313 | reference | 144.25 |
| ReLU, width 256 | 0.440577 ± 0.016120 | −0.002896 | 143.22 |
| ReLU, width 512 | 0.442778 ± 0.013675 | −0.000695 | 142.68 |
| One parameter-matched MLP | 0.441115 ± 0.009430 | −0.002358 | 236.80 |

The single MLP matches the **final logical parameter count** of the selected
ReLU ensemble for each seed, with relative gaps +0.0449%, −0.1337% and
−0.0020%; two candidate optimizer settings were selected by validation. It
fixes depth 3, dropout 0.1 and embedding dimension 32. Its recorded time is
the sum of two candidate trainings; an ensemble row is one packed training.
The comparisons are therefore not matched for tuning budget, elapsed time,
physical padding or memory. Timings were not established by a controlled
isolated benchmark; MPS GPU peak memory was not measured.

The separate paired activation experiment is recorded in detail in
`docs/EXPERIMENT_LOG.md`: ReLU 0.443473 ± 0.016313 and GELU 0.457345 ±
0.013355; SiLU is 0.460130 ± 0.014220. Each has three independent full runs
at the same initial model count and width. See `docs/ARCHITECTURE_RESULTS.md`
for all paired values. Final selected checkpoint count may exceed two and differs by variant.
These small experiments do not establish a general ranking across seeds,
datasets, model counts, or hardware. The independent implementation has a
known exact-tie difference from the author implementation and a small CPU BF16
numerical discrepancy; their effect on full-run metrics remains unknown.

## Verification and preservation

- `results/architecture/mps-widths-single-two-trials/` contains the width and
  single-network runs. All 12 test RMSEs were recalculated from their saved
  prediction arrays; all 18 per-cell and single-trial SHA-256 manifests
  matched. Single-network trials were selected by validation RMSE.
- The width/single config SHA-256 is
  `3add73a659b4231d94db04719e875426227a091541356c798fad1823773f5198`;
  `summary.csv` SHA-256 is
  `1234122fb861f1998d45a03577915689d6b0fd27bfe0ba1ac8d9e8f92af73045`.
- Generated result directories are ignored by Git. They must be archived
  separately. The later local archive
  `results/archives/tabpack-verified-local-20261116-complete-architecture.zip`
  includes these results and SiLU. Source hashes and environment are in each
  run's `config.json`. The separate Colab archive is `results/archives/tabpack-t4-complete.zip`; its SHA-256 is `b6599ab754363cd9f0f0dc5936e845d69c5752c7183fc07003395c9571750eab`. The archive contains seven configurations: selection seeds 10 and 20 for 16/32/64 initial models, plus seed 0 for 64 models. All 21 saved test RMSEs, seven selection hashes and seven summaries passed local checks. It does not include predictor weights or completion manifests, so these checks do not establish that those missing artifacts can be recovered.
