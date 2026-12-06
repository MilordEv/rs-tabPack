# Own-versus-author comparison on California Housing

**6 December full comparison is complete and preserved locally.** All three
archives passed SHA-256, CRC and 79-file manifest checks per archive. All
18 saved predictors passed independent CPU replay with archived source and
weights. The [artifact-based report](../reports/full_comparison_20261206/report.md)
supersedes the historical UI record for the full-repeat comparison.

| Implementation | RMSE, mean ± SD across three selection means | Mean selection + three retrainings, s |
|---|---:|---:|
| Author | 0.420578 ± 0.000956 | 242.73 |
| Own | 0.421196 ± 0.000893 | 269.19 |

Each implementation has three fresh selections and three conditional
retrainings per selection: 24 training stages across both methods. Own minus
author mean RMSE is +0.000619; own wins 1/3 full repeats. The mean paired
time ratio (own / author) is 1.104. These three full repeats provide a
descriptive comparison; they do not establish statistical equivalence.
The [preservation record](FULL_COMPARISON_RECOVERY_20261206.md) lists archives,
checksums and local replay evidence. November 29 and December 5 results
remain historical and are not pooled into the December 6 series.

**5 December follow-up:** three fresh full selections per implementation and
three retrainings per selection have completed and passed GPU verification.
The [new numerical report](../reports/full_comparison_20261205_ui/report.md)
records all 18 retraining scores and separates between-selection variability.
The large archive was not transferred before Colab expired. Reconnection
confirmed an empty runtime, so the GPU weights are lost and cannot be replayed
locally. A local CPU recovery attempt was stopped before the first epoch completed;
it produced no completed training stage. This loss led to the separately
preserved December 6 recovery series above. The November 29 study
below remains historical.

Experiment date: 29 November 2026. **All eight training stages completed on
Colab T4; the result archive is now preserved locally and independently
verified, including CPU replay of all six saved predictors using archived
source.** The [final local report](../reports/comparison_20261129/report.md)
contains the table and graph generated from the preserved run.

The earlier [UI-observation report](../reports/comparison_20261129_ui/report.md)
is retained as a historical record of what was observed before the archive
arrived. It is superseded by the local artifact-based report. The new archive
is now published unchanged in the private
[comparison-block-2026-11-29 release](https://github.com/MilordEv/rs-tabPack/releases/tag/comparison-block-2026-11-29).
GitHub reports the same SHA-256 and 110,826,215-byte size as the local archive.

The [fixed protocol](COMPARISON_PROTOCOL.md) uses 16 initial candidates, shared
preprocessing and initial hyperparameters, one selection per implementation
(seed label 0), and three conditional retrainings (labels 1–3). Each
implementation selects its own ensemble. Nominal seed labels do not pair
initial weights, dropout draws or batch permutations. No new architecture
hypotheses were included.

## Measured results

| Nominal seed | Author test RMSE | Own test RMSE | Own minus author |
|---:|---:|---:|---:|
| 1 | 0.420453365 | 0.421735993 | +0.001282627 |
| 2 | 0.419326311 | 0.422102967 | +0.002776656 |
| 3 | 0.420366624 | 0.422899560 | +0.002532936 |

The own implementation has higher RMSE in all three nominal-seed comparisons.
These are not matched-weight comparisons; the difference is descriptive.

| Implementation | Test RMSE, mean ± population SD | Main training, s | Retrainings total, s | Training total, s | Main peak allocated, MiB | Main peak reserved, MiB |
|---|---:|---:|---:|---:|---:|---:|
| Author | 0.420049 ± 0.000512 | 81.37 | 124.75 | 206.13 | 179.51 | 238.00 |
| Own | 0.422246 ± 0.000486 | 97.17 | 119.97 | 217.14 | 185.97 | 262.00 |

The own implementation has mean RMSE higher by **0.002197** (approximately
**0.523%** relative to the author result), and total measured training time is
**1.05344×** the author's time. Both preconfigured point limits are satisfied:
RMSE gap ≤ 0.005 and total-time ratio ≤ 1.10. This operational check is **not**
a statistical equivalence or non-inferiority result. It supports a small
observed difference in this particular reduced-scale run.

| Implementation | Selected checkpoints after main | Selected checkpoints after retrainings 1/2/3 | Median batch latency, ms |
|---|---:|---|---:|
| Author | 10 | 11 / 13 / 8 | 2.119 |
| Own | 8 | 12 / 13 / 9 | 2.727 |

Inference uses warmed-up batches and median synchronized latency. These
predictors can have different membership, sizes and parameters, so the
latency comparison describes the resulting ensembles rather than identical
networks. A checkpoint count may exceed the number of distinct source models.
The same initial logical parameter count was 3,667,600 for each method; mean
final counts were 2,523,701.33 (author) and 2,899,286 (own), about 14.88% higher
for the own predictors. Main-stage time was about 19.42% higher, while summed
retraining time was about 3.83% lower. The +5.34% total-time difference is not
a fixed per-step speed difference: selected pools and resulting ensembles differ.

## Interpretation and limits

- SD is across three retrainings conditional on one selection per
  implementation; it does not measure variability across complete selections.
- The fixed execution order was author first, own second. Timing is descriptive
  for this shared GPU session, not a randomized hardware benchmark.
- Measured training includes train/validation transfer and predictor
  materialization, and includes per-epoch progress logging and flushes. It
  excludes preprocessing and post-training result/model serialization.
  Allocated and reserved memory are CUDA allocator peaks, not total device memory.
- Known differences in initialization/RNG consumption, exact-score tie handling
  and BF16 arithmetic remain. This run alone does not attribute the RMSE gap
  to any one of those causes or establish full numerical equivalence.
- The initial duplicate-driver attempt was stopped and excluded. Only the
  clean rerun started around 16:44 UTC contributes to this table.
- The presentation was not edited. Historical November 16 results remain
  separate and retain their documented preservation limits.

## Verification and preservation status

The clean run completed on Tesla T4 with PyTorch 2.7.1+cu126. Artifact schema 2
preserves exact source snapshots, environment details, weights, predictions and
completion manifests. GPU verification at `2026-11-29T16:51:38.409541` UTC checked
six prediction files, 10 completion markers, 21 source files and 8 data files.
All six GPU predictor replays had maximum absolute prediction difference 0 on
4,128 test rows.

The user downloaded `tabpack-comparison-20261129-verified.zip`. It is preserved
at `results/archives/tabpack-comparison-20261129-verified.zip` and was extracted
under `results/comparison/imported-20261129/`. Local size is **110,826,215 bytes**;
SHA-256 is
`085ab8eab33f7048a7f3cf310584dd22f9dfc7bb130d4a5a903676b38f9497c0`, matching the
Colab value. ZIP CRC validation passed for all 233 entries. The archive is
also a published asset of the
[comparison-block-2026-11-29 release](https://github.com/MilordEv/rs-tabPack/releases/tag/comparison-block-2026-11-29);
the server-reported digest and byte size match the preserved local file.

The local verifier passed at `2026-11-29T17:38:20.771328` UTC on CPU, Python
3.12.14 and PyTorch 2.7.1, importing the archived source snapshot. It checked
all six prediction files, 10 completion manifests, 21 source files and 8
canonical data files. RMSE recomputed from each saved prediction array matched
the recorded value. CPU replay of each saved predictor differed from its
saved GPU predictions by at most **9.5367431640625e-7**, within the configured
absolute prediction tolerance `1e-5`; the largest absolute replay RMSE change
was **3.517670710273535e-9**. This is inference replay, not retraining on CPU.

The local evidence is
`results/comparison/imported-20261129/results/comparison/20261129-t4/verification.json`.
Run fingerprint:
`ab33f5023bc06400adf95905caab01a47f77042af0ec07257d966039c353d4c9`.
