# Full repeats of the implementation comparison — 5 December 2026

The user requested correction of the limited repetition in the 29 November
comparison. This follow-up compares the complete selection-and-retraining
procedure of the own and pinned author implementations on California Housing.
It is an exploratory follow-up: test results have previously been inspected.

## Fixed design

Three fresh full repeats run in the same Colab T4 session, sequentially:

| Selection / HP seed | Conditional retraining seeds | Method order |
|---|---|---|
| 0 | 1, 2, 3 | upstream, own |
| 10 | 11, 12, 13 | own, upstream |
| 20 | 21, 22, 23 | upstream, own |

Each repeat starts both implementations from a freshly sampled shared pool of
16 candidate hyperparameter configurations. Both implementations perform their
own complete selection, followed by three retrainings of the selected
configurations. There are 24 training stages in total: six main selections
and eighteen conditional retrainings. Common seed labels within a pair do not
imply identical weights or batch permutations across implementations.

Fixed conditions match the historical comparison: full predefined California
train/validation/test splits; train-fitted preprocessing with seed 0; width 384;
ReLU; training/evaluation batches 256/512; model patience 16, ensemble patience
32; greedy selection without replacement, at most 32 checkpoints; no epoch cap.
The pinned upstream/data revisions and installed versions are saved by the
runner. Model/trainer source is unchanged; only orchestration exposes selection
seed, evaluation seed offset and method order.

The order is alternated but is not fully balanced with three repeats. Time and
memory are descriptive measurements on the assigned GPU. Training time includes
progress logging, transfer and predictor materialization, and excludes shared
preprocessing and post-training serialization. Memory is the PyTorch allocated
and reserved peak, not total device usage. Each final predictor has three
inference warmups and twenty synchronized batch measurements (up to 512 rows).

## Analysis and preservation

The independent unit is the complete selection repeat. First calculate the
mean of the three conditional retraining scores for each selection and method;
then report the mean and population SD across the three selection means.
Report all three own-minus-upstream differences and within-repeat time ratios.
Do not treat the nine conditional scores as nine independent full experiments.
No claim of statistical equivalence is made from the operational tolerances.

Historical results from 29 November are preserved separately and are not pooled
with the fresh three-repeat series. Repeating seed 0 is an intentional control;
it does not add a fourth independent seed.

Each repeat must pass manifest/source checksum checks, recomputation of six test
RMSEs and GPU replay of six saved predictors. The complete series must be
archived and saved outside transient Colab storage before durable completion is
claimed. Independent local replay is a subsequent verification, not training.

## Entry points

- Notebook: `notebooks/TabPack_full_comparison_20261205.ipynb`
- Builder: `python scripts/build_full_comparison_notebook.py`
- Runner example: `python scripts/run_comparison.py --suite reproduction --device cuda --n-models 16 --seeds 3 --main-seed 10 --eval-seed-offset 10 --method-order own-first --output results/full_comparison_20261205/main-10`

The notebook's result aggregate records the number of full repeats explicitly.
Training results and their verification status must be read from saved artifacts;
the existence of this protocol or notebook does not demonstrate completion.

## Execution note

A backup ZIP of the completed seed-0 run was created from the Colab terminal
while seed 10 was executing. This used CPU and disk resources on the same VM;
the magnitude of any timing effect was not measured. No other GPU training was
run concurrently. Treat timing differences as descriptive, especially for
seed 10, rather than as an isolated implementation microbenchmark.

## Preservation failure and separate recovery

After unsuccessful transfer attempts, Colab ended the session. Reconnection
reported `ARCHIVE_EXISTS: False` and only `.config` / `sample_data` in `/content`.
The GPU weights cannot be independently replayed locally. The UI-observed
numerical evidence and GPU-verifier output are retained with this limitation.

A separate local CPU recovery attempt used the same design and seed grid,
with intended per-stage saves under `results/full_comparison_20261205_cpu`.
It was stopped before completing the first epoch after several minutes, inside
the upstream Muon matrix calculation. No CPU selection or retraining completed.
It is not a replay of the GPU weights and is never pooled with GPU measurements.
CPU and GPU RNG/numerical paths can produce different selections and results.
