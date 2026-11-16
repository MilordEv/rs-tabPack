# Experiment log

## 16 November 2026: preparation and independent rerun

- The original [Colab notebook](https://colab.research.google.com/drive/1UbbcJ1SNbPizCaVSt0rrBaNcaBzhyvfY)
  contains the earlier Higgs code and its displayed summary. The old predictions
  and weights have not been recovered.
- The six historical California RMSE values were recomputed from the saved
  predictions and matched their recorded values.
- The 13 existing model and optimizer tests passed on CPU. Small CPU and Apple
  MPS smoke tests checked the new pipelines; smoke scores are not research results.
- A complete California run with 16 initial models, one selection seed (0) and
  three conditional retraining seeds (1, 2, 3) obtained test RMSE
  **0.423031 ± 0.001175** (population SD). Its artifacts are in
  `results/full-102cff9ce3bc13508dcc/` in this working copy. This is one
  selection, so it does not establish the effect of model count.
- That run used Apple MPS with `PYTORCH_ENABLE_MPS_FALLBACK=1`: the greedy
  selection's `nonzero_static` operation fell back to CPU. The stored MPS
  memory snapshots are not peaks. Its timing cannot be compared directly
  to the historical T4 measurements. Environment details and a `pip freeze`
  snapshot accompany the run.
- On the same MPS setup, 32 initial models and selection seed 0 produced
  **0.417247 ± 0.000775** across the three conditional retrainings. The
  checked run is `results/full-05641bd37330257caaa8/`; one selection per size
  is insufficient to establish a stable improvement.
- A separate T4 run with 64 initial models and selection seed 0 completed in
  the [working Colab copy](https://colab.research.google.com/drive/1_FdpYq68UfYHISGFjPMxKjaKzIOXJm8l):
  **0.416535 ± 0.001439**, main run 328.74 s, peak allocated 671.90 MiB.
  The notebook shows the saved summary; its archive is stored locally; its SHA-256 matches the Colab value and available prediction, selection-hash and summary checks pass. Do not mix T4 and MPS timings.
- The same working Colab displays completed selection-seed 10 results:
  16 models **0.421252 ± 0.001445**, 32 models **0.416717 ± 0.000693**,
  and 64 models **0.415851 ± 0.001180**, each with three conditional
  retrainings. The transferred archive has a matching SHA-256; available prediction, selection-hash and summary checks pass.
- A separate Higgs Small T4 series completed for 16/32/64 candidates. Colab
  verification and the exact displayed accuracy, timing and archive hash are
  recorded in `docs/HIGGS_RESULTS.md` and `docs/HIGGS_EXPERIMENT_LOG.md`;
  the local archive SHA-256 matches; independent checks pass for 15 manifests, nine accuracies and three summaries. Three log-loss recomputations differ by at most 5.96e-8 and pass a 1e-7 absolute tolerance; the numerical cause was not established.

## 16 November 2026: activation extension on California Housing

The independent implementation was run with two initial base models, width
384, and the same sampled hyperparameters and seed for ReLU and GELU. Each row
is a separate full selection and training run on the predefined California
split. Selection used validation; RMSE below is on test. This is an extension
of the model-count question, not a reproduction of the paper's Figure 8.

| Selection seed | ReLU RMSE | GELU RMSE | GELU − ReLU | Selected checkpoints ReLU / GELU | Final logical parameters ReLU / GELU |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.426310 | 0.438767 | +0.012458 | 3 / 3 | 743,763 / 743,763 |
| 1 | 0.465405 | 0.469578 | +0.004173 | 5 / 7 | 190,005 / 266,007 |
| 2 | 0.438706 | 0.463690 | +0.024984 | 4 / 4 | 942,020 / 806,596 |

Mean test RMSE ± population SD (`ddof=0`) is **0.443473 ± 0.016313** for
ReLU and **0.457345 ± 0.013355** for GELU. The paired GELU−ReLU difference
is **+0.013872**, with sample SD **0.010477** (`ddof=1`, three pairs).
These results are exploratory: three seeds, two initial models and one dataset
are insufficient to establish a general activation ranking. The test set has
already been examined in the project. Different checkpoints from the same base
model may be selected, explaining why the final ensemble may contain more than
two members. Its final size and parameter count are outcomes of selection, not
fixed controls.

The runs used Apple MPS with `PYTORCH_ENABLE_MPS_FALLBACK=1`; GPU memory peaks
were not measured, and time cannot be directly compared with CUDA/T4. Results,
predictions, selected hyperparameters, model states and per-cell checksum
manifests are in `results/architecture/mps-two-model-activations/`. All six
prediction files were checked against their recorded RMSE. The SHA-256 of
`config.json` is `c2afaaebad710f8deea7cc0332ed6ee72b34ba25508e5c11e6b4dd131395f925`;
that of `summary.csv` is
`6dcba830eb1ed8fb0be5a8cd67a97ccd0b80e9c946cbf1b68d3ff6280ce71ee4`.
These results are included in the verified local results archive; generated
results directories are ignored by Git and must be preserved separately.

The same two-initial-model pilot also completed SiLU, widths 256/512 and a
parameter-matched single network. The complete paired table and protocol are
in `docs/ARCHITECTURE_RESULTS.md`; `docs/CALIFORNIA_RESULTS.md` separates
the independent architecture seeds from the conditional main-study seeds.
The 16/32 MPS main results and all completed local architecture outputs are
preserved in `results/archives/tabpack-verified-local-20261116-complete-architecture.zip`,
SHA-256 `0b03be703b922e29ce39f8eda0d2f296b1a37518c59ade4b3b9eceb9ba219940`.
It does not contain the remote Colab outputs.

### CPU numerical checks against the author implementation

At identical copied weights, three heterogeneous small ReLU models matched the
author's forward pass, gradients and three Muon/AdamW steps in the existing CPU
FP32 and BF16 tests (`tests/test_reference_parity.py`). A new comparison of
greedy selection agreed on 30 fixed random continuous candidate pools. This
does not establish full training parity: dropout sequences, stopping dynamics,
GPU backends and end-to-end quality and speed remain unverified.

Two limitations were found and have reproducible tests:

- Exact score ties are resolved differently. For zero target and candidate
  predictions `[[1, 2], [0, -3], [-2, -1], [-2, 3]]`, with maximum size 2,
  our greedy selection chooses indices `[0, 1]`; the author's chooses `[0, 2]`
  by the individual candidate score. Both ensembles have the same current
  validation RMSE, but different predictions can change later online selection.
  Whether this affected any completed experiment is unknown: saved histories
  contain selected member IDs and scores, but not the competing predictions
  or all candidate scores at each greedy step. They cannot establish whether
  the relevant ties occurred.
- On CPU with eight features, depths 1/3/2, widths 64/128/384 and embeddings
  8/16/32, identical starting weights and BF16 Muon, maximum parameter
  differences after steps 1, 2 and 3 were approximately `1.49e-8`, `1.49e-8`
  and `8.85e-6`; maximum gradient differences were `0`, `2.98e-8`, `2.98e-8`.
  A strict absolute tolerance of `2e-6` therefore fails at step 3. The test is
  marked expected failure pending investigation; the origin of the small gradient
  differences and their impact on full training remain open. No trainer was changed while
  the experiments were running.

  A follow-up CPU probe supports BF16 rounding sensitivity as the immediate
  mechanism in this particular case. At step 3, Muon inputs differed by at most
  `1.16e-9` in FP32, but casting to BF16 produced four unequal entries in the
  first backbone matrix and one in the second; the third had none. When the
  same gradient tensor was supplied to both optimizers before every step, the
  maximum weight difference remained `1.49e-8` throughout all three steps.
  This does not prove an effect on final scores or full-run equivalence; the
  corresponding MPS and CUDA behavior has not been checked by this probe.

Further outputs should be added here only after their saved predictions and
summaries have been checked. The independent multi-selection and architecture
studies are exploratory and should report paired selection-level results.
