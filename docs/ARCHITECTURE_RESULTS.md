# Architecture experiments

## Single MLP versus TabPack with 16 initial candidates

On 14 December, three paired runs on California Housing (Tesla T4) matched the MLP
to the final ensemble's logical parameter count within 0.065% in each pair.
TabPack reduced mean test RMSE by 7.01% relative to the single MLP. The MLP
used less peak GPU memory during training and had lower inference latency.
See the [report and reproduction command](../reports/single_mlp_20261214/report.md)
and the [six runs](../reports/single_mlp_20261214/per_run.csv).

## Two-model pilot

This is an exploratory extension to the main model-count question. It uses the
full California Housing splits but only **two** initial models. These results
cannot establish the behavior of 16/32/64-model TabPack or reproduce Figure 8.
Each main seed independently samples hyperparameters and trains/selects a
complete ensemble. The same seeds and sampled configurations were used across
variants. RMSE is calculated on the test set in original target units.

| Seed | ReLU 384 | GELU 384 | SiLU 384 | ReLU 256 | ReLU 512 | Single matched |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.426310 | 0.438767 | 0.440183 | 0.425962 | 0.427949 | 0.438125 |
| 1 | 0.465405 | 0.469578 | 0.472320 | 0.463037 | 0.460944 | 0.453866 |
| 2 | 0.438706 | 0.463690 | 0.467886 | 0.432732 | 0.439441 | 0.431355 |
| Mean | 0.443473 | 0.457345 | 0.460130 | 0.440577 | 0.442778 | 0.441115 |
| Population SD | 0.016313 | 0.013355 | 0.014220 | 0.016120 | 0.013675 | 0.009430 |

In this small pilot, ReLU obtained lower RMSE than GELU and SiLU in all
three paired runs. Width 256 improved on width 384 in all three pairs, with
mean paired RMSE difference −0.002896. Width 512 and the single-network
comparison changed direction across seeds. These are small-sample observations;
no general superiority or equivalence follows from three runs. Multiple variants were inspected on the same test set, so results
are exploratory and must not be treated as an untouched final evaluation.

The single network was matched to the *logical parameter count of the selected
ReLU ensemble* separately for each seed. Two candidate optimizer configurations
were trained; validation selected the candidate. Depth, dropout and embedding
size were fixed, so this is a limited search, not a fully tuned single-model
baseline. Counts and matching gaps are in each seed's `matching.json`.
Mean training times were 144.2 s (ReLU 384), 143.2 s (width 256), 142.7 s
(width 512), and 236.8 s (single; both trials included). These are MPS timings,
not Colab T4 or paper A100 measurements; peak GPU memory is unavailable on MPS.
The predictor's physical parameter allocation is recorded separately from the
logical count. Equal parameters do not imply equal runtime or memory.

Runs used Apple MPS, PyTorch 2.7.1, Muon BF16 and
`PYTORCH_ENABLE_MPS_FALLBACK=1`. Adam bias correction executes in CPU float64
and is transferred back to MPS. MPS peak-memory measurement is unavailable.
The three activation variants ran as separate jobs with identical seeds and
sampled configurations. ReLU was also repeated in the width job; predictions
and reported test RMSE match the activation job for each seed.

Raw data, configurations, predictions, model states, training histories,
SHA-256 manifests and logs are in:

- `results/architecture/mps-two-model-activations/`;
- `results/architecture/mps-two-model-silu/`;
- `results/architecture/mps-widths-single-two-trials/`.

All completed manifests were checked and RMSE was recalculated from stored
predictions. The width/single job was interrupted after seed 0 and resumed;
`run-part-1.log` and `run-part-2.log` preserve that history. The original
activation job was run by a different session and its text log was not retained;
its structured artifacts and source fingerprints remain available.


The completed pilot is preserved in
`tabpack-verified-local-20261116-complete-architecture.zip`, available in the
private repository's [November 16 release](https://github.com/MilordEv/rs-tabPack/releases/tag/experiment-block-2026-11-16).
Download instructions and checksums are in `results/archives/README.md`.
The N=16 activation extension completed all nine full trainings on November 29:
ReLU/GELU/SiLU at width 384, selection seeds 10/20/30, with GPU replay verified.
Mean test RMSE was 0.421892 / 0.430354 / 0.431176 respectively; both alternatives
were worse and slower in all three paired seeds. See the separate
[activation results](ACTIVATION_RESULTS.md) and [protocol](ACTIVATION_PROTOCOL.md).
The unchanged new archive is preserved locally with verified SHA-256 and ZIP
integrity; independent CPU replay passed for all nine models and 18 prediction
arrays. The [local report](../reports/activation_20261129/report.md) contains
all seed-level results and plots. The unchanged archive is published in the
private [activation release](https://github.com/MilordEv/rs-tabPack/releases/tag/activation-block-2026-11-29), with server-reported size and SHA-256
matching the verified local file. This activation block is complete under its
protocol criteria. These runs use a different device, scale and seeds from this
pilot; their means and SD must not be pooled with the N=2 results above.

The N=16 width comparison was subsequently run as a separate block: all nine
fresh full selections at widths 256/384/512 and seeds 10/20/30 completed on
T4. GPU replay and independent local CPU replay passed for all nine models
and 18 split arrays. The unchanged archive passed SHA-256 and integrity checks;
the unchanged archive is published in the private [width release](https://github.com/MilordEv/rs-tabPack/releases/tag/width-block-2026-11-29)
with matching server size and SHA-256. This width block is complete. See [width results](WIDTH_RESULTS.md)
for the verified report and limitations.
