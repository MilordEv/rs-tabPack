# Higgs Small: T4 results

A completed Google Colab series compared TabPack† with 16, 32 and 64 initial candidate models on the fixed Higgs Small split. The runs used one main selection seed (0) per candidate count, followed by three conditional evaluation retrainings (seeds 1, 2 and 3). The table reports test accuracy as mean ± population standard deviation (`ddof=0`). Main time and peak allocated GPU memory refer to the main selection stage, not the sum of the evaluation retrainings.

| Initial candidates | Test accuracy, mean ± SD | Main training, s | Main peak allocated, MiB |
| ---: | ---: | ---: | ---: |
| 16 | 0.7294917559 ± 0.0005683581 | 208.9096 | 378.839 |
| 32 | 0.7304776475 ± 0.0009068148 | 455.2901 | 710.795 |
| 64 | 0.7330613633 ± 0.0006095673 | 978.1488 | 1421.966 |

On this particular selection and evaluation protocol, accuracy increased with the number of candidates, while main-stage training time and allocator peak also increased. These observations are **not** three independent selection runs and do not establish the distribution of the complete selection procedure. They also do not establish that the trend transfers to the paper's 17-dataset average or to other hardware.

The paper's Table 14 reports 0.7317 ± 0.0010 accuracy for TabPack† on Higgs Small with 64 candidates and ten evaluation seeds. The preprocessing in this project follows a reconstructed TabM-style noisy quantile transform; exact agreement with the authors' original preprocessing has not been established. Seed counts and potentially other implementation conditions differ, so the paper's value is a reference, not a direct equivalence test.

## Evidence and current location

The current `scripts/run_higgs.py` uses an absolute tolerance of `1e-7` for log-loss verification only when the saved probabilities have float32 dtype. Historical results and their recorded source hashes have not been changed. This runner change creates a new fingerprint for future runs and does not establish equivalence with the historical code.

The orchestrator checked the completed artifacts **in the Colab runtime**: SHA-256 checks passed for 15 `complete.json` manifests, and all nine recorded accuracies were recalculated from saved test predictions. The archive is now preserved locally as `results/archives/higgs-t4-results.zip`, 121,719,441 bytes; its SHA-256 matches the Colab value `03af07d41ea3b6e961f28e49dbde55215e39a8c0b16741cfbc814732a2cdce58`. Independent local checks passed for 15 completion manifests, nine saved prediction accuracies and three summaries; ZIP integrity and archive SHA-256 also passed. Three recomputed log-loss values differed from the recorded float32 values by at most 5.96e-8, within an absolute tolerance of 1e-7; the exact numerical cause has not been established.

A [Colab copy](https://colab.research.google.com/drive/1IyeX62qqY7Ux_WxEVDPDr8NOY45CPc3E) was checked on Drive: it contains the three summaries and verification code with output. The checked notebook is not a substitute for the separately preserved full archive. The older `results/higgs/summary.json` is a transcription from a different Colab session without the underlying prediction and selection artifacts. Do not treat the new execution as proof of the precise code or preprocessing used in that historical run.

The complete setup, metric definitions, measurement boundaries and resumption procedure are in [HIGGS_STUDY.md](HIGGS_STUDY.md); the execution record is in [HIGGS_EXPERIMENT_LOG.md](HIGGS_EXPERIMENT_LOG.md).


The unchanged archive is also available in the private repository's
[November 16 release](https://github.com/MilordEv/rs-tabPack/releases/tag/experiment-block-2026-11-16).
See `results/archives/README.md` for download and SHA-256 verification commands.
