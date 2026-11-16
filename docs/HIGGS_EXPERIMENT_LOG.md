# Experiment log: Higgs Small

## 2026-11-16 — Colab T4 series

- **Purpose:** compare candidate counts 16, 32 and 64 with the reconstructed Higgs Small pipeline and pinned author implementation.
- **Design:** fixed predefined train/validation/test split; main selection seed 0; conditional evaluation seeds 1, 2 and 3 for each candidate count. The evaluation seeds are not independent reruns of selection.
- **Outcome:** all three configurations completed. Test accuracy mean ± population SD: 16 = 0.7294917559 ± 0.0005683581; 32 = 0.7304776475 ± 0.0009068148; 64 = 0.7330613633 ± 0.0006095673.
- **Main-stage cost:** 16 = 208.9096 s and 378.839 MiB peak allocated; 32 = 455.2901 s and 710.795 MiB; 64 = 978.1488 s and 1421.966 MiB. These values exclude the evaluation retraining stages and are CUDA allocator measurements, not total GPU usage.
- **Remote validation:** the orchestrator verified SHA-256 checks for 15 `complete.json` manifests and recalculated nine accuracies from their saved test predictions in Colab. Independent local checks subsequently passed for the 15 manifests, nine accuracies and three summaries.
- **Archive:** `/content/higgs-t4-results.zip`, 121,719,441 bytes; SHA-256 `03af07d41ea3b6e961f28e49dbde55215e39a8c0b16741cfbc814732a2cdce58`. The archive was copied to `results/archives/higgs-t4-results.zip`; the local SHA-256 matches. Independent content checks passed; three log-loss recomputations differed by at most 5.96e-8 and passed a 1e-7 absolute tolerance. The exact cause of the difference was not established.
- **Notebook:** [Colab copy](https://colab.research.google.com/drive/1IyeX62qqY7Ux_WxEVDPDr8NOY45CPc3E) verified on Drive: it contains all three summaries and the verification code with output. The full archive is also preserved locally.
- **Next:** retain the verified archive and inspect config, device, versions, per-seed scores, histories and timing boundaries when interpreting results; run independent main selections if compute permits. Keep the historical transcribed summary separate.

## 2026-11-16 — interrupted MPS attempt

An MPS run with 16 candidates was stopped during main selection to free the accelerator when the Colab T4 series was underway. It produced no completed selection and no test evaluation. The log and interruption notice are in `results/higgs-runs/fcd1990b8bb873255a4d/`; the attempt is not a research result. MPS and T4 timings are not directly comparable.
