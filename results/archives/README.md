# Preserved experiment archives

The ZIP files are assets of the private repository's [experiment-block-2026-11-16 release](https://github.com/MilordEv/rs-tabPack/releases/tag/experiment-block-2026-11-16), rather than Git blobs. The Higgs archive exceeds GitHub's 100 MiB file limit. Repository access is required to download the assets.

From the repository root, with GitHub CLI authenticated:

```sh
gh release download experiment-block-2026-11-16 --repo MilordEv/rs-tabPack --pattern '*.zip' --dir results/archives
(cd results/archives && shasum -a 256 -c SHA256SUMS)
```

`manifest.json` records byte sizes and SHA-256 checksums. All four original archives are preserved unchanged:

- `tabpack-t4-complete.zip`: seven California T4 configurations, including two complete paired 16/32/64 selection series; three retraining seeds per configuration.
- `higgs-t4-results.zip`: Higgs T4 16/32/64, one selection seed and three retraining seeds per size.
- `tabpack-verified-local-20261116-complete-architecture.zip`: local preservation bundle including the completed architecture pilot, available data, code snapshots and manifests.
- `tabpack-verified-local-20261116.zip`: earlier local preservation bundle, retained for provenance; prefer the complete-architecture bundle for the completed pilot.

Archive directory layouts differ. Inspect them and extract into a separate directory before copying any files into an existing checkout; historical code snapshots must not overwrite current source files.

The California T4 archive has saved predictions but lacks predictor weights, completion manifests and the exact historical `run_multiseed.py` source. The architecture pilot uses two initial candidates on California/MPS. These archives do not establish full training parity between the own and author implementations.

The analysis and figures are in `reports/block_review_20261116/`; experiment details and limitations are in `docs/CALIFORNIA_RESULTS.md`, `docs/HIGGS_RESULTS.md` and `docs/ARCHITECTURE_RESULTS.md`.
