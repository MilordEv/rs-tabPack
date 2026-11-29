# Preserved experiment archives

The four November 16 ZIP files are assets of the private repository's [experiment-block-2026-11-16 release](https://github.com/MilordEv/rs-tabPack/releases/tag/experiment-block-2026-11-16), rather than Git blobs. The Higgs archive exceeds GitHub's 100 MiB file limit. Repository access is required to download the assets.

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

## November 29 comparison (local copy and GitHub Release)

`tabpack-comparison-20261129-verified.zip` was received from Colab and preserved
unchanged in this directory on November 29. It is published as an asset of the
private [comparison-block-2026-11-29 release](https://github.com/MilordEv/rs-tabPack/releases/tag/comparison-block-2026-11-29),
separate from the November 16 release. GitHub reports the same byte size and
SHA-256 as the local file. The ZIP is ignored by Git; its checksum, publication
and verification record are in
[`comparison_20261129.json`](comparison_20261129.json).

SHA-256: `085ab8eab33f7048a7f3cf310584dd22f9dfc7bb130d4a5a903676b38f9497c0`;
110,826,215 bytes; all 233 ZIP entries passed CRC checks. The isolated extraction
is `results/comparison/imported-20261129`; archived source did not overwrite
working source. All six predictors replayed successfully on local CPU using
the archived source. Full models, predictions and provenance remain in the ZIP.
The compact evidence and final report are in
[`reports/comparison_20261129`](../../reports/comparison_20261129/report.md).

Download the November 29 archive with authenticated repository access:

```sh
gh release download comparison-block-2026-11-29 --repo MilordEv/rs-tabPack \
  --pattern tabpack-comparison-20261129-verified.zip --dir results/archives
```

Compare its SHA-256 and byte size against `comparison_20261129.json`, then
extract into a separate directory. The historical `SHA256SUMS` and
`manifest.json` above describe the November 16 release only.

To repeat the independent local verification from the repository root:

```sh
python scripts/verify_comparison.py \
  --run-dir results/comparison/imported-20261129/results/comparison/20261129-t4 \
  --source-root results/comparison/imported-20261129/results/comparison/20261129-t4/source_snapshot \
  --data-root results/comparison/imported-20261129/data/california \
  --device cpu
```

## November 29 activation study (verified and published)

The unchanged `tabpack-activation-20261129-verified.zip` is preserved locally
and published in the private [activation-block-2026-11-29 release](https://github.com/MilordEv/rs-tabPack/releases/tag/activation-block-2026-11-29).
It contains nine complete California N=16 selections: ReLU/GELU/SiLU at
seeds 10/20/30, width 384, with saved predictors, checkpoint/ensemble
predictions, preprocessing, canonical data, sources and logs. This block
has no conditional retrainings. The reporting backend error and its recovery
are recorded; no training was repeated for that correction.

All 250 ZIP entries passed local CRC checks. Size is 113,537,786 bytes;
SHA-256 is `fd27232b6ba5b5e3e9408cb27c23ded90c347b333417a56586a43e8b4e71ece0`.
GitHub confirmed the same size/digest, uploaded asset state and draft=false.
See [activation_20261129.json](activation_20261129.json) for the full record.

```sh
gh release download activation-block-2026-11-29 --repo MilordEv/rs-tabPack \
  --pattern tabpack-activation-20261129-verified.zip --dir results/archives
```

Extract into a separate directory. Our isolated extraction is
`results/activation/imported-20261129`; it did not overwrite current sources.
The original ZIP contains GPU verification. Independent local CPU replay of
all nine predictors on validation/test, including every selected checkpoint,
passed at tolerance 1e-5. Additional CPU evidence and plots are committed under
[reports/activation_20261129](../../reports/activation_20261129/report.md).

To repeat the independent CPU verification after extraction:

```sh
python scripts/verify_activation_study.py \
  --run-dir results/activation/imported-20261129/results/activation/20261129-t4 \
  --data-root results/activation/imported-20261129/data/california \
  --device cpu \
  --output results/activation/imported-20261129/results/activation/20261129-t4/verification-cpu.json
```

The verifier uses the run's archived `source_snapshot` by default. The
November 16 `SHA256SUMS` and `manifest.json` do not describe this new archive.

## November 29 post-hoc compression (verified and published)

`tabpack-compression-20261129-verified.zip` contains 12 exported predictors:
exactly 1/2/4 checkpoints and the unchanged full parent for ReLU selection
seeds 10/20/30. It includes canonical California data, preprocessing, parent
evidence, frozen sources/protocol, predictions, reports and file hashes.
No new training was performed. The archive is published in the private
[compression-block-2026-11-29 release](https://github.com/MilordEv/rs-tabPack/releases/tag/compression-block-2026-11-29).
GitHub confirmed draft=false, asset state=uploaded and matching bytes/SHA-256.

```sh
gh release download compression-block-2026-11-29 --repo MilordEv/rs-tabPack \
  --pattern tabpack-compression-20261129-verified.zip --dir results/archives
```

Size: 65,150,312 bytes; SHA-256:
`654e93d0dafaf04c673d930d4d6754c907c436a513ec828b49510c81f9370a4a`.
All 122 ZIP entries passed CRC checks; 121 payload files also passed their
individual hashes. After isolated extraction, the archived verifier replayed
all 12 models and 24 validation/test arrays using only archived sources/data.
See [compression_20261129.json](compression_20261129.json) for verification
and publication metadata, and the [report](../../reports/compression_20261129/report.md).

After downloading and extracting into a separate directory, run from its root:

```sh
python results/compression/20261129-cpu/source_snapshot/scripts/verify_compression_study.py \
  --run-dir results/compression/20261129-cpu --output verification-local.json
```

Python 3.12.14, torch 2.7.1, numpy 2.2.6 and scikit-learn 1.6.1 were used
for local replay. Plot regeneration additionally uses matplotlib 3.11.2.
The ZIP's `ARCHIVE_README.md` describes reproduction. The ZIP remains
unchanged after packaging; the additional isolated-replay evidence is kept
in Git under `reports/compression_20261129/evidence/verification-isolated.json`.

## Width study: verified and published archive

`tabpack-width-20261129-verified.zip` preserves the exact downloaded bytes:
129,882,724 bytes, 251 entries, CRC and 250 payload-file hashes passed.
SHA-256: `fa631730e69cd08441cdaeed091c05172831d8fe3b1b739a2ee969ede32f8a47`.
The unchanged ZIP is available in the private [width release](https://github.com/MilordEv/rs-tabPack/releases/tag/width-block-2026-11-29).
The release is published (not draft), the asset state is uploaded, and the
server-reported size and SHA-256 match the verified local file. The block is complete.

GPU and independent local CPU replay passed for all nine models and 18 arrays.
See [metadata](width_20261129.json), [report](../../reports/width_20261129/report.md)
and [interpretation](../../reports/width_20261129/interpretation.md).
The local CPU evidence is stored separately in Git; the original ZIP is unchanged.

To verify a downloaded archive in a fresh checkout:

```sh
python scripts/import_width_archive.py \
  --archive /path/to/tabpack-width-20261129-verified.zip \
  --sha256 fa631730e69cd08441cdaeed091c05172831d8fe3b1b739a2ee969ede32f8a47
```

The importer verifies paths, CRC and complete hash coverage, extracts separately,
runs the archived verifier on CPU and rebuilds the report from archived sources.
Local replay used Python 3.12.14, torch 2.7.1, numpy 2.2.6 and scikit-learn 1.6.1.
Initial hashes are checked only on matching OS, CPU architecture and torch;
all nine passed in the original GPU environment. Cross-platform CPU replay
checks parameter counts and actual final predictions with the fixed 1e-5 tolerance.
