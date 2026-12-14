# Preserved experiment archives

## December 14 · TabPack versus one large MLP

`TabPack_A_20261214_130649.zip` (222,387,807 bytes) is stored locally in
`results/archives/` and excluded from Git. The archive contains the source,
California Housing splits, preprocessing, weights, predictions and all 12 MLP trials.
All six final predictors passed CPU replay on the test split.

- SHA-256 `28742fc76669304ddf0f084c52da6395ab5338dd258a0bf765ec00f226a09c39`
- [Verification record](single_mlp_20261214.json) · [Results and rerun instructions](../../reports/single_mlp_20261214/report.md)

## November 16 · Initial experiments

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


## November 30 Higgs follow-up: complete and published

The additional N16/N64 pair uses selection seed10 and conditional retraining
seeds1/2/3. The exact original archive is preserved locally and in the private
[Higgs follow-up release](https://github.com/MilordEv/rs-tabPack/releases/tag/higgs-additional-2026-11-30).
GitHub confirmed draft=false, asset state=uploaded, **87,077,062 bytes** and
SHA-256 **1c2f66383aa213519497971f6e6b7782572a10114c65d7851d14ffbcdf0bdc49**.
All120 ZIP entries passed CRC;119 payload files matched the archive manifest;
33 frozen inputs matched the prepared source/data reference. GPU and independent
local CPU replay passed for all6 predictors on19610 canonical test rows;
maximum CPU probability difference was2.980232238769531e-7, below1e-5.
See [metadata](higgs_additional_20261130.json),
[report](../../reports/higgs_additional_20261130/report.md) and
[raw analysis](../../reports/higgs_additional_20261130/analysis.json).

```sh
gh release download higgs-additional-2026-11-30 --repo MilordEv/rs-tabPack \
  --pattern tabpack-higgs-additional-20261130-verified.zip --dir results/archives
shasum -a 256 results/archives/tabpack-higgs-additional-20261130-verified.zip
```

Compare the checksum with the value above before running archived Python or
loading model artifacts. Extract into a new directory, then run the verifier
from that directory using the pinned requirements:

```sh
python scripts/verify_higgs_additional.py --device cpu --output verification-local.json
```

The first repository import used `scripts/import_higgs_additional_archive.py`
with the archive path and trusted SHA-256. It also generated the committed
analysis and CPU evidence. That importer deliberately refuses to overwrite an
existing report, extraction directory or metadata record; use the isolated
archived verifier above for repeat checks in a checkout containing these records.
The consolidated figures regenerate with:

```sh
MPLCONFIGDIR=/tmp/tabpack-main-report-mpl python reports/main_summary_20261130/render_summary.py
```

Historical source fingerprints and selection seed0 remain separate. This
follow-up adds one selection per size, not three independent selections.
The earlier interrupted attempt is retained as history and is not another seed.

## December 6 full implementation comparison (verified and published)

Three unchanged ZIP archives are published in the private
[full-comparison-2026-12-06 release](https://github.com/MilordEv/rs-tabPack/releases/tag/full-comparison-2026-12-06).
Each contains one fresh selection per implementation followed by three
conditional retrainings per method. Together: 24 training stages, six fresh
selections, 18 saved predictors. All 18 passed GPU and independent local CPU
replay with their archived sources. Each archive passed CRC and all 79
payload-file hashes. Server sizes and SHA-256 match all three local ZIPs.

| Archive | Bytes | SHA-256 |
|---|---:|---|
| `tabpack-full-comparison-20261206-main-0-verified.zip` | 102743951 | `9f0e565e9b03b35b4baba6aebc93bb293d0a87a02ae0ac5b9a8fde6c92e621b6` |
| `tabpack-full-comparison-20261206-main-10-verified.zip` | 111859249 | `8e8bddd1ec6f65d2ef871e9f3911b2c87266fe45ed9dbfba27b49a5ddf060515` |
| `tabpack-full-comparison-20261206-main-20-verified.zip` | 76195855 | `02938ab3a245dadb3af2737a5a88ad5a09beff5da2e0aa8208ec14853f5655c0` |

```sh
gh release download full-comparison-2026-12-06 --repo MilordEv/rs-tabPack \
  --pattern '*.zip' --pattern SHA256SUMS \
  --dir results/archives/full-comparison-2026-12-06
(cd results/archives/full-comparison-2026-12-06 && shasum -a 256 -c SHA256SUMS)
```

Inspect and extract each ZIP into a separate directory; do not overwrite
current source files. The archive has a `main-0`, `main-10` or `main-20` root.
The current readable code is a later refactor; the exact code used to train
each saved model is inside that run's `source_snapshot`.
The [publication record](full_comparison_20261206_publication.json) contains
server digest/size evidence; the [report](../../reports/full_comparison_20261206/report.md)
contains the aggregate table and graph. November 29 and December 5 numbers
are not pooled into this series.

## December 7 packed versus sequential epoch execution

The unchanged `tabpack-epoch-execution-t4-complete-verified.zip` contains three
fresh paired selections (six predictors), a separate fixed-work benchmark
(two predictors), and an initial pilot (two predictors). It also includes
source snapshots, canonical data, preprocessing, predictions, logs and
post-training numerical diagnostics. All ten predictors passed independent
CPU replay using their archived sources. The main eight predictors checked
16 validation/test arrays, with maximum ensemble prediction difference
9.5367431640625e-7 (atol1e-5). The pilot is not another full selection.

- Bytes: `96132236`
- SHA-256: `bce8a9993c2b3192b11001089c500030adf583541754300abb7424b15aecf022`
- CRC: 299 entries passed; 297 payload hashes passed. The manifest excludes
  itself and root requirements.txt; root requirements matches the archived snapshot.
- [Import and server checksum record](epoch_study_t4_20261207.json)
- [Final report](../../reports/epoch_study_t4/report.md)
- [Private release](https://github.com/MilordEv/rs-tabPack/releases/tag/epoch-execution-2026-12-07)

```sh
gh release download epoch-execution-2026-12-07 --repo MilordEv/rs-tabPack \
  --pattern tabpack-epoch-execution-t4-complete-verified.zip --dir results/archives
shasum -a 256 results/archives/tabpack-epoch-execution-t4-complete-verified.zip
```

Compare the trusted checksum before loading archived Python or models.
Extract into a fresh directory, preserving relative paths; the complete
archive has no wrapping run folder. Do not extract over repository sources.
The per-pair `scripts/import_epoch_study.py` importer uses a different layout
and must not be used for this complete archive.

```sh
python IMPORT_ROOT/results/epoch_study/main-t4/source_snapshot/scripts/verify_epoch_study.py \
  --run-dir IMPORT_ROOT/results/epoch_study/main-t4 --device cpu
python IMPORT_ROOT/results/epoch_study/pilot-t4/source_snapshot/scripts/verify_epoch_study.py \
  --run-dir IMPORT_ROOT/results/epoch_study/pilot-t4 --device cpu
python reports/epoch_study_t4/rebuild.py \
  --run-dir IMPORT_ROOT/results/epoch_study/main-t4
```

No new training is required for verification or report generation. Use the
pinned environment. CPU replay is not a repeat of GPU training or timing.
