# Runner snapshot for the 16 November MPS runs

`run_colab_reproduction.py` was reconstructed from the later working version by
reverting the addition of the `--result-pointer` argument and restoring the
previous `results/latest.json` write. Its SHA-256 is
`840bd55dde5a1c1a3d80389a22ab15117d189838ccfee232491ff4afaf4bb989`.

That digest matches the `source_checksums` entry in the saved configurations
for runs `full-102cff9ce3bc13508dcc`, `full-05641bd37330257caaa8`, and
`full-997f48629213086f7d2a`. Thus the recovered file is byte-identical to the
runner recorded by those runs, subject to the usual assumptions of SHA-256.
Other dependencies and inputs must also match their recorded checksums and
environment. The 64-model run was incomplete at the time of this note.
