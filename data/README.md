# Local data directory (git-ignored)

This directory is intentionally excluded from version control. It holds:

- `raw/` — the downloaded accident dataset (see `training/datasets/README.md`)
- `processed/` — source-grouped splits, sequences and manifests
- `samples/` — a locally supplied smoke-test video (`traffic.mp4`)

Nothing in `data/` is required to be committed. Copy raw frames into the layout
documented in `training/datasets/README.md`, then run the preprocessing commands
from the top-level README.
