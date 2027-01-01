#!/bin/bash
set -euo pipefail
exec python3 -B experiments/multiplexer-attribute-weights/paired_grid.py node "$@"
