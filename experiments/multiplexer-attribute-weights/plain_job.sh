#!/bin/bash
set -euo pipefail
exec python3 -B experiments/multiplexer-attribute-weights/plain_grid.py node "$@"
