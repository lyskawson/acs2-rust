#!/bin/bash
set -euo pipefail
exec python3 -B experiments/multiplexer-rule-census/batch.py node "$@"
