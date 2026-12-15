#!/bin/bash
set -euo pipefail
launcher=$1
shift
exec python3 -B "$launcher" worker "$@"
