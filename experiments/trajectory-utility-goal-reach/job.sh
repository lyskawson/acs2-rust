#!/bin/bash
set -euo pipefail
pilot=$1
shift
exec python3 -B "$pilot" worker "$@"
