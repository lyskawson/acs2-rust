#!/bin/bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
exec "$here/../../target/x86_64-unknown-linux-musl/release/acs2-measure" --tu-goal-reach-counters "$@"
