#!/bin/bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
if [[ ${ACS2_TU_DOSE_FALLBACK+x} ]]; then
    set -- --tu-dose-fallback "$ACS2_TU_DOSE_FALLBACK" "$@"
fi
exec "$here/../../target/x86_64-unknown-linux-musl/release/acs2-measure" --tu-goal-reach-counters "$@"
