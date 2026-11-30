#!/bin/bash
set -euo pipefail
if [[ ${ACS2_TU_DOSE_FALLBACK+x} ]]; then
    set -- --tu-dose-fallback "$ACS2_TU_DOSE_FALLBACK" "$@"
fi
exec "${ACS2_GOAL_REACH_BINARY:?missing retained measurement executable}" --tu-goal-reach-counters "$@"
