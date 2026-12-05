#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 2 ]]; then
    echo "Usage: $0 {navtrain|simscale} NAVSIM_METRIC_CACHE [Hydra overrides ...]" >&2
    exit 2
fi
root=$(cd "$(dirname "$0")/../../.." && pwd)
case "$1" in
    navtrain|simscale) export C2R_VARIANT="$1" ;;
    *) echo "Unknown checkpoint variant: $1" >&2; exit 2 ;;
esac
cache=$(realpath "$2")
shift 2
export NAVSIM_DEVKIT_ROOT="$root/navsim_eval"
export OPENSCENE_DATA_ROOT=${OPENSCENE_DATA_ROOT:-$root/datasets/navsim}
export NAVSIM_EXP_ROOT=${NAVSIM_EXP_ROOT:-$root/exp_root}
export NUPLAN_MAPS_ROOT=${NUPLAN_MAPS_ROOT:-$OPENSCENE_DATA_ROOT/maps}
export NUPLAN_MAP_VERSION=${NUPLAN_MAP_VERSION:-nuplan-maps-v1.0}
export PYTHONPATH="$NAVSIM_DEVKIT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
exec python "$NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_pdm_score_one_stage.py" \
    agent=coarse2refine experiment_name="c2r_$C2R_VARIANT" metric_cache_path="$cache" \
    worker=single_machine_thread_pool worker.use_process_pool=True "$@"
