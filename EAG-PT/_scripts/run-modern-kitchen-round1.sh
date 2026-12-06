#!/usr/bin/env bash
# From EAG-PT/. The optional process-local driver library path is supplied by the launcher.
set -euo pipefail
run=$(realpath "${1:?run directory required}")
dataset=$(realpath "${2:?A/B-only dataset required}")
mode=${3:-}
if (( $# > 3 )) || [[ -n "$mode" && "$mode" != --geometry-only && "$mode" != --native-gate-only ]]; then
    echo 'Usage: run-modern-kitchen-round1.sh RUN DATASET [--geometry-only | --native-gate-only]' >&2
    exit 2
fi
python=${PYTHON:-python}
mkdir -p "$run/attempts"
exec 9>"$run/round1.lock"
# A full-data run may arrive while an early geometry run is still publishing.
flock 9
export PYTHONPATH="$PWD/_output/roadmap-v1/tracer-matched:$PWD:${PYTHONPATH:-}"
export EAG_PT_EXACT_GGX=0 EAG_PT_PATH_SEED=0 PYTHONUNBUFFERED=1
"$python" -c "import torch,eag_pt_tracer_optix as n; from _scripts.kitchen_render_comparison import sha256; from pathlib import Path; assert sha256(Path(n.__file__))=='b34bd129cd216cc000640c955860962a15a144581c9162be0b70918fa7c3d71c'; print(n.__file__,torch.cuda.get_device_name(),torch.ones(1,device='cuda').item())"
git rev-parse HEAD
if [[ -z "$mode" ]]; then
    "$python" -m _scripts.modern_kitchen_stage0 --dataset "$dataset" --mode verify-full
fi
run_stage0() {
    local stage=$1 it=$2
    local checker=("$python" -m _scripts.modern_kitchen_stage0 --dataset "$dataset" --mode verify-stage --iterations "$it")
    if [[ -e "$run/$stage" || -L "$run/$stage" ]]; then
        "${checker[@]}" --output "$run/$stage"
        return
    fi
    local dir="$run/attempts/$stage-$(date +%Y%m%d-%H%M%S-%N)"
    mkdir -p "$dir"
    echo "START $stage $(date -Is)"
    "$python" -m _scripts.modern_kitchen_stage0 --dataset "$dataset" --output "$dir/result" --iterations "$it" >"$dir/console.log" 2>&1
    "${checker[@]}" --output "$dir/result"
    ln -sT "$dir/result" "$run/$stage"
}
run_stage0 smoke 1
run_stage0 stage0 30000
if [[ "$mode" == --geometry-only ]]; then
    echo "VERIFIED GEOMETRY COMPLETE $(date -Is)"
    exit 0
fi
"$python" -m _scripts.modern_kitchen_lights prepare --checkpoint "$run/stage0/iter30000-plys/optimized-2d-gaussians.ply" --output "$run/lights"
reuse=()
if [[ -e "$run/gate-native" || -L "$run/gate-native" ]]; then
    reuse=(--native-root "$run/gate-native")
fi
if [[ "$mode" == --native-gate-only ]]; then
    if (( ${#reuse[@]} )); then
        "$python" -m _scripts.modern_kitchen_lights measure --dataset "$dataset" --lights "$run/lights" --output "$run/gate-native" "${reuse[@]}"
    else
        native_gate="$run/attempts/gate-native-$(date +%Y%m%d-%H%M%S-%N)"
        "$python" -m _scripts.modern_kitchen_lights measure --dataset "$dataset" --lights "$run/lights" --output "$native_gate"
        ln -sT "$native_gate" "$run/gate-native"
    fi
    echo "VERIFIED NATIVE GATE MEASUREMENT COMPLETE $(date -Is)"
    exit 0
fi
if [[ ! -f "$run/gate/receipt.json" ]]; then
    gate="$run/attempts/gate-$(date +%Y%m%d-%H%M%S-%N)"
    "$python" -m _scripts.modern_kitchen_lights gate --dataset "$dataset" --lights "$run/lights" --output "$gate" "${reuse[@]}"
    ln -s "$gate" "$run/gate"
fi
"$python" -c "import json,sys; assert json.load(open(sys.argv[1]))['passed']" "$run/gate/receipt.json"
for lights in A AB; do
    for variant in rgb_lambert rgb_arm; do
        echo "FIT $lights $variant $(date -Is)"
        "$python" -m _scripts.modern_kitchen_fit --dataset "$dataset" --checkpoint "$run/lights/A.ply" --panels "$run/lights/receipt.json" --output "$run/arms/$lights/$variant" --training-lights "$lights" --variant "$variant" --seed 101
    done
done
"$python" -m _scripts.modern_kitchen_score --dataset "$dataset" --run "$run" --lights "$run/lights" --seed 101
test -s "$run/dev-score-seed101/results.json"
echo "COMPLETE $(date -Is)"
