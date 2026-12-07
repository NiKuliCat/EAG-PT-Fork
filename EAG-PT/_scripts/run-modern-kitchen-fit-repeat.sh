#!/usr/bin/env bash
# From EAG-PT/. Reuse the accepted Stage 0 and known lights of the 101 run.
set -euo pipefail
if [[ $# != 4 || ( "$4" != 202 && "$4" != 303 ) ]]; then
    echo 'Usage: run-modern-kitchen-fit-repeat.sh DATASET RUN101 REPEATS 202|303' >&2
    exit 2
fi
dataset=$(realpath "$1")
baseline=$(realpath "$2")
seed=$4
mkdir -p "$3/seed$seed"
out=$(realpath "$3/seed$seed")
python=${PYTHON:-python}
exec 9>"$out/fit.lock"
flock 9
export PYTHONPATH="$PWD/_output/roadmap-v1/tracer-matched:$PWD:${PYTHONPATH:-}"
export EAG_PT_EXACT_GGX=0 EAG_PT_PATH_SEED=0 PYTHONUNBUFFERED=1
"$python" -c "import torch,eag_pt_tracer_optix as n; from pathlib import Path; from _scripts.kitchen_render_comparison import sha256; assert sha256(Path(n.__file__))=='b34bd129cd216cc000640c955860962a15a144581c9162be0b70918fa7c3d71c'; print(n.__file__,torch.cuda.get_device_name(),torch.ones(1,device='cuda').item())"
"$python" -m _scripts.modern_kitchen_stage0 --dataset "$dataset" --mode verify-full
"$python" -m _scripts.modern_kitchen_stage0 --dataset "$dataset" --mode verify-stage --output "$baseline/stage0" --iterations 30000
"$python" -c "from pathlib import Path; import sys; from _scripts.modern_kitchen_fit import read; p=Path(sys.argv[1]); g=read(p/'gate/receipt.json'); l=read(p/'lights/receipt.json'); assert g['passed'] and g['models']==l['models'] and l['source_sha256']==read(p/'stage0/receipt.json')['geometry_sha256']" "$baseline"
git rev-parse HEAD
for lights in A AB; do
    for variant in rgb_lambert rgb_arm; do
        echo "FIT $seed $lights $variant $(date -Is)"
        "$python" -m _scripts.modern_kitchen_fit --dataset "$dataset" \
            --checkpoint "$baseline/lights/A.ply" --panels "$baseline/lights/receipt.json" \
            --output "$out/arms/$lights/$variant" --training-lights "$lights" \
            --variant "$variant" --seed "$seed"
    done
done
