#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

root=_output/kitchen-four-phase-v1
dataset=data/dataset-kitchen
model=_output/kitchen-cache-750f68b-400/render/optimized-2d-gaussians_pbr_ar.ply
new_frames=24,48,136,176,208,304,336,376
rest=$(python -c 'print(",".join(str(i) for i in range(0,400,8) if i not in (40,120,128,240,320)))')
seen=0,8,40,88,120,128,168,200,240,288,320
light=1,0,2.25
export PYTHONPATH="$PWD/$root/clip-tracer:${PYTHONPATH:-}"

render() {
    local tag=$1 spp=$2 scenario=$3 frames=$4 center=$5 clip=$6
    bash _scripts/pbr-p4-validation.sh "$dataset" "$model" "$spp" 7 "$scenario" "$tag" \
        true true false .01 "$frames" "$center" false "$clip" > "$root/$tag.log" 2>&1
}

score() {
    python -m _scripts.score_window_edit --dataset "$dataset" --paired-root "$root/test50" --perceptual "$@"
}

case "${1:-}" in
    render)
        python -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["groups"]["primary"]["passed"] is True else "Window screen failed")' "$root/clip-score.json"
        render fourphase-independent-ball-clip 64 100 "$new_frames" 0.25,0.65,2.0 true
        render fourphase-test45-clip 64 100 "$rest" "$light" true
        ;;
    representative)
        # Frame 40 has source-window coverage and is fixed before inspecting the 1024-SPP images.
        render fourphase-1024-s100-base 1024 100 40 "$light" false
        render fourphase-1024-s100-clip 1024 100 40 "$light" true
        render fourphase-1024-s0 1024 0 40 "$light" false
        score --spp 1024 --frames 40 --baseline _output/fourphase-1024-s100-base/2-pathtracing-spp1024 \
            --candidate _output/fourphase-1024-s100-clip/2-pathtracing-spp1024 \
            --original-render _output/fourphase-1024-s0/2-pathtracing-spp1024 --output "$root/representative-score.json"
        python -m _scripts.plot_window_transfer --root "$root" --dataset "$dataset" --output "$root/representative.png"
        ;;
    score)
        score --frames all --seen "$seen" \
            --baseline _output/fourphase-{diagnostic-baseline,test45-baseline}/2-pathtracing-spp64 \
            --candidate _output/fourphase-{clip-screen,test45-clip}/2-pathtracing-spp64 \
            --original-render _output/fourphase-test50-native-s0/2-pathtracing-spp64 --output "$root/test50-score.json"
        score --relit-gt "$root/newlight8/relit" --frames "$new_frames" --seen "$seen" \
            --baseline _output/fourphase-independent-ball-base/2-pathtracing-spp64 \
            --candidate _output/fourphase-independent-ball-clip/2-pathtracing-spp64 \
            --original-render _output/fourphase-test50-native-s0/2-pathtracing-spp64 --output "$root/newlight-score.json"
        ;;
    *) echo "usage: $0 render|representative|score" >&2; exit 2 ;;
esac
