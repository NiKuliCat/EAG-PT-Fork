#!/usr/bin/env bash
set -euo pipefail
# Extract the historical implementation beside its own Python extension. Leave the active checkout untouched.
src_commit=84aba2bf1e3356b943a4e051b397d2d9ea949cfd
repo="$(git rev-parse --show-toplevel)"
bundle="$(realpath -m "${1:?output bundle directory}")"
mkdir -p "$(dirname "$bundle")"
mkdir "$bundle"
git -C "$repo" archive "$src_commit" EAG-PT/libraries EAG-PT/1-diffuse-material-recovery.py EAG-PT-tracer | tar -x -C "$bundle"
cd "$bundle/EAG-PT-tracer"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=8.9
export MAX_JOBS="${MAX_JOBS:-2}"
python setup.py build_ext --build-lib "$bundle/lib" --build-temp "$bundle/build" >"$bundle/build.log" 2>&1
cd "$bundle"
PYTHONPATH="$bundle/lib:$bundle/EAG-PT" python -c 'import torch,eag_pt_tracer_optix as m; assert not hasattr(m.SampleRenderer, "materialpass"); print(m.__file__)' >"$bundle/native.txt"
echo "$src_commit" >"$bundle/source-commit.txt"
