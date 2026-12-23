#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 1 ]]; then
    echo 'usage: bash build_front_mlp.sh output-directory' >&2
    exit 2
fi
root="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$1"
dst="$(cd "$1" && pwd)"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
cp "$root/ag32_minimal.cuh" "$root/upstream_hip_kernel_launch.h" "$tmp/"
cp "$root/front_ag_mlp.cu" "$tmp/ag32.cu"
sed 's/aiter_ag32_private/kimi31_front_ag_mlp/g' "$root/setup.py" > "$tmp/setup.py"
export HCU_ADAPTER_HOST=none PYTORCH_ROCM_ARCH=gfx938 PYTHONDONTWRITEBYTECODE=1
cd "$tmp"
python3 setup.py build_ext --inplace
python3 -c 'import torch,kimi31_front_ag_mlp as ag; assert callable(ag.exchange_mlp) and callable(ag.inspect_handle)'
install -m 755 kimi31_front_ag_mlp*.so "$dst/"
