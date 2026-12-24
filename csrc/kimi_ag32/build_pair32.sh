#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 1 ]]; then
  echo "usage: bash build_pair32.sh output-directory" >&2
  exit 2
fi
src="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$1"
dst="$(cd "$1" && pwd)"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
export HCU_ADAPTER_HOST=none PYTORCH_ROCM_ARCH=gfx938 PYTHONDONTWRITEBYTECODE=1
for name in pair32 pair32_staged spread32 push32; do
  mkdir "$tmp/$name"
  cp "$src/ag32_minimal.cuh" "$src/upstream_hip_kernel_launch.h" "$tmp/$name/"
  cp "$src/$name.cu" "$tmp/$name/ag32.cu"
  sed "s/aiter_ag32_private/kimi_$name/g" "$src/setup.py" >"$tmp/$name/setup.py"
  (
    cd "$tmp/$name"
    python3 setup.py build_ext --inplace
    python3 -c "import torch, kimi_$name as op; assert callable(op.inspect_handle) and callable(op.$name)"
  )
done
for name in pair32 pair32_staged spread32 push32; do
  install -m 755 "$tmp/$name/kimi_$name"*.so "$dst/"
done
