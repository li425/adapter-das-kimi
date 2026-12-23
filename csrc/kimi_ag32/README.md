# Kimi 32-rank Fabric AllGather

The optional extension uses the qualified gfx938 BF16 staging and launch path
from the Kimi AG32 experiments. It uses the DTK 26.10 AITER custom collective
handle prefix and requires a matching AITER build. The original AITER
`custom_all_reduce.cuh` SHA-256 is
`a57a9626e918ae8e5d534496fda9ae544ec374b4d6aad8d35e719fa892347650`.
The synchronization and vector copy implementation derives from AITER
(Advanced Micro Devices and the vLLM team, Apache-2.0). The launch header
retains its Hygon MIT notice.

Build with the service image's HIP-enabled Torch and DTK AITER metadata:

```bash
cd csrc/kimi_ag32
HCU_ADAPTER_HOST=none PYTORCH_ROCM_ARCH=gfx938 python3 setup.py bdist_wheel
```

Install the resulting wheel into the service Python environment or its
shared package directory. The plugin performs the runtime handle and
shape checks before invoking the extension.

## Kimi K3.1 T6 decode on gfx938

Build the TP32 Fabric extensions with `bash build_pair32.sh "$OUTPUT_DIR"` in the same DTK image as the inference workers. Use the same directory as the EP4 plugin libraries on all ranks. The build uses the existing setup.py, signal layout, handle checks and launch policy. The extensions require the same AITER ABI as AG32.

The two reductions consume BF16 M24 or M48 latent and shared expert outputs of widths 3584 and 7168. Each rank owns one stripe of each sum, preserves the cyclic FP32 addition order, then gathers only the eight stripes belonging to its DP group. The staged version expects the caller to fill the registered input before launch on the same stream. Partial inputs and unsupported shapes use the previous paths.

The replicated gather takes local M6 or M12 at width 7168, with rank 0 in each TP8 group providing the authoritative values. The eight peers read disjoint contiguous portions of this input. All 32 ranks gather the 32 portions in rank order. This operation is only valid for replicated inputs and the TP32 layout with consecutive groups of eight.

Run qualification with 32 ranks on gfx938. Check separate inputs for each sender, at least eight fresh graph replays, BF16 equality against TP32 all-reduce and DP slices, and alternating collective calls. The kernel tests cover finite BF16 inputs on this configuration. Other architectures, layouts and AITER versions are outside the tested scope.

## TP8 scatter and sharded MoE exchange on gfx938

For T6 target verification, run both builds in the same DTK image from this directory.

```bash
bash build_pair32.sh "$OUTPUT_DIR"
bash build_front_mlp.sh "$OUTPUT_DIR"
```

`kimi_push32` uses the authoritative input on rank 0 of each TP8 group. The leader writes each stripe directly to the matching peer. All 32 ranks then read the stripes in rank order. The plugin selects this on replicated 6- or 12-row BF16 inputs at width 7168. Partial reductions keep their prior path.

`kimi31_front_ag_mlp` consumes 24 rows of 28 FP32 router scores and 112 BF16 latent values per rank. The 8064-byte input buffer must be registered with the same AITER Fabric handle. Warm up and validate the handle on every rank before capturing a graph. The plugin calls mode 2 with 40 communication blocks and 16 independent shared down-projection blocks. Each router block recovers all scores for one row, selects 16 experts with deterministic ties and normalizes the original probabilities. Reuse the registered buffer for expert output only after this launch completes on the same stream. M48 uses the separate full-width LightOp path.

The 2026-12-14 tests compared 48 push layouts with fresh inputs per replay, plus 40 exchange layouts on 32 ranks. Compare router logits, IDs, weights, latent values and shared projection independently before switching a live model. No other AITER ABI or topology is qualified.

### T6 staged Pair32 reduction

Rebuild with `build_pair32.sh`. The staged interface keeps its signature. On gfx938 the 24-row (64, 8) and 48-row (80, 8) calls now use 16 lanes per source with 48 and 64 blocks respectively. Each reducing thread accumulates two BF16 values in FP32, following the same cyclic order of 32 ranks and the existing BF16 conversion. Keep all other geometries on the original path. Match the staging capacity, launch sequence and receiver layout on every rank.

Testing used 32 ranks with 64 changing inputs per shape for 24, 32, 48, 64, 96 and 192 rows. Both result buffers matched the original staged kernel bit for bit. Timings used 31 alternating trials and the maximum of the rank medians. The 24-row path measured 28.747 to 24.722 microseconds. The 48-row path measured 38.177 to 27.685 microseconds. These are timings of the staged operation alone. The shared reader and latent output depend on downstream scheduling in the service.
