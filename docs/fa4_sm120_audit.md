# FA4 on RTX Blackwell SM120

Audited November 29, 2026. The checkout at `../flash-attention-sm120-audit` contains upstream main at `6de69f35` and local branches `review/pr-2599`, `review/pr-2771`, `review/pr-2406` and `review/pr-3109`. The focus is FP16/BF16 attention. **Start with #3109 for training and decode, and use #2771 as a smaller backward comparison.** Current main leaves a substantial gap, but several proposed optimizations already emit native instructions on those branches. [Upstream snapshot](https://github.com/Dao-AILab/flash-attention/tree/6de69f35f73de320fb4340a408755a6a14fb1f06) · [PR #3109](https://github.com/Dao-AILab/flash-attention/pull/3109) · [PR #2771](https://github.com/Dao-AILab/flash-attention/pull/2771)

## What ships

FA4 dispatches architecture 12 to two SM80-derived kernels. Forward explicitly resets its internal architecture to SM80, uses 128 threads, one physical K/V stage, and shared-memory Q. Its existing loop uses 128-bit asynchronous copies, group waits and CTA barriers to overlap the next operand transfer with MMA. Dense equal-width BF16 D128 selects 64×64. D64 selects 64×128 causal and 128×64 noncausal. Some paged and block-sparse forward cases already run through this path. Explicit SplitKV with more than one split is rejected. [Dispatch](https://github.com/Dao-AILab/flash-attention/blob/6de69f35/flash_attn/cute/interface.py#L1544-L1564) · [Architecture override](https://github.com/Dao-AILab/flash-attention/blob/6de69f35/flash_attn/cute/flash_fwd_sm120.py#L13-L20) · [Tile selection](https://github.com/Dao-AILab/flash-attention/blob/6de69f35/flash_attn/cute/config.py#L688-L750) · [Copy/compute loop](https://github.com/Dao-AILab/flash-attention/blob/6de69f35/flash_attn/cute/flash_fwd.py#L1231-L1313) · [Split guard](https://github.com/Dao-AILab/flash-attention/blob/6de69f35/flash_attn/cute/config.py#L1648-L1653)

Backward uses 64×64, four warps, and two Q/dO stages at D≤64 or one above D64. Each CTA owns a K/V tile and iterates over Q/dO. Five matrix products share registers with the probability, gradient and reduction intermediates. dQ accumulates across CTAs in FP32. MHA writes the owned dK/dV directly, while grouped heads can also require additive dK/dV. SM120 dispatch rejects deterministic, score-mod, mask-mod and block-sparse backward on this revision. FA2 likewise has native SM120 build targets while its ordinary FP16/BF16 kernel traits select SM80 warp MMA and asynchronous copies. The appropriate BF16 compute primitive remains warp-level MMA on RTX. Hopper WGMMA and the SM100 TCGen05/TMEM design are different hardware paths. [Backward schedule](https://github.com/Dao-AILab/flash-attention/blob/6de69f35/flash_attn/cute/config.py#L3163-L3179) · [Backward loop and reductions](https://github.com/Dao-AILab/flash-attention/blob/6de69f35/flash_attn/cute/flash_bwd.py#L800-L1197) · [Feature guards](https://github.com/Dao-AILab/flash-attention/blob/6de69f35/flash_attn/cute/interface.py#L2183-L2188) · [FA2 traits](https://github.com/Dao-AILab/flash-attention/blob/6de69f35/csrc/flash_attn/src/kernel_traits.h#L20-L38) · [FA2 build](https://github.com/Dao-AILab/flash-attention/blob/6de69f35/setup.py#L132-L140)

## What the compiler emitted

Offline cross-compile of dense causal BF16 MHA, B=1, S=2048, H=16, D=128, forward returning LSE and backward with BF16 dO. Both revisions used CuTe DSL 4.7.0, QuACK 0.6.3, Torch 2.13.0+cu132 and target `sm_120a`. For #3109's host heuristics the compile supplied a modeled discrete GPU with 170 SMs, 96 MiB L2, 512-bit bus, 14 GHz memory clock and 2.4 GHz core clock. These are compile-time inputs. No GPU kernel was launched. The table describes the main attention kernels only. Counts are static instruction sites and the stack is bytes per thread. The register field comes from the cubin resource record, with explicit runtime role budgets shown separately.

| Kernel | Global → shared and synchronization | Compute and writeback | Registers / stack |
|---|---|---|---|
| Main forward | 80 `LDGSTS` sites including zero-fill, `DEPBAR`, CTA barriers | BF16 `HMMA.16816`, `LDSM`, `MUFU.EX2`, no tensor-map loads or stores | 230 / 0 |
| #3109 forward | 20 `UTMALDG.4D` sites plus 8 `LDGSTS`, transaction barrier arrivals and phase waits | BF16 HMMA, `STSM.16.M88.4` present, no TMA O store | 255 / 64, local loads and stores present |
| Main backward | 52 `LDGSTS` sites, group waits and CTA barriers | BF16 HMMA and 64 scalar `REDG.E.ADD.F32` sites | 255 / 184, local loads and stores present |
| #3109 backward, fused dK/dV+dQ route | 4D and 3D `UTMALDG`, transaction barrier waits, 16 `LDGSTS` | 8 `REDG.E.ADD.F32x2` sites, `USETMAXREG` deallocates to 24 and allocates up to 240 | 168 / 0 |

The backward result gives a concrete reason to test #3109 on the laptop. It changes gradient layout and scheduling as well as the copy engine, and the emitted kernel loses the stack traffic visible in main. Forward goes the other way on register pressure for this shape. Timing and executed spill traffic determine whether the extra overlap pays. The counts cannot establish speedups or compare traffic per output tile when the branches select different tilings. [#3109 forward implementation](https://github.com/Dao-AILab/flash-attention/blob/064643897f27c3d7b2058743d9e4dbdbf0d66325/flash_attn/cute/sm120/flash_fwd.py#L1954-L1985) · [#3109 backward producer and consumers](https://github.com/Dao-AILab/flash-attention/blob/064643897f27c3d7b2058743d9e4dbdbf0d66325/flash_attn/cute/sm120/flash_bwd.py#L753-L803)

## Where the opportunities stand

| Opportunity | Current evidence and next comparison |
|---|---|
| Forward K/V TMA and readiness barriers | #2599 at `44779ed` provides a relatively small fixed-length reference. It uses TMA for Q/K/V, distinct pipelines, and separate K/V consumer waits and releases. The eight-compute-warp variant has **288** threads including the DMA warp. #3109 also has separate K/V transaction pipelines and supports more layouts. Compare current main, #3109 and #2599 on dense inputs. Vary warp count and tile shape explicitly. [#2599 implementation](https://github.com/Dao-AILab/flash-attention/blob/44779ed18e6c92c79d8abbb04f27c450a66bf3cf/flash_attn/cute/flash_fwd_sm120_tma.py#L647-L677) |
| Backward Q/dO TMA | K and V are reused across a CTA's Q sweep. #3109 already stages Q with LSE and dO with dPsum and uses different barriers for their first consumers. Its specialized route requires two Q stages, one dO stage and 256 compute threads plus a 128-thread producer group. Measure it against the lighter path on short S, where a CTA sees few Q tiles. [Route constraints](https://github.com/Dao-AILab/flash-attention/blob/06464389/flash_attn/cute/sm120/flash_bwd.py#L275-L308) |
| Warp specialization and register redistribution | #2599 separates DMA and compute. #3109 additionally implements warpgroup register exchange in backward, confirmed in native code above. Tune resident CTAs, registers and launch shape together. A lone producer warp from #2599 cannot simply execute a redistribution intended for a full, uniformly participating warpgroup. [PTX setmaxnreg](https://docs.nvidia.com/cuda/parallel-thread-execution/#miscellaneous-instructions-setmaxnreg) |
| TMA O stores and matrix stores | Main's SM80 call path supplies no O tensor-map atom to its epilogue. The store helper selects an ordinary shared store below virtual arch 90. #3109 emits matrix stores in forward but sets `use_tma_O=False`. #2406 at `f16f6a4` already constructs a TMA O descriptor. Port that epilogue as an isolated comparison. Measure O layout conversion, async-proxy fence, completion before shared reuse, and tail/packed writes. Owned MHA dK/dV are a later target. [Main epilogue](https://github.com/Dao-AILab/flash-attention/blob/6de69f35/flash_attn/cute/flash_fwd.py#L345-L424) · [#2406 implementation](https://github.com/Dao-AILab/flash-attention/blob/f16f6a44/flash_attn/cute/flash_fwd_sm120_tma_optimized.py#L739-L763) |
| Vector or bulk dQ reductions | #3109 emits aligned FP32 pair reductions. #2771 at `41f27f3` uses four-wide reductions on eligible accumulator layouts with matching postprocess mapping, including GQA cases. Main also has a bulk FP32 add helper used on another architecture. Compare pair, four-wide and shared-staged bulk add against a dQ-owned route that eliminates competing writers. Measure scratch initialization and postprocess as well as the main kernel. Vector atomicity is per component. Deterministic execution requires ordered reduction or unique ownership. [#2771 writeback](https://github.com/Dao-AILab/flash-attention/blob/41f27f3f/flash_attn/cute/flash_bwd.py#L1128-L1150) · [Bulk helper](https://github.com/Dao-AILab/flash-attention/blob/6de69f35/flash_attn/cute/copy_utils.py#L306-L322) |
| Packed FP32 softmax and O rescaling | Lowest priority of the proposed instruction substitutions. On CUDA 13.2.51, a standalone SM120a probe with distinct input pairs lowered each `add.rn.f32x2`, `mul.rn.f32x2` and `fma.rn.f32x2` to **two scalar** FADD, FMUL and FFMA instructions respectively. The real main kernel also uses scalar exponentials. Revisit if different lowering or a change in fragment layout reduces executed instructions. [Softmax source](https://github.com/Dao-AILab/flash-attention/blob/6de69f35/flash_attn/cute/softmax.py) · [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/) |
| L2 reuse and CTA order | Main uses a single-tile scheduler for dense forward and a varlen variant. #3109 already sizes head groups against the device's L2 and models grid waves. Compare neighboring Q tiles sharing KV, and backward KV owners sharing Q/dO, with the actual laptop L2 size. Use L2 hit rate, DRAM bytes and end-to-end time under matched cache conditions. [#3109 schedule inputs](https://github.com/Dao-AILab/flash-attention/blob/06464389/flash_attn/cute/sm120/runtime.py#L49-L70) |
| Persistent scheduling / Cluster Launch Control | The assembler lowers a CTA-scoped cancellation request to `UGETNEXTWORKID.SELFCAST` on SM120a. The practical comparison is #3109's static longest-processing-time-first ordering versus dynamic work acquisition. Prioritize ragged or sparse grids where a measured tail leaves SMs idle. Include cancellation and barrier overhead. [NVIDIA CLC guide](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cluster-launch-control.html) |
| Cluster-local SplitKV | #3109 already has global partials, adaptive per-batch splits and a combine path. A distributed-shared-memory merge remains a distinct experiment for short-Q, long-KV, low-parallelism workloads. Measure the global combine's share first. A cluster-local implementation must merge partial maxima, sums and weighted O on a common scale, handle empty splits, and maintain cluster residency through the remote reads. [#3109 SplitKV results](https://github.com/Dao-AILab/flash-attention/pull/3109) · [NVIDIA cluster memory and residency](https://docs.nvidia.com/cuda/blackwell-tuning-guide/#thread-block-clusters) |
| Paged and irregular KV | Main supports paged cases through its inherited loader. #3109 already has page-aware paths and guards against unused V rows containing NaNs. Compare page-contiguous rectangular TMA against the existing loaders first. For genuinely irregular rows the **CTA-scoped** 2D `tile::gather4` probe emitted `UTMALDG.2D.GATHER4`. The four rows share one tensor map and one column coordinate. Test page crossings, short tails and arbitrary physical page order. [Main paged support](https://github.com/Dao-AILab/flash-attention/pull/3060) · [#3109 paged implementation](https://github.com/Dao-AILab/flash-attention/blob/06464389/flash_attn/cute/sm120/paged_kv.py) |

SM120's 99 KiB per-CTA shared-memory limit constrains all these choices. At BF16 D128, a 128×64 Q/K tile pair with Q resident in shared uses 32 KiB for Q and 64 KiB for two K and two V buffers. That leaves about 3 KiB before other live storage and alignment. Widening the KV tile to 128 makes the payload alone 160 KiB. A deeper pipeline therefore trades against tile width, buffer aliasing, or operand residency. Independent assembler probes also produced `STSM.16.M88`, `REDG.E.ADD.F32x4` and `UBLKRED.G.S.ADD.F32`. RTX already has relevant CuTe examples in `rtx/kernels/mxfp8_gemm.py` for a TMA output descriptor, matrix stores and register redistribution. Attention needs its own layout and lifetime analysis. [Blackwell limits](https://docs.nvidia.com/cuda/blackwell-tuning-guide/#occupancy)

## Measurements worth reproducing

- **#3109** reports 1.34× forward, 1.15× backward and **1.21× forward + backward** against its historical main baseline across 111 mutually runnable training cases on RTX PRO 6000 Blackwell. Ten backward cases and three combined cases regressed by more than 1%. The branch also covers D192/D256 training and paged decode. Its historical description of main predates current paged-forward support. [Method, denominators and regressions](https://github.com/Dao-AILab/flash-attention/pull/3109)
- **#2771** reports **1.098× backward** geomean across twelve RTX 5090 BF16 D64/D128 cases, S512–8192. This is a useful control for tiling, register-resident operands and vector reductions. [#2771 measurements](https://github.com/Dao-AILab/flash-attention/pull/2771)
- **#2599** reports roughly **10.5–11.3% causal** and **3.2–3.6% noncausal** forward throughput gains on RTX 5090 for fixed-length BF16 D128, 16 heads, S4K–128K. The PRO 5000 noncausal results range from a small loss to parity. Those results combine TMA, tile scheduling and eight compute warps. [#2599 measurements](https://github.com/Dao-AILab/flash-attention/pull/2599)

**First experiment on laptop_5070.** Run current main and #3109 on identical BF16 MHA and GQA inputs at D64/D128, S512/2048 and the longest common size that fits. Include causal and noncausal, with one non-tile-aligned length. Compare O, LSE and all three gradients with a small independent FP32 reference before timing. Time forward, the full backward call, and their sum directly under the same clocks, thermal conditions and graph mode. Add #2771 to backward on the same cases. For the D128 case above, collect executed local load/store traffic, barrier stalls, tensor-pipe use and resident CTAs. That distinguishes an actionable laptop bottleneck from a change visible only in static code. Decode needs a separate short-Q benchmark with matched KV cache state. The PR timings above were reported by their authors on other GPUs.

## Reproducing the instruction comparison

Use the package versions above. Run the following in Bash from the RTX root, setting `FA4_SOURCE` to a checkout of either pinned revision. The temporary namespace selects the CuTe distribution without importing FA2's Python extension. Each run gets a fresh cache. The device-property stand-in supplies the listed inputs to #3109's host schedule model.

```bash
FA4_SOURCE=${FA4_SOURCE:-../flash-attention-sm120-audit}
audit_dir=$(mktemp -d)
mkdir -p "$audit_dir/ns/flash_attn" "$audit_dir/code"
ln -s "$(realpath "$FA4_SOURCE/flash_attn/cute")" "$audit_dir/ns/flash_attn/cute"
export PYTHONPATH="$audit_dir/ns" XDG_CACHE_HOME="$audit_dir/cache" CUDA_VISIBLE_DEVICES=""
export FLASH_ATTENTION_ARCH=120 FLASH_ATTENTION_NUM_SMS=170 CUTE_DSL_ARCH=sm_120a
export CUTE_DSL_KEEP_PTX=1 CUTE_DSL_KEEP_CUBIN=1 CUTE_DSL_DUMP_DIR="$audit_dir/code"
.venv/bin/python - <<'PY'
from types import SimpleNamespace
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from flash_attn.cute.interface import _flash_attn_fwd, _flash_attn_bwd

props = SimpleNamespace(L2_cache_size=96 << 20, multi_processor_count=170,
                        memory_clock_rate=14000000, memory_bus_width=512,
                        clock_rate=2400000, is_integrated=False, major=12, minor=0)
torch.cuda.get_device_properties = lambda device: props
with FakeTensorMode():
    q, k, v, o, do = [
        torch.empty((1, 2048, 16, 128), device="cuda:0", dtype=torch.bfloat16)
        for _ in range(5)
    ]
    lse = torch.empty((1, 16, 2048), device="cuda:0", dtype=torch.float32)
    _flash_attn_fwd(q, k, v, causal=True, return_lse=True)
    _flash_attn_bwd(q, k, v, o, do, lse, causal=True)
PY
for cubin in "$audit_dir"/code/*.cubin; do
    /usr/local/cuda-13.2/bin/cuobjdump -res-usage -sass "$cubin" > "$cubin.sass"
done
```
