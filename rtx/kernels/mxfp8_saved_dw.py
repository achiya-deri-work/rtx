"""Token-axis dW operands from saved row-scaled activations."""

from dataclasses import dataclass

import cutlass
from cutlass import Float32, Int32, Int64, Uint8, Uint16, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from .mxfp8 import MXFP8Problem
from .mxfp8_saved import decode, launch, load4, load_bf4, quantize_store4


def eligible(m, h, o, config):
    # Complete token blocks only. Use the ordinary decoder for partial blocks,
    # BF16 dW, on-chip quantization and unsupported arithmetic.
    dw = config.dw
    a, b = dw.quant_a, dw.resolved_quant_b()
    return (
        m % 32 == h % 128 == o % 128 == 0
        and dw.backend == "decomposed"
        # The default backward can resolve to a fused tail runner without
        # materialized dW buffers, even when the input config is decomposed.
        and (m % 128 == 0 or config.implementation_rejection(MXFP8Problem(m, o, h)) is None)
        and a.scale_layout == b.scale_layout
        and a.scale_layout in ("row_major", "mma128")
        and a.scale_rounding == b.scale_rounding == "infinity"
        and (a.quant_math, a.quant_amax) == (b.quant_math, b.quant_amax) == ("fp32", "fp32")
    )


@cute.jit
def exchange(groups: cutlass.Constexpr):
    return cutlass.memory.SmemAllocator().allocate_tensor(Float32, cute.make_layout((groups * 1024,)))


@cute.jit
def put(smem, r, c, values, block: cutlass.Constexpr):
    for j in cutlass.range_constexpr(4):
        smem[block * 1024 + r * 32 + ((c + j) ^ r)] = values[j]


@cute.jit
def transpose_tile(
    smem, data, codes, base, feature, group, capacity, native: cutlass.Constexpr, groups: cutlass.Constexpr
):
    # The caller publishes all operand tiles with one CTA barrier.
    # Each group has its own 32-token scale. Adjacent codes for a
    # feature are contiguous in both layouts within an MMA128 panel.
    lane = cute.arch.lane_idx()
    col = cute.arch.warp_idx() * 4 + lane // 8
    idx = feature + col
    row = lane % 8 * 4
    bits = Uint32(0)
    for g in cutlass.range_constexpr(groups):
        v = cute.make_rmem_tensor((4,), Float32)
        for j in cutlass.range_constexpr(4):
            v[j] = smem[g * 1024 + (row + j) * 32 + (col ^ (row + j))]
        dest = base + Int64(idx) * capacity + (group + g) * 32 + row
        code, _ = quantize_store4(v, data, dest)
        bits |= Uint32(code) << (8 * g)
    if cutlass.const_expr(native):
        address = (
            (idx // 128) * (capacity // 128) * 512
            + (idx % 32) * 16
            + idx // 32 % 4 * 4
            + group // 4 * 512
            + group % 4
        )
    else:
        address = idx * (capacity // 32) + group
    if lane % 8 == 0:
        if cutlass.const_expr(groups == 1):
            codes[base // 32 + address] = Uint8(bits)
        elif cutlass.const_expr(groups == 2):
            nvvm.inline_ptx_hl(
                "st.global.u16 [{$r0}], {$r1};",
                read_only_args=[codes.iterator + base // 32 + address, Uint16(bits)],
            )
        else:
            nvvm.inline_ptx_hl(
                "st.global.u32 [{$r0}], {$r1};", read_only_args=[codes.iterator + base // 32 + address, bits]
            )


def scale_groups(capacity):
    # The consumer determines the padded stride. Never pad an extra
    # expert or cross into the next feature just to widen a store.
    return 4 if capacity % 128 == 0 else 2 if capacity % 64 == 0 else 1


@dataclass(frozen=True)
class Reblock:
    native: bool
    outputs: int
    experts: int = 1
    vector: bool = True
    groups: int = 1

    @cute.jit
    def __call__(self, x, args, m: Int32, h: Int32, stream):
        capacity = cute.ceil_div(m, 128) * 128 if cutlass.const_expr(self.native) else m
        grid = ((h + self.outputs) // 32, capacity // (32 * self.groups), self.experts)
        if cutlass.const_expr(self.groups > 1):
            grid = (grid[1], grid[0], grid[2])
        self.kernel((x, *args), m, h, capacity).launch(grid=grid, block=(256, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, args, m: Int32, h: Int32, capacity: Int32):
        tile, panel, expert = cute.arch.block_idx()
        if cutlass.const_expr(self.groups > 1):
            panel, tile, expert = cute.arch.block_idx()
        group = panel * self.groups
        smem = exchange(self.groups)
        # In the dense case both dY and the product share a grid. Each
        # CTA selects its source before the transpose. Experts use only P.
        if cutlass.const_expr(self.outputs > 0):
            dy, p, s, a, b, sa, sb = args
            if tile < self.outputs // 32:
                self.operand(
                    dy, s, a, sa, smem, Int64(0), tile * 32, group, m, Int32(self.outputs), capacity, True
                )
            else:
                self.operand(
                    p, s, b, sb, smem, Int64(0), tile * 32 - self.outputs, group, m, h, capacity, False
                )
        else:
            p, s, b, sb = args
            self.operand(p, s, b, sb, smem, Int64(expert) * m * h, tile * 32, group, m, h, capacity, False)

    @cute.jit
    def operand(self, p, s, b, sb, smem, base, feature, group, m, h, capacity, bf: cutlass.Constexpr):
        lane = cute.arch.lane_idx()
        r = cute.arch.warp_idx() * 4 + lane // 8
        col = lane % 8 * 4
        for g in cutlass.range_constexpr(self.groups):
            row = (group + g) * 32 + r
            v = cute.make_rmem_tensor((4,), Float32)
            v.fill(0.0)
            if row < m:
                start = base + Int64(row) * h + feature + col
                if cutlass.const_expr(self.vector):
                    if cutlass.const_expr(bf):
                        src = load_bf4(p, start)
                    else:
                        src = load4(p, s, start, True)
                    for j in cutlass.range_constexpr(4):
                        v[j] = src[j]
                else:
                    for j in cutlass.range_constexpr(4):
                        if cutlass.const_expr(bf):
                            v[j] = Float32(p[start + j])
                        else:
                            v[j] = decode(p, s, start + j, True)
            put(smem, r, col, v, g)
        cute.arch.sync_threads()
        transpose_tile(smem, b, sb, base, feature, group, capacity, self.native, self.groups)


def reblock(dy, data, codes, runner, warps=0):
    """Write both existing dW operands on the consumer's stream."""
    m, o = dy.shape
    h = data.size(1)
    if warps and dy.data_ptr() % 16 == 0 and data.data_ptr() % 8 == 0:
        from .mxfp8_warp_reblock import WarpReblock

        launch(WarpReblock(runner.scales_a.ndim == 3, o, warps=warps), m, h,
               dy, data, codes, runner.quantized_a, runner.quantized_b,
               runner.scales_a, runner.scales_b)
        return
    launch(
        Reblock(
            runner.scales_a.ndim == 3,
            o,
            groups=scale_groups(runner.quantized_a.size(1)),
            vector=dy.data_ptr() % 8 == 0 and data.data_ptr() % 4 == 0,
        ),
        m,
        h,
        dy,
        data,
        codes,
        runner.quantized_a,
        runner.quantized_b,
        runner.scales_a,
        runner.scales_b,
    )


def compile_expert_reblock(experts, capacity, h):
    if capacity % 32 or h % 32:
        raise ValueError("expert reblock needs complete block32 operands")
    op = Reblock(False, 0, experts, groups=scale_groups(capacity))

    def run(data, scales, out, out_scales):
        launch(op, capacity, h, data, scales, out, out_scales)

    return run
