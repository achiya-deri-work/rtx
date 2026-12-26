"""Experimental E32 dY schedules with one FP32 source and no global BF16 copy."""

import operator
from dataclasses import dataclass

import cutlass
import torch
from cutlass import BFloat16, Float32, Int32, Uint16, Uint32, cute

from rtx import experimental_situ_moe as moe
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_eden import Codec
from rtx.kernels.situ_scatter_dy import ScatterRow
from rtx.kernels.situ_token_tile import TokenTile, round16

from .situ_partner_rng import TrainingSeeds
from .situ_wide_dy import Wide


@dataclass(frozen=True)
class Slot(Codec):
    capacity: int
    emit: Wide
    rotation_size = 16
    vpl = 16
    refine = True
    ptx_pairs = False

    @cute.jit
    def __call__(self, x, args, m: Int32, k: Int32, stream):
        self.kernel(x, args).launch(
            grid=(m // 16, 1, 1), block=(512, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, x, args):
        index, signs, inv, row_q, row_tmp, dw_q, dw_tmp = args
        tid = cute.arch.thread_idx()[0]
        row0 = cute.arch.block_idx()[0] * 16
        warp = tid // 32
        lane = tid % 32
        slot = row0 + warp
        token = index[slot]
        start = token * 512 + lane * 16
        scratch = cutlass.memory.SmemAllocator().allocate_tensor(
            Uint32, cute.make_layout(4096)
        )
        data = cute.make_rmem_tensor(8, Uint32)
        data.fill(Uint32(0))
        owner = Int32(-1)
        if (token >= 0) & (token < x.shape[0] // 512):
            owner = Int32(inv[token * 4])
            round16(x, start, data, Uint32(0))
        mask = Uint32(0)
        if signs[slot % 128] < Float32(0.5):
            mask = Uint32(0x80008000)
        for j in cutlass.range_constexpr(8):
            scratch[warp * 256 + ((lane * 8 + j) ^ (lane // 4))] = data[j] ^ mask
        if owner == slot:
            row = cute.make_rmem_tensor(16, Float32)
            for j in cutlass.range_constexpr(8):
                row[2 * j] = Float32(Uint16(data[j]).bitcast(BFloat16))
                row[2 * j + 1] = Float32(Uint16(data[j] >> 16).bitcast(BFloat16))
            self.emit.pack(row, row_q, row_tmp, start, inv)
        cute.arch.sync_threads()
        values = cute.make_rmem_tensor(16, Float32)
        for j in cutlass.range_constexpr(16):
            bits = scratch[j * 256 + ((tid // 2) ^ (tid // 64))]
            values[j] = Float32(Uint16(bits >> ((tid % 2) * 16)).bitcast(BFloat16))
        c = self.capacity
        dest = ((row0 // c) * 512 + tid) * c + row0 % c
        self.wide_eden(values, signs, dw_q, dw_tmp, dest, presigned=True)


def prepare(g, inv, index, signs, out, copy, key):
    n, d = g.shape
    assert g.dtype == torch.float32 and g.data_ptr() % 32 == 0 and d == 512
    assert inv.shape == (n, 4) and index.numel() == 4 * n and n % 1024 == 0
    c = n // 8
    if key == "slot":
        launch(Slot(c, Wide(512, 4, True)), 4 * n, d, g, index, signs, inv, *out)
        return
    kind, cols, threads, stripe = key.split("_")
    cast = kind.startswith("copy")
    src = copy if cast else g

    def row():
        launch(
            ScatterRow(d, 4, True, stream_reads=kind.endswith("s")),
            n,
            d,
            g,
            inv,
            *out[:2],
            *([copy] if cast else []),
        )

    def tile():
        launch(
            TokenTile(d, c, int(cols), int(threads), stripe=int(stripe)),
            4 * n,
            d,
            src,
            signs,
            *out[2:],
            index,
        )

    if kind in ("row", "tile"):
        from rtx.experimental_ms_eden import _launch_paired

        _launch_paired(
            row, tile, (g, signs, index, *out[2:]), g.device, caller_first=kind == "row"
        )
    elif kind == "reverse":
        tile()
        row()
    else:
        row()
        tile()


@torch.library.custom_op("rtx_study::direct_dy", mutates_args=(), device_types="cuda")
def direct_dy(
    g: torch.Tensor,
    inv: torch.Tensor,
    index: torch.Tensor,
    signs: torch.Tensor,
    variant: str,
) -> list[torch.Tensor]:
    out = fake(g, inv, index, signs, variant)
    prepare(g, inv, index, signs, out, None, variant + "_64_128_0")
    return out


@direct_dy.register_fake
def fake(g, inv, index, signs, variant):
    return [
        g.new_empty((inv.numel(), g.shape[1] // 2), dtype=torch.uint8),
        g.new_empty((g.shape[0], g.shape[1] // 16), dtype=torch.bfloat16),
        *moe._token_dw_fake(g, index, signs, 32, 32, 16),
    ]


class DirectSeeds(TrainingSeeds):
    """Only replace the D512 E32 paired scatter and token-axis pack."""

    def __init__(self, variant):
        self.variant = variant
        super().__init__(("routed",), share_gradient=False)
        self.hits = 0

    def __call__(self, graph):
        super().__call__(graph)
        ns = torch.ops.rtx_experimental
        rows = [n for n in graph.nodes if n.target == ns.situ_scatter_dy.default]
        if not rows:
            return
        (scatter,) = rows
        (token,) = [n for n in graph.nodes if n.target == ns.situ_token_dw.default]
        g, inv, *_ = scatter.args
        copy, index, signs = token.args[:3]
        assert copy.args == (scatter, 2) and list(copy.users) == [token]
        assert token.args[3:8] == (32, 32, 16, 16, True) and not token.kwargs.get(
            "token_stripe"
        )
        outputs = [
            n
            for op in (scatter, token)
            for n in sorted(op.users, key=lambda n: n.args[1])
            if n != copy
        ]
        assert [n.args[1] for n in outputs] == [0, 1, 0, 1] and all(
            n.target == operator.getitem for n in outputs
        )
        with graph.inserting_before(token):
            new = graph.call_function(
                torch.ops.rtx_study.direct_dy.default,
                (g, inv, index, signs, self.variant),
            )
            new.meta["val"] = [x.meta["val"] for x in outputs]
            for i, x in enumerate(outputs):
                val = graph.call_function(operator.getitem, (new, i))
                val.meta["val"] = x.meta["val"]
                x.replace_all_uses_with(val)
        for x in [*outputs, token, copy, scatter]:
            graph.erase_node(x)
        from torch._inductor.pattern_matcher import stable_topological_sort

        stable_topological_sort(graph)
        graph.lint()
        self.hits += 1
