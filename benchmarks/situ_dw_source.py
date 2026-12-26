"""E32 study of a single quantization from BF16 input for gate/up dW.

Loads: CTA = 64 slots x 32/64 channels, each lane gathers 16 BF16 values.
Exchange: one FP32 slab written at [slot, channel XOR mask] and read after
one barrier as [channel, 16 slots]. Nothing overwrites this shared slab.
Stores: one lane owns each RHT16, 8 bytes of E2M1, and one MMA scale.
"""

import operator
from dataclasses import dataclass
from unittest.mock import patch

import cutlass
import torch
from cutlass import BFloat16, Float32, Int32, Uint16, Uint32, cute
from cutlass.experimental.primitives import nvvm_wrapper as nvvm
from torch import Tensor
from torch._inductor import config

from rtx.experimental_situ_eden import _alloc, _check_buffers
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_eden import prepare
from rtx.kernels.situ_partner_tile import PartnerTile

from . import situ_e32_tail as tail
from . import situ_floor_restore as restore
from . import situ_partner_rng as rng


@dataclass(frozen=True)
class Gather(PartnerTile):
    @cute.jit
    def transpose(self, x, args, m, k, block):
        ids, outer, signs, q, s = args[:5]
        r = args[10]
        c = self.cols
        p = self.partner
        tid = cute.arch.thread_idx()[0]
        row0 = block // (512 // c) * 64
        col0 = block % (512 // c) * c
        scratch = cutlass.memory.SmemAllocator().allocate_tensor(
            Float32, cute.make_layout(64 * c)
        )
        for step in cutlass.range_constexpr(4 * c // self.threads):
            pos = tid + step * self.threads
            row = pos // (c // 16)
            col = pos % (c // 16) * 16
            slot = row0 + row
            tok = ids[slot]
            if (tok < 0) | (tok >= m // 4):
                tok = Int32(0)
            factor = Float32(1) / r[slot]
            if signs[slot % 128] < Float32(0.5):
                factor = -factor
            words = nvvm.inline_ptx_hl(
                "ld.global.v8.b32 { {$w0}, {$w1}, {$w2}, {$w3}, {$w4}, {$w5}, {$w6}, {$w7} }, [{$r0}];",
                write_only_types=[Uint32] * 8,
                read_only_args=[x.iterator + tok * 512 + col0 + col],
            )
            mask = (row % (512 // c)) ^ ((col // 32) * 8) ^ ((row // 16) * 8)
            for j in cutlass.range_constexpr(16):
                v = (
                    Uint16(words[j // 2] >> (16 * (j % 2)))
                    .bitcast(BFloat16)
                    .to(Float32)
                )
                scratch[row * c + ((col + j) ^ mask)] = v * factor
        cute.arch.sync_threads()
        for step in cutlass.range_constexpr(4 * c // self.threads):
            pos = tid + step * self.threads
            col = pos // 4
            row = pos % 4 * 16
            v = cute.make_rmem_tensor(16, Float32)
            for j in cutlass.range_constexpr(16):
                mask = ((row + j) % (512 // c)) ^ ((col // 32) * 8) ^ ((row // 16) * 8)
                v[j] = scratch[(row + j) * c + (col ^ mask)]
            p.wide_rotate(v, signs, presigned=True)
            cap = p.segment
            dest = ((row0 // cap) * 512 + col0 + col) * cap + row0 % cap + row
            s[p.scale_offset(dest, cap)] = p.wide_fit(
                v, outer[0] * Float32(32), q, dest
            )


@dataclass(frozen=True)
class Fused(restore.Restore):
    transpose = Gather.transpose


def outputs(w, x, fused):
    src, ids, outer, _, tw, *_ = w
    return [
        *_alloc(src, 16384, ids.numel() // 32),
        tw.new_empty(tw.shape, dtype=torch.float8_e4m3fn),
        outer.new_empty(2),
        x[0].new_empty(x[0].shape, dtype=torch.float8_e4m3fn),
        outer.new_empty(ids.numel() if fused else 2),
    ]


@torch.library.custom_op(
    "rtx_study::e32_dw_input", mutates_args=(), device_types="cuda"
)
def raw(
    w: list[Tensor],
    x: list[Tensor],
    index: int,
    start: int,
    other: int,
    r: Tensor,
    mode: str,
) -> list[Tensor]:
    src, ids, outer, signs, tw, mw, keys = w
    tx, mx, _, f = x
    m = ids.numel()
    if (
        m not in (16384, 32768)
        or start < 512
        or other < 512
        or keys.data_ptr() != x[2].data_ptr()
    ):
        raise ValueError("Expected E32 with one seed and four routes")
    if src.data_ptr() % 32 or (tw.data_ptr() | tx.data_ptr()) % 8:
        raise ValueError("Expected aligned E32 inputs")
    scalar = ((1,), torch.float32)
    _check_buffers(
        src.device,
        [src, ids, outer, signs, tw, mw, tx, mx, f, r],
        [
            ((m // 4, 512), torch.bfloat16),
            ((m,), torch.int32),
            scalar,
            ((128,), torch.float32),
            ((8192, m // 512), torch.bfloat16),
            scalar,
            ((m, 16), torch.bfloat16),
            scalar,
            scalar,
            ((m,), torch.float32),
        ],
    )
    key = rng.check_key(keys, index, src.device)
    a = prepare(
        "partner_z",
        *tw.shape,
        32,
        segment=m // 32,
        static_width=512,
        rotation_size=16,
        vpl=16,
        pack_scales=True,
    )
    partner = rng.Partner(a, start)
    grad = rng.Inline(tx, other)
    fused = mode in ("n_1", "v_1")
    if fused:
        op = Fused(
            partner,
            grad,
            32 if mode == "n_1" else 64,
            128 if mode == "n_1" else 256,
            0,
            1,
        )
    else:
        if mode not in ("64x32x128", "64x64x256"):
            raise ValueError("Unsupported tile")
        op = Gather(partner, grad, *rng.routed._REUSE_TILES[mode])
    out = outputs(w, x, fused)
    tail_args = (f, r, out[5]) if fused else (out[5], f)
    launch(
        op,
        m,
        512,
        src,
        ids,
        outer,
        signs,
        *out[:2],
        tw,
        mw,
        key,
        *out[2:4],
        r,
        tx,
        mx,
        key,
        out[4],
        *tail_args,
    )
    return out


@raw.register_fake
def fake(w, x, index, start, other, r, mode):
    return outputs(w, x, mode in ("n_1", "v_1"))


@torch.library.custom_op(
    "rtx_study::e32_dw_marker", mutates_args=(), device_types="cuda"
)
def marker(
    w: list[Tensor],
    x: list[Tensor],
    experts: int,
    gate: bool,
    native: bool,
    tile: str,
    reverse: bool,
) -> list[Tensor]:
    raise RuntimeError("Missing E32 source lowering")


@marker.register_fake
def fake_marker(w, x, experts, gate, native, tile, reverse):
    return outputs(w, x, False)


def source(graph):
    ops = torch.ops.rtx_experimental
    (gate,) = [
        n for n in graph.nodes if n.target == ops.situ_reuse_pack.default and n.args[3]
    ]
    w = list(gate.args[0])
    scatter = w[0].args[0]
    assert scatter.target == ops.situ_scatter.default and gate.args[2] == 32
    assert w[0].args == (scatter, 0) and w[1].args == (scatter, 1)
    (ids,) = [
        n for n in scatter.users if n.target == operator.getitem and n.args[1] == 3
    ]
    w[:2] = [scatter.args[0], ids]
    gate.target = torch.ops.rtx_study.e32_dw_marker.default
    gate.args = (w, *gate.args[1:])
    graph.lint()


def build(factory, *args):
    # Mark the source before AOT partitioning so the original input survives
    # to backward. The scheduling pass sees the original pair of rounders.
    existing = tail.Routing.__call__
    calls = []

    def lower(self, graph):
        ns = torch.ops.rtx_study
        found = [n for n in graph.nodes if n.target == ns.e32_dw_marker.default]
        if not found:
            return existing(self, graph)
        (mark,) = found
        mark.target = torch.ops.rtx_experimental.situ_reuse_pack.default
        existing(self, graph)
        (node,) = [
            n
            for n in graph.nodes
            if n.target == ns.e32_restore.default
            or (n.target == ns.partner_seed.default and n.args[5])
        ]
        if node.target == ns.partner_seed.default:
            (joined,) = [n for n in graph.nodes if n.target == ns.e32_joined.default]
            r = joined.args[0][4].args[1]
            node.args = (*node.args[:5], r, node.args[6])
        node.target = ns.e32_dw_input.default
        node.meta.pop("eager_input_vals", None)
        calls.append(node.args[-1])
        graph.lint()

    with (
        config.patch(joint_custom_post_pass=source, fx_graph_cache=False),
        patch.object(tail.Routing, "__call__", lower),
    ):
        result = factory(*args)
    assert len(calls) == 1, calls
    return result
