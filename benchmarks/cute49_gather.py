"""Compare SM120 gather4 against vector loads on routed BF16 rows with a precomputed map."""

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import cutlass
import torch
from cutlass import BFloat16, Int32, Int64, Uint32, cute
from cutlass.cute.nvgpu import cpasync
from cutlass.experimental.primitives import nvvm_wrapper as nvvm

from benchmarks.cute49_trials import graph, measure


@dataclass(frozen=True)
class Gather:
    n: int
    width: int
    slots: int
    rows: int
    store: bool

    @cute.jit
    def __call__(self, x, indices, y, stream):
        if cutlass.const_expr(self.rows == 0):
            self.direct(x, indices, y).launch(
                grid=(self.slots // 4, 1, 1), block=(128, 1, 1), stream=stream
            )
        else:
            tile = (self.rows, 64)
            layout = cute.make_layout(tile, stride=(64, 1))
            index = cute.make_tensor(
                indices.iterator,
                cute.make_layout((self.slots, self.width), stride=(1, 0)),
            )
            atom, tensor = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensor2DGather4G2SOp(),
                x,
                layout,
                tile,
                gmem_coord_tensor=index,
            )
            out_atom, out_tensor = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(), y, layout, tile
            )
            self.tma(atom, tensor, index, y, out_atom, out_tensor).launch(
                grid=(self.width // 64, self.slots // self.rows, 1),
                block=(128, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def direct(self, x, indices, y):
        slot = cute.arch.block_idx()[0] * 4 + cute.arch.warp_idx()
        token = indices[slot]
        for i in cutlass.range_constexpr(0, self.width, 256):
            col = i + cute.arch.lane_idx() * 8
            if col < self.width:
                a, b, c, d = nvvm.inline_ptx_hl(
                    "ld.global.v4.u32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
                    write_only_types=[Uint32] * 4,
                    read_only_args=[x.iterator + token * self.width + col],
                )
                nvvm.inline_ptx_hl(
                    "st.global.v4.u32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} };",
                    read_only_args=[y.iterator + slot * self.width + col, a, b, c, d],
                )

    @cute.kernel
    def tma(self, atom, tensor, index, y, out_atom, out_tensor):
        col, row, _ = cute.arch.block_idx()
        tid = cute.arch.thread_idx()[0]
        smem = cutlass.memory.SmemAllocator()
        stage = smem.allocate_tensor(
            BFloat16,
            cute.make_layout((self.rows, 64), stride=(64, 1)),
            byte_alignment=128,
        )
        bar = smem.allocate_tensor(Int64, cute.make_layout(1), byte_alignment=8)
        if tid == 0:
            cute.arch.mbarrier_init(bar.iterator, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()
        if cute.arch.warp_idx() == 0:
            g = cute.local_tile(tensor, (self.rows, 64), (row, None))
            ids = cute.local_tile(index, (self.rows, 64), (row, None))
            dst, src, coord = cpasync.tma_partition(
                atom,
                0,
                cute.make_layout(1),
                cute.group_modes(stage, 0, 2),
                [cute.group_modes(g, 0, 2), cute.group_modes(ids, 0, 2)],
            )
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(bar.iterator, self.rows * 128)
            cute.copy(
                atom, [src[None, col], coord[None, col]], dst, tma_bar_ptr=bar.iterator
            )
        cute.arch.mbarrier_wait(bar.iterator, 0)
        if cutlass.const_expr(self.store):
            if cute.arch.warp_idx() == 0:
                tile = cute.local_tile(out_tensor, (self.rows, 64), (row, col))
                src_s, dst_g = cpasync.tma_partition(
                    out_atom,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(stage, 0, 2),
                    cute.group_modes(tile, 0, 2),
                )
                cute.copy(out_atom, src_s, dst_g)
                cute.arch.cp_async_bulk_commit_group()
                cute.arch.cp_async_bulk_wait_group(0, read=True)
        else:
            for i in cutlass.range_constexpr(self.rows // 16):
                r = tid // 8 + i * 16
                c = tid % 8 * 8
                a, b, c0, d = nvvm.inline_ptx_hl(
                    "ld.shared.v4.u32 { {$w0}, {$w1}, {$w2}, {$w3} }, [{$r0}];",
                    write_only_types=[Uint32] * 4,
                    read_only_args=[stage.iterator + r * 64 + c],
                )
                nvvm.inline_ptx_hl(
                    "st.global.v4.u32 [{$r0}], { {$r1}, {$r2}, {$r3}, {$r4} };",
                    read_only_args=[
                        y.iterator + (row * self.rows + r) * self.width + col * 64 + c,
                        a,
                        b,
                        c0,
                        d,
                    ],
                )


def compare(n, width, k, quick):
    x = torch.randn(n, width, device="cuda", dtype=torch.bfloat16)
    ids = torch.randperm(n * k, device="cuda", dtype=torch.int32) % n
    out = x.new_empty((n * k, width))
    runs, owners = {}, []
    for rows, store in ((0, False), (16, False), (16, True), (32, True), (64, True)):
        fake = lambda r: cute.runtime.make_fake_tensor(
            BFloat16, (r, width), stride=(width, 1), assumed_align=16
        )
        fn = cute.compile(
            Gather(n, width, n * k, rows, store),
            fake(n),
            cute.runtime.make_fake_tensor(
                Int32, (n * k,), stride=(1,), assumed_align=16
            ),
            fake(n * k),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi --opt-level 3",
        )
        owners.append(fn)
        out.fill_(float("nan"))
        g = graph(lambda fn=fn: fn(x, ids, out))
        assert torch.equal(x.index_select(0, ids), out)
        ids.copy_(ids.roll(71))
        g.replay()
        assert torch.equal(x.index_select(0, ids), out)
        runs[f"{rows}-{store}" if rows else "base"] = g
    return measure(runs, 8, quick)


if __name__ == "__main__":
    torch.manual_seed(191)
    data = {}
    with torch.cuda.stream(torch.cuda.Stream()):
        for n, w, k in [(2048, 384, 4), (16384, 768, 6), (8192, 1536, 4)]:
            data[str((n, w, k))] = compare(n, w, k, "--quick" in sys.argv)
            print(n, w, k, data[str((n, w, k))]["speedup"])
            Path(sys.argv[1]).write_text(json.dumps(data, indent=2) + "\n")
