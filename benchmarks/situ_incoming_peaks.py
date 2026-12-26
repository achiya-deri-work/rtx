"""Overlap each E32 dY scale scan with the other gradient producer.

The row and token branches own non-overlapping segments of one FP32
scratch buffer. The activation and route-weight bounds depend on neither
pack. The final CTA per output only runs after the streams join.
"""

import operator
from dataclasses import dataclass

import torch
from cutlass import Int32, cute
from torch import Tensor
from torch._inductor.pattern_matcher import stable_topological_sort

from rtx.experimental_ms_eden import _launch_paired
from rtx.experimental_situ_eden import _check_buffers
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_eden_peaks import DownPeaks
from rtx.kernels.situ_scatter_dy import ScatterRow
from rtx.kernels.situ_token_tile import TokenTile

from . import situ_slot_dy as slot


@dataclass(frozen=True)
class Scan(DownPeaks):
    @cute.jit
    def __call__(self, src, args, rows: Int32, cols: Int32, stream):
        z, weights, partial = args
        total = rows + self.codes // 128 + self.slots // 128
        self.scan(src, src, z, weights, partial, rows, Int32(0)).launch(
            grid=(total // 4, 1, 1), block=(128, 1, 1), stream=stream
        )


@dataclass(frozen=True)
class Finish(DownPeaks):
    @cute.jit
    def __call__(self, partial, args, rows: Int32, cols: Int32, stream):
        self.finish(partial, args[0], rows, cols).launch(
            grid=(3, 1, 1), block=(256, 1, 1), stream=stream
        )


@torch.library.custom_op(
    "rtx_study::incoming_peaks", mutates_args=(), device_types="cuda"
)
def incoming(
    g: Tensor,
    inv: Tensor,
    index: Tensor,
    signs: Tensor,
    z: Tensor,
    w: Tensor,
    order: str,
) -> list[Tensor]:
    n, d = g.shape
    m = n * 4
    if n not in (4096, 8192) or d != 512 or g.data_ptr() % 32 or z.data_ptr() % 4:
        raise ValueError("Expected aligned D512, E32 H128 gradients")
    _check_buffers(
        g.device,
        [g, inv, index, signs, z, w],
        [
            ((n, d), torch.float32),
            ((n, 4), torch.int64),
            ((m,), torch.int32),
            ((128,), torch.float32),
            ((m, 8), torch.float8_e4m3fn),
            ((m,), torch.float32),
        ],
    )
    if w.data_ptr() % 16:
        w = w.clone()
    strategy, first = order.split("_")
    if strategy not in ("tail", "early", "side") or first not in ("row", "tile"):
        raise ValueError("Bad split schedule")
    out = fake(g, inv, index, signs, z, w, order)
    qr, tr, qc, tc, peaks = out
    rows, cols = tr.numel() // 256, tc.numel() // 256
    sizes = z.numel(), w.numel()
    partial = peaks.new_empty(rows + cols + sum(sizes) // 128)

    def bound():
        launch(Scan(*sizes), 0, 0, tr, z, w, partial[rows + cols :])

    def row():
        if strategy == "early":
            bound()
        launch(ScatterRow(d, 4, True), n, d, g, inv, qr, tr)
        launch(Scan(0, 0), rows, 0, tr, z, w, partial[:rows])
        if strategy == "side":
            bound()

    def tile():
        launch(TokenTile(d, n // 8, 64, 128), m, d, g, signs, qc, tc, index)
        launch(
            Scan(*sizes) if strategy == "tail" else Scan(0, 0),
            cols,
            0,
            tc,
            z,
            w,
            partial[rows:],
        )

    _launch_paired(
        row,
        tile,
        (g, signs, index, qc, tc, z, w, partial),
        g.device,
        caller_first=first == "row",
    )
    launch(Finish(*sizes), rows, cols, partial, peaks)
    return out


@incoming.register_fake
def fake(g, inv, index, signs, z, w, order):
    return [
        *slot.fake(g, inv, index, signs, "tile"),
        g.new_empty(3, dtype=torch.float32),
    ]


def rewrite(graph, order):
    (p,) = graph.find_nodes(
        op="call_function", target=torch.ops.rtx_study.direct_dy.default
    )
    (peaks,) = graph.find_nodes(
        op="call_function", target=torch.ops.rtx_experimental.situ_down_peaks.default
    )
    row, col, z, w = peaks.args
    assert p.args[-1] == "tile" and not p.kwargs and not peaks.kwargs
    assert row.args == (p, 1) and col.args == (p, 3)
    p.target = torch.ops.rtx_study.incoming_peaks.default
    p.args = (*p.args[:-1], z, w, order)
    p.meta["val"] = [*p.meta["val"], peaks.meta["val"]]
    with graph.inserting_before(peaks):
        node = graph.call_function(operator.getitem, (p, 4))
        node.meta["val"] = peaks.meta["val"]
    peaks.replace_all_uses_with(node)
    graph.erase_node(peaks)
    stable_topological_sort(graph)
    graph.lint()
