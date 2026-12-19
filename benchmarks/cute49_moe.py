"""SM120 dual-orientation weight packing with mixed CuTe and extension copies."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import cutlass
import torch
from cutlass import cute
from cutlass.cute import experimental as ext

from benchmarks.cute49_trials import graph, measure, signature
from rtx.kernels import mxfp8_moe_weight_quant as wq
from tests.test_moe_weight_quant import _inputs, _test_config, pairs


class AutoCopy(wq.BackwardWeightQuant):
    # Benchmark complete, aligned weight tiles only.
    async_op = True

    @cute.jit
    def _copy(
        self, src, tile, rb, cb, tid, rows: cutlass.Constexpr, cols: cutlass.Constexpr
    ):
        vec = self.load_values
        for task in cutlass.range(
            tid,
            self.tile_rows * self.tile_cols // vec,
            self.config.num_warps * 32,
            unroll=1,
        ):
            offset = task * vec
            r, c = offset // self.tile_cols, offset % self.tile_cols
            origin = src.iterator + (rb + r) * cols + cb + c
            target = tile.iterator + tile.layout((r, c))
            layout = cute.make_layout(vec)
            a = cute.make_tensor(origin.align(2 * vec), layout)
            b = cute.make_tensor(target.align(2 * vec), layout)
            ext.simt_auto_vec_copy(
                ext.predicated_tensor_origin(a), b, async_op=self.async_op
            )
        if cutlass.const_expr(self.async_op):
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)


class VectorCopy(AutoCopy):
    async_op = False


def compare(shape, vec):
    _n, d, _e, h = shape
    x, gu, down = _inputs(*shape)
    inputs = (x, gu.flatten(0, 1), down.flatten(0, 1))
    out = pairs(*shape)
    assert d % 64 == h % 64 == 0 and all(t.data_ptr() % 16 == 0 for t in inputs)
    runs, owners = {}, []
    for name, cls in (
        ("base", wq.BackwardWeightQuant),
        ("ext_async", AutoCopy),
        ("ext_sync", VectorCopy),
    ):
        with patch.object(wq, "BackwardWeightQuant", cls):
            fn = wq.compile_backward_weight_quant.__wrapped__(
                *shape, _test_config(), load_values=vec
            )
        owners.append(fn)
        for t in out:
            t.view(torch.uint8).fill_(len(owners))
        g = graph(lambda fn=fn: fn(*inputs, *out))
        digest = signature(*out)
        if name == "base":
            ref = digest
        assert digest == ref
        runs[name] = g
    return measure(runs, 6, "--quick" in sys.argv)


if __name__ == "__main__":
    record = {}
    with torch.cuda.stream(torch.cuda.Stream()):
        for shape in [(8192, 384, 24, 128), (16384, 768, 36, 128)]:
            for vec in (4, 8):
                case = f"{shape}-{vec}"
                record[case] = compare(shape, vec)
                print(case, record[case]["speedup"])
                Path(sys.argv[1]).write_text(json.dumps(record, indent=2) + "\n")
