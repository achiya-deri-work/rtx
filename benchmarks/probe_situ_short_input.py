"""Test logical input padding independently and with narrower gate blocks."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch

from rtx._frozen_situ import FrozenNV, _input_factors
from rtx._short_bank import short_bank
from rtx.experimental_situ_eden import _alloc, _prepare
from rtx.experimental_situ_moe import _pad
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_short_input import Peaks, ShortInput

from .compare_situ_stripes import inputs, screen


def pack(x, outer, threads, coalesced, compiled):
    n, d = x.shape
    if not threads:
        x = _pad(x)
        r, f = _input_factors(x, outer, compiled)
        return *_prepare(x, [f[:1], r], "linear_native_row"), r, f
    m = (n + 127) // 128 * 128
    r = outer.new_empty(m)
    f = outer.new_empty(4)
    q, s = _alloc(x, m, d)
    peaks = Peaks(
        d,
        128,
        d,
        0.5,
        compiled,
        x.data_ptr() % 16 == 0,
        fixed_weight_scale=True,
        frozen=True,
    )
    launch(
        ShortInput(peaks, m, threads, coalesced),
        n,
        d,
        x,
        r,
        torch.empty_like(r),
        q,
        s,
        f,
        outer,
    )
    return q, s, r, f


@torch.inference_mode()
def run(shape, reverse):
    (x, g, w, v), ids, inv, _ = inputs(shape)
    bank = FrozenNV(g, w)
    keys = [(0, False), *((t, c) for t in (32, 64, 128, 256) for c in (True, False))]
    graphs = {}
    for threads, coalesced in keys[::-1] if reverse else keys:

        def apply(t=threads, c=coalesced):
            return short_bank(
                *pack(x, bank.outer, t, c, True),
                bank.g,
                bank.sg,
                bank.b,
                bank.sb,
                ids,
                v,
                inv,
                True,
            )

        apply()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            y = apply()
        graphs[f"{threads}_{int(coalesced)}"] = (graph, y)
    for std in (0.0, 0.7, 8.0):
        x.normal_(std=std)
        for graph, _ in graphs.values():
            graph.replay()
        for _, y in graphs.values():
            torch.testing.assert_close(y, graphs["0_0"][1], rtol=0, atol=0)
    times = screen(graphs)
    med = {k: round(median(v), 3) for k, v in times.items()}
    print(shape, med, flush=True)
    return {"shape": shape, "times": times}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    doc = {
        "rows": [],
        "reverse": a.reverse,
        "torch": str(torch.__version__),
        "uuid": str(torch.cuda.get_device_properties(0).uuid),
    }
    shapes = [
        (36, 32, 6, 768, 128),
        (36, 16, 6, 768, 128),
        (32, 32, 4, 512, 128),
        (64, 32, 8, 1024, 128),
        (128, 16, 4, 768, 128),
        (32, 48, 4, 512, 128),
    ]
    with torch.cuda.stream(torch.cuda.Stream()):
        for shape in shapes[::-1] if a.reverse else shapes:
            doc["rows"].append(run(shape, a.reverse))
            a.out.write_text(json.dumps(doc, allow_nan=False))
