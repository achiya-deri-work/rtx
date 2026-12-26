"""Hold the H128 arithmetic fixed and vary the frozen stripe grid."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch

from rtx._frozen_situ import ForwardPlan, FrozenNV
from rtx.kernels import situ_short_bank as kernels

from .compare_situ_stripes import SHAPES, inputs, screen

SHORT = kernels.Short


def capture(model, args, key):
    def configure(*params, **kwargs):
        op = SHORT(*params, **kwargs)
        g, u, w, t = map(int, key.split("_"))
        if op.gate:
            return replace(op, warps=g, unroll=u or op.d // 64)
        return replace(op, warps=w, tiles=t)

    with patch.object(kernels, "Short", configure):
        plan = ForwardPlan("short_wide")
        model(*args, plan)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            y = model(*args, plan)
    return graph, y


@torch.inference_mode()
def run(shape, reverse):
    (x, g, w, v), ids, inv, _ = inputs(shape)
    bank = FrozenNV(g, w)
    args = x, ids, v, inv
    old = 8 if shape[1] <= 16 else 4
    base = f"{old}_0_4_4"

    def group(keys):
        graphs = {
            key: capture(bank, args, key) for key in (keys[::-1] if reverse else keys)
        }
        for seed in (527, 528):
            torch.manual_seed(seed)
            x.normal_()
            v.uniform_()
            ref = bank(*args)
            for graph, y in graphs.values():
                graph.replay()
                torch.testing.assert_close(y, ref, atol=0, rtol=0)
        times = screen(graphs)
        return times, min(keys, key=lambda k: median(times[k]))

    gates, first = group([f"{gw}_{u}_4_4" for gw in (1, 2, 4, 8) for u in (0, 2, 4)])
    prefix = first.rsplit("_", 2)[0]
    downs, second = group(
        list(
            dict.fromkeys(
                [
                    base,
                    *[f"{prefix}_{dw}_{t}" for dw in (1, 2, 4, 8) for t in (2, 4, 8)],
                ]
            )
        )
    )
    print(
        shape,
        base,
        first,
        second,
        round(median(downs[base]), 3),
        round(median(downs[second]), 3),
        flush=True,
    )
    return {
        "shape": shape,
        "baseline": base,
        "gate_us": gates,
        "gate": first,
        "down_us": downs,
        "selected": second,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    doc = {
        "uuid": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
        "rows": [],
        "reverse": a.reverse,
    }
    cases = [SHAPES[i] for i in (2, 1, 3, 0, 5, 4)] + [
        (36, 16, 6, 768, 128),
        (32, 16, 4, 512, 128),
        (128, 16, 4, 768, 128),
    ]
    with torch.cuda.stream(torch.cuda.Stream()):
        for shape in cases[::-1] if a.reverse else cases:
            doc["rows"].append(run(shape, a.reverse))
            a.out.write_text(json.dumps(doc, allow_nan=False))
