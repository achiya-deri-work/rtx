"""Isolate SwiGLU through the down projection on a frozen sparse block."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from benchmarks.profile_sparse_moe import compiled, measure
from rtx._grouped_lowp import _expert_mm
from rtx._nvfp4_moe import _gate, _swiglu_down
from rtx.fp4 import _outer_tensor_scale


def separate(pre, down, weight_scale):
    g, u = pre.float().chunk(2, -1)
    product = (F.silu(g) * u).bfloat16()
    scales = torch.cat((_outer_tensor_scale(product, "power2"), weight_scale))
    return product, _expert_mm(product, down, scales)


def capture(fn, *args):
    for _ in range(3):
        fn(*args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        outputs = fn(*args)
    graph.replay()
    return graph, outputs


def rel(y, ref):
    return float((y.float() - ref.float()).norm() / ref.float().norm())


@torch.no_grad()
def run(path, output):
    x, gu, down, ids, _, inv, _ = torch.load(
        path, weights_only=True, map_location="cuda"
    )
    pre = _gate(
        x,
        gu,
        ids,
        inv,
        torch.cat([_outer_tensor_scale(t, "power2") for t in (x, gu)]),
        "amax",
    )
    down_scale = _outer_tensor_scale(down, "power2")
    a, (p, y) = capture(compiled(separate), pre, down, down_scale)
    ref = torch.bmm(p.float(), down.float().mT)
    results = {"baseline_vs_fp32": rel(y, ref)}
    for mode in ("power2", "exact"):
        b, (q, z) = capture(_swiglu_down, pre, down, down_scale, mode)
        if not torch.isfinite(z).all():
            raise FloatingPointError(mode)
        record = measure(
            a.replay,
            b.replay,
            metadata={
                "device": torch.cuda.get_device_name(),
                "torch": str(torch.__version__),
                "shape": list(pre.shape),
                "mode": mode,
            },
            repeats=128,
        )
        record["quality"] = {
            "product_changed": int((p != q).sum()),
            "product_rel": rel(q, p),
            "output_rel": rel(z, y),
            "vs_fp32": rel(z, ref),
        }
        results[mode] = record
        print(mode, record["summary"], record["quality"])
    output.write_text(json.dumps(results, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args.fixture, args.output)
