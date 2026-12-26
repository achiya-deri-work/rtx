"""Separate packed setup, cold tuning and replay for rtx.inference()."""

import argparse
import json
import time
from pathlib import Path

import torch

import rtx

from .compare_situ_inference import measure


def elapsed(fn):
    torch.cuda.synchronize()
    start = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, time.perf_counter() - start


def compare(cls, root, m, n, d, policy):
    torch.manual_seed(711)
    src = (
        cls(
            d,
            n,
            bias=False,
            dtype=torch.bfloat16,
            device="cuda",
            scaling="current",
            autotune="balanced",
            tuning_policy=policy,
            autotune_cache_dir=root,
        )
        if cls is rtx.NVFP4Linear
        else cls(
            d,
            n,
            bias=False,
            dtype=torch.bfloat16,
            device="cuda",
            autotune="balanced",
            tuning_policy=policy,
            autotune_cache_dir=root,
        )
    )
    src.eval()
    x = torch.randn(m, d, dtype=torch.bfloat16, device="cuda")
    ref = x.float() @ src.weight.detach().float().T
    with rtx.inference(policy=policy, cache_dir=root) as session:
        packed, prep = elapsed(lambda: session.prepare(src))
        graphs = {}
        outputs = []
        stats = {}
        for key, fn in (("A", src), ("B", packed)):
            y, first = elapsed(lambda fn=fn: fn(x))
            z, second = elapsed(lambda fn=fn: fn(x))
            assert torch.equal(y, z)
            error = float((y.float() - ref).norm() / ref.norm())
            assert error < 0.35
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                result = fn(x)
            graph.replay()
            assert torch.equal(y, result)
            graphs[key] = graph
            outputs.append(result)
            stats[key] = {
                "first_s": first,
                "second_s": second,
                "relative_l2": error,
                "resident_bytes": sum(
                    t.nbytes for t in (*fn.parameters(), *fn.buffers())
                ),
            }
        timing = measure(graphs, 32)
        print(cls.__name__, prep, stats, timing["speedup"], flush=True)
        return {
            "layer": cls.__name__,
            "shape": [m, n, d],
            "pack_s": prep,
            "stats": stats,
            **timing,
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("--effort", default="extensive")
    a = p.parse_args()
    policy = rtx.AutotunePolicy.preset(a.effort)
    a.cache.mkdir(parents=True, exist_ok=False)
    report = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "A": "dynamic",
        "B": "packed",
        "effort": a.effort,
        "rows": [],
    }
    with torch.cuda.stream(torch.cuda.Stream()):
        for cls in (rtx.MXFP8Linear, rtx.NVFP4Linear):
            report["rows"].append(compare(cls, a.cache, 512, 2304, 768, policy))
            a.output.write_text(json.dumps(report, allow_nan=False) + "\n")
