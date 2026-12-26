"""Forward-only dynamic-weight SiTU MoE, with small balanced pools and fixed routes."""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from statistics import median

import torch

from rtx._nvfp4_mlp_reference import situ
from rtx.experimental_ms_eden_mlp import DEFAULT

from .compare_situ_experts import ORDERS, SiTUExpertSchedule, build, sample

# (experts, live slots, top-k, width, hidden). Keep sub-tile loads visible.
SHAPES = (
    (32, 32, 4, 512, 128),
    (32, 64, 4, 512, 128),
    (32, 128, 4, 512, 128),
    (32, 256, 4, 512, 128),
    (36, 256, 6, 768, 128),
    (36, 512, 6, 768, 128),
)


def capture(fn, data):
    compiled = torch.compile(
        fn, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
    )
    for _ in range(3):
        expected = compiled(*data)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        y = compiled(*data)
    graph.replay()
    torch.testing.assert_close(y, expected, rtol=0, atol=0)
    if y.requires_grad or not y.isfinite().all():
        raise AssertionError("Expected a finite inference result")
    return graph, y


def measure(graphs, replays):
    groups = []
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for i, order in enumerate(ORDERS):
        if i:
            time.sleep(4)
        for key in "ABBA":
            graphs[key].replay()
        group = {"order": order, "A": [], "B": []}
        for key in order:
            start.record()
            for _ in range(replays):
                graphs[key].replay()
            end.record()
            end.synchronize()
            group[key].append(start.elapsed_time(end) / replays)
        groups.append(group)
    return {
        "groups": groups,
        "ms": {key: median(t for g in groups for t in g[key]) for key in "AB"},
        "speedup": 1 / median(median(g["B"]) / median(g["A"]) for g in groups),
    }


@torch.inference_mode()
def compare(shape, square, replays):
    data, ids, inv, _ = sample(*shape)
    x, gu, w, v = (t.float() for t in data)
    z = situ(*(x[ids] @ gu.mT).chunk(2, -1), DEFAULT)[0]
    ref = ((z @ w.mT) * v[..., None]).flatten(0, 1)[inv].sum(1)
    plan = SiTUExpertSchedule()
    graphs, outputs, errors = {}, {}, {}
    for key, arm in (("A", "fused_mx"), ("B", "eden")):
        torch.compiler.reset()
        fn = build(
            arm, ids, inv, plan, "hidden", 16, square_weights=square and key == "B"
        )
        graphs[key], outputs[key] = capture(fn, data)
        errors[key] = float((outputs[key].float() - ref).norm() / ref.norm())
    return {
        "shape": shape,
        "tokens": len(x),
        "padded_slots": (shape[1] + 127) // 128 * 128,
        "plan": asdict(plan),
        "relative_l2": errors,
        **measure(graphs, replays),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--square-weights", action="store_true")
    p.add_argument("--replays", type=int, default=32)
    args = p.parse_args()
    if args.replays < 1:
        p.error("Expected positive replays")
    torch.set_float32_matmul_precision("highest")
    doc = {
        "A": "fused_mx forward",
        "B": "square" if args.square_weights else "row",
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        "seed": 711,
        "replays": args.replays,
        "gap_s": 4,
        "rows": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        for shape in SHAPES:
            r = compare(shape, args.square_weights, args.replays)
            doc["rows"].append(r)
            print(shape, r["ms"], r["speedup"], r["relative_l2"], flush=True)
            args.output.write_text(json.dumps(doc, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
