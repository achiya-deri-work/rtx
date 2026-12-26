"""Profile the same routed backward graphs used in compare_situ_experts."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from .compare_situ_experts import SHAPES, SiTUExpertSchedule, build, capture, sample


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--plans", type=Path, default=Path("docs/situ_experts/hidden_pairs.json")
    )
    p.add_argument(
        "--shapes",
        type=int,
        nargs="+",
        help="Indices in the selected shape list",
    )
    p.add_argument(
        "--arms",
        choices=("eden", "fused_mx", "amax"),
        nargs="+",
        default=["eden", "fused_mx", "amax"],
    )
    p.add_argument("--mode", choices=("timeline", "counters"), required=True)
    p.add_argument("--plan-shapes", action="store_true")
    p.add_argument("--rotation-size", type=int, choices=(16, 32, 128))
    args = p.parse_args()
    report = json.loads(args.plans.read_text())
    if args.rotation_size is None:
        args.rotation_size = report.get("rotation_size", 128)
    square_weights = report.get("square_weights", False)
    plans = {tuple(r["shape"]): SiTUExpertSchedule(**r["plan"]) for r in report["rows"]}
    shapes = list(plans) if args.plan_shapes else SHAPES
    if args.shapes is None:
        args.shapes = range(len(shapes))
    if any(i < 0 or i >= len(shapes) for i in args.shapes):
        p.error("Shape index outside selected list")
    count = 12 if args.mode == "timeline" else 1
    records, graphs = [], []
    with torch.cuda.stream(torch.cuda.Stream()):
        for i in args.shapes:
            shape = shapes[i]
            data, ids, inv, dy = sample(*shape)
            for arm in args.arms:
                torch.compiler.reset()
                f, b, y, grads = capture(
                    build(
                        arm,
                        ids,
                        inv,
                        plans[shape],
                        "hidden",
                        args.rotation_size,
                        square_weights=square_weights and arm == "eden",
                    ),
                    data,
                    dy,
                )
                for _ in range(10):
                    f.replay()
                    b.replay()
                torch.cuda.synchronize()
                assert all(t.isfinite().all() for t in (y, *grads))
                records.append(
                    {
                        "shape": shape,
                        "index": i,
                        "arm": arm,
                        "count": count,
                        "rotation_size": args.rotation_size if arm == "eden" else None,
                        "square_weights": square_weights and arm == "eden",
                        "plan": asdict(plans[shape]) if arm == "eden" else None,
                    }
                )
                graphs.append((f, b, y, grads, data, dy, ids, inv))
                print(i, arm, flush=True)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        for record, (f, b, *_) in zip(records, graphs, strict=True):
            with torch.cuda.nvtx.range(f"shape{record['index']}_{record['arm']}"):
                for _ in range(count):
                    with torch.cuda.nvtx.range("forward"):
                        f.replay()
                    with torch.cuda.nvtx.range("backward"):
                        b.replay()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        for _, _, y, grads, *_ in graphs:
            assert all(t.isfinite().all() for t in (y, *grads))
    args.output.write_text(json.dumps(records) + "\n")


if __name__ == "__main__":
    main()
