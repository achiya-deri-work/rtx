"""Paired fullgraph SiTU routed training with fixed, shuffled assignments."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from statistics import median

import torch

from rtx._nvfp4_moe import prepared
from rtx.autotune.situ_experts import tune_situ_experts
from rtx.experimental_situ_moe import SiTUExpertSchedule, situ_eden_routed_experts
from rtx.fp4 import _outer_tensor_scale
from rtx.moe import nvfp4_routed_experts
from rtx.routing import BalancedRouting

from .compare_fused_situ_eden import measure
from .compare_situ_backward import ORDERS, capture

SHAPES = (
    (32, 512, 4, 512, 128),
    (36, 1280, 6, 768, 128),
    (60, 1024, 4, 768, 256),
    (60, 2048, 4, 768, 256),
)


# Local tokens per routed invocation are experts * capacity / top_k.
# Include a sparse case with just 256 slots per expert at 8K tokens.
H128_TRAINING = (
    (32, 1024, 4, 512, 128),
    (36, 1280, 6, 768, 128),
    (64, 1024, 8, 1024, 128),
    (128, 256, 4, 768, 128),
    (36, 2048, 6, 768, 128),
    (32, 512, 4, 512, 128),
    (64, 512, 8, 1024, 128),
)


def sample(e, c, k, d, h):
    torch.manual_seed(711)
    n = e * c // k

    def bf(*size, std=1):
        return (torch.randn(*size, device="cuda") * std).bfloat16().requires_grad_()

    x, g, w = bf(n, d), bf(e, 2 * h, d, std=0.02), bf(e, d, h, std=0.02)
    # A token appears exactly once per disjoint group of E/K experts.
    ids = torch.stack([torch.randperm(n, device="cuda") for _ in range(k)])
    inv = (ids.argsort(1) + torch.arange(k, device="cuda")[:, None] * n).T.contiguous()
    weights = torch.randn(n, k, device="cuda").softmax(-1)
    weights = (
        torch.empty(e * c, device="cuda")
        .scatter_(0, inv.flatten(), weights.flatten())
        .view(e, c)
    )
    return (
        (x, g, w, weights.requires_grad_()),
        ids.view(e, c),
        inv,
        torch.randn_like(x, dtype=torch.float32),
    )


def memory(fn, data, dy):
    # Include the returned output/gradients, exclude resident arguments and
    # any previous arm. Measure compiled execution without a graph pool.
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = torch.cuda.memory_allocated()
    y = fn(*data)
    after = torch.cuda.memory_allocated()
    torch.autograd.grad(y, data, dy)
    torch.cuda.synchronize()
    return {
        "after_forward": after - start,
        "peak": torch.cuda.max_memory_allocated() - start,
    }


def build(
    arm, ids, inv, plan, route_gradient, rotation_size=128, *, square_weights=False
):
    def run(x, g, w, v):
        route = BalancedRouting(ids, v, inv)
        if arm in ("eden", "output"):
            return situ_eden_routed_experts(
                x,
                g,
                w,
                route,
                schedule=plan,
                square_weights=square_weights,
                rotation_size=rotation_size if arm == "eden" else 128,
                route_gradient=route_gradient if arm == "eden" else "output",
            )
        if arm == "fused_mx":
            # Charge full current maxima in both arms. No writeback/prepacking.
            factors = torch.cat([_outer_tensor_scale(t, "power2") for t in (x, g, w)])
            return prepared(
                x,
                g,
                w,
                route,
                activation="situ",
                outer=factors,
                swiglu_pack="epilogue",
                fast_backward=True,
            )
        return nvfp4_routed_experts(x, g, w, route, activation="situ", gate_scale=arm)

    return run


def check_adjoint(graphs, data, dy, control="previous_adjoint"):
    # Reuse the captured pointers. The two adjoints must consume the same
    # draws even after refreshing the operands or zeroing some gradients.
    for seed in (982, 1033, 2015):
        if seed != 982:
            torch.manual_seed(seed)
            with torch.no_grad():
                data[0].normal_()
                dy.normal_()
                if seed == 2015:
                    dy[:100].zero_()
        outputs = []
        for key in (control, "eden"):
            f, b, y, grad = graphs[key]
            torch.manual_seed(seed)
            f.replay()
            b.replay()
            outputs.append((y, *grad))
        for i, (u, v) in enumerate(zip(*outputs, strict=True)):
            if not torch.equal(u, v) or not u.isfinite().all():
                raise AssertionError(f"Adjoint mismatch at seed {seed}, tensor {i}")


def compare(shape, args):
    data, ids, inv, dy = sample(*shape)
    if args.plans:
        report = json.loads(args.plans.read_text())
        by_shape = {tuple(row["shape"]): row["plan"] for row in report["rows"]}
        plan = SiTUExpertSchedule(**by_shape[shape])
    elif args.tune:
        plan = tune_situ_experts(
            *data[:3],
            BalancedRouting(ids, data[3], inv),
            max_trials=args.tune,
            square_weights=args.square_weights,
            route_gradient=args.route_gradient,
            rotation_size=args.rotation_size,
        ).config
    else:
        plan = SiTUExpertSchedule()

    controls = [
        ("amax" if shape[0:2] == (60, 1024) else "fused_mx")
        if k == "previous_best"
        else k
        for k in args.control
    ]
    result = {"shape": shape, "plan": asdict(plan), "pairs": {}, "memory_bytes": {}}
    graphs = {}
    for key in ("eden", *controls):
        torch.compiler.reset()
        if key == "reference":
            report = json.loads(args.reference_plans.read_text())
            old = {tuple(r["shape"]): r["plan"] for r in report["rows"]}[shape]
            result["reference"] = old
            fn = build(
                "eden",
                ids,
                inv,
                SiTUExpertSchedule(**old),
                args.route_gradient,
                args.rotation_size,
            )
        elif key == "rht128":
            fn = build("eden", ids, inv, plan, args.route_gradient, 128)
        elif key == "previous_adjoint":
            # Hold panels, reverse packing and all other settings fixed.
            # The optimized/paired.json study used strips only for E36.
            old = "strips" if shape == SHAPES[1] else "wide_refine"
            result["previous_adjoint"] = old
            fn = build(
                "eden",
                ids,
                inv,
                replace(plan, adjoint=old),
                args.route_gradient,
                args.rotation_size,
            )
        else:
            fn = build(
                "eden" if key == "row" else key,
                ids,
                inv,
                plan,
                args.route_gradient,
                args.rotation_size,
                square_weights=args.square_weights and key == "eden",
            )
        f, b, y, grad = capture(fn, data, dy)
        if args.memory:
            compiled = torch.compile(
                fn, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
            )
            memory(compiled, data, dy)
            result["memory_bytes"][key] = memory(compiled, data, dy)
        f.replay()
        b.replay()
        if not all(t.isfinite().all() for t in (y, *grad)):
            raise FloatingPointError(key)
        graphs[key] = (f, b, y, grad)
    for key in ("output", "rht128"):
        if key in graphs and not torch.equal(graphs[key][2], graphs["eden"][2]):
            raise AssertionError("Mismatched compiled forward outputs")
    if controls[0] in ("previous_adjoint", "reference"):
        check_adjoint(graphs, data, dy, controls[0])
    for key in controls:
        print(shape, key, plan, flush=True)
        row = measure(graphs, (key, "eden"), replays=args.replays)
        ratios = []
        for group in row["groups"]:
            ratios.append(
                [
                    median(t[j] for t in group if t[0] == "eden")
                    / median(t[j] for t in group if t[0] == key)
                    for j in (1, 2, 3)
                ]
            )
        row["speedup"] = [1 / median(r) for r in zip(*ratios, strict=True)]
        row["joint_group_speedup"] = [1 / r[-1] for r in ratios]
        result["pairs"][key] = row
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument(
        "--plans", type=Path, help="Replay plans from a previous comparison JSON"
    )
    g.add_argument("--tune", type=int)
    workloads = p.add_mutually_exclusive_group()
    workloads.add_argument(
        "--h128-training",
        action="store_true",
        help="Routed H128 training at 4,096+ local tokens (default for square weights)",
    )
    workloads.add_argument(
        "--plan-shapes",
        action="store_true",
        help="Run the shapes listed in --plans instead of the standard suite",
    )
    p.add_argument(
        "--reference-plans",
        type=Path,
        help="Compare against these SiTU plans with exact gradient checks",
    )
    p.add_argument(
        "--control",
        choices=(
            "amax",
            "four_over_six",
            "fused_mx",
            "output",
            "previous_best",
            "row",
            "rht128",
            "previous_adjoint",
        ),
        nargs="+",
    )
    p.add_argument("--route-gradient", choices=("output", "hidden"), default="output")
    p.add_argument("--rotation-size", type=int, choices=(16, 32, 128), default=128)
    p.add_argument("--square-weights", action="store_true")
    p.add_argument("--memory", action="store_true")
    p.add_argument("--replays", type=int, default=5)
    args = p.parse_args()
    if args.reference_plans:
        if args.control:
            p.error("--reference-plans supplies its own control")
        args.control = ["reference"]
    elif not args.control:
        args.control = ["amax", "fused_mx"]
    shapes = H128_TRAINING if args.h128_training or args.square_weights else SHAPES
    if args.plan_shapes:
        if not args.plans:
            p.error("--plan-shapes requires --plans")
        shapes = [tuple(r["shape"]) for r in json.loads(args.plans.read_text())["rows"]]
    if args.square_weights and (
        args.route_gradient != "hidden"
        or args.rotation_size != 16
        or any(shape[-1] != 128 for shape in shapes)
        or set(args.control).intersection(
            {"output", "rht128", "previous_adjoint", "reference"}
        )
    ):
        p.error("Square weights require hidden H128 RHT16 and a row or MXFP8 control")
    if "row" in args.control and not args.square_weights:
        p.error("The row control requires --square-weights")
    if "previous_adjoint" in args.control and (
        args.route_gradient != "hidden" or len(args.control) != 1
    ):
        p.error("Use previous_adjoint alone with --route-gradient hidden")
    if args.replays < 1 or (args.tune is not None and args.tune < 1):
        p.error("Choose positive replay and trial counts")
    doc = {
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        "orders": ORDERS,
        "route_gradient": args.route_gradient,
        "rotation_size": args.rotation_size,
        "seed": 711,
        "square_weights": args.square_weights,
        "axes": ["experts", "capacity", "top_k", "width", "hidden"],
        "ms": ["forward", "backward", "joint"],
        "rows": [],
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        for shape in shapes:
            doc["rows"].append(compare(shape, args))
            args.output.write_text(json.dumps(doc, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
