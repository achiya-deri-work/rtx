"""Replay two stored routing choices inside the very same compiled training FFN."""

import argparse
import json
from pathlib import Path

from .quality_deployment import GAP, capture, compare_batches, reload_layer, timed
from .quality_promotion import environment
from .quality_release import checks, timing
from .search_learning import ROUTE, write
from .search_stability import ARMS, matched_positions


def routing_winner(folder, case, env):
    from rtx.autotune.core import stable_id
    from rtx.autotune.routing import ROUTING_KERNEL_REVISION, rejection
    from rtx.routing import RoutingKernelConfig

    record = json.loads((folder / "result.json").read_text())
    other = record["case"]
    if case["index"] != other["index"] or case["spec"] != other["spec"]:
        raise ValueError("different fixture")
    if any(record["env"][k] != v for k, v in env.items() if k != "source"):
        raise ValueError("different device or software")
    (path,) = (folder / "cache/runtime_winners" / ROUTE).rglob("*.json")
    doc = json.loads(path.read_text())
    cfg = RoutingKernelConfig.from_dict(doc["config"])
    spec = case["spec"]
    problem = {"m": sum(spec["lengths"]), "n": spec["experts"], "k": spec["top_k"]}
    if (
        doc["family"] != ROUTE
        or doc["kernel_revision"] != ROUTING_KERNEL_REVISION
        or doc["problem"] != problem
        or rejection(cfg, problem["m"], problem["n"], problem["k"])
    ):
        raise ValueError("incompatible routing config")
    (winner,) = [x for x in record["winners"] if x["family"] == ROUTE]
    if (
        winner["fallback"]
        or stable_id(cfg.to_dict()) != winner["config_id"]
        or doc["config_id"] != winner["config_id"]
    ):
        raise ValueError("unverified routing config")
    return cfg, doc


def capture_router(router, x, dy):
    """Time the trainable router, including affinity and gradients, without experts."""
    import torch

    fn = torch.compile(
        router, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
    )
    leaves = (x, *router.parameters())

    def step():
        route = fn(x)
        gradients = torch.autograd.grad(route.route_weights, leaves, dy)
        return (route.route_weights, *gradients), route.expert_ids

    for _ in range(3):
        step()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        tensors, ids = step()
    graph.replay()
    torch.cuda.synchronize()
    return graph, tensors, ids, step, None


def replay(root, index, baseline, *, router_only=False):
    import torch

    from rtx._moe_selection import bound_config
    from rtx._routing_autotune import binding_identity, publish_selected_config

    env = environment()
    case = json.loads((root / "panel.json").read_text())[index]
    spec = case["spec"]
    if not spec["experts"] or spec["shared"]:
        raise ValueError("requires a regular sparse FFN without shared experts")
    current = root / f"{index}-current"
    record = json.loads((current / "result.json").read_text())
    if record["case"] != case or record["env"] != env:
        raise ValueError("control source changed")
    layer, x, dy, _, resolved = reload_layer(case, current / "cache", record)
    router = layer.router
    if router_only:
        dy = torch.randn_like(router(x).route_weights)
    args = (
        torch.empty((len(x), spec["experts"]), device=x.device),
        router.top_k,
        router.sinkhorn_iterations,
        router._selection_spec,
        True,
        len(x),
    )
    identity = binding_identity(*args)
    captures = {}
    ids = {}
    for arm, folder in zip(ARMS, [baseline, root / f"{index}-quality"], strict=True):
        config, doc = routing_winner(folder, case, env)
        publish_selected_config(*args, config)
        captures[arm] = (
            capture_router(router, x, dy)
            if router_only
            else capture(layer, x, dy, True)
        )
        if tuple(json.loads(bound_config(*identity))) != tuple(config.to_token()):
            raise ValueError("unexpected dispatch token")
        ids[arm] = doc["config_id"]
    batches = compare_batches(captures, dict.fromkeys(ARMS, (x, dy)))
    blocks, repeats = timed({k: g[0] for k, g in captures.items()}, warmup_ms=320)
    result = {
        "env": env,
        "router_only": router_only,
        "case": case,
        "batches": batches,
        "fixed": {k: v for k, v in resolved.items() if k != ROUTE},
        "routing": ids,
        "blocks": blocks,
        "repeats": repeats,
        "gap": GAP,
        "warmup_ms": 320,
        "tensors": [
            "output",
            "input",
            *dict((router if router_only else layer).named_parameters()),
        ],
    }
    result["checks"] = {k: checks(result, k) for k in ARMS}
    result["stats"] = timing(blocks, arms=ARMS)
    if ids["current"] == ids["quality"]:
        result["stats"]["decision"] = "identical"
    result["matched_positions"] = matched_positions(blocks)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("index", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--baseline",
        type=Path,
        help="Use a previous cold arm for its routing config only",
    )
    parser.add_argument("--router-only", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a fresh output file")
    import torch

    with torch.cuda.stream(torch.cuda.Stream()):
        r = replay(
            args.root.resolve(),
            args.index,
            args.baseline or args.root / f"{args.index}-current",
            router_only=args.router_only,
        )
        write(args.output, r)
        print(r["routing"], r["stats"], r["checks"])
        if not all(x["valid"] for x in r["checks"].values()):
            raise SystemExit("assignment or gradient check failed")
