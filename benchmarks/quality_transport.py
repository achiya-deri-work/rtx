"""Paired isolation of a changed hard assignment, with the original caches left intact."""

import argparse
import json
import os
from pathlib import Path

from .quality_deployment import (
    AFFINITY,
    GAP,
    ROUTE,
    capture,
    compare_batches,
    read_runs,
    reload_layer,
    timed,
)
from .quality_promotion import environment, fixture
from .search_learning import write


def run(root, case, out):
    import torch

    from rtx.autotune.transformer import _preserve_transport
    from rtx.routing import RoutingKernelConfig

    env = environment()
    runs = read_runs(root, case, env)
    layers, configs, layouts = {}, {}, {}
    for arm in ("current", "quality"):
        cache = root / f"{case['index']}-{arm}" / "cache"
        layers[arm] = reload_layer(case, cache, runs[arm])[:3]

        def winner(directory, family):
            (path,) = (directory / "runtime_winners" / family).glob("*/*.json")
            return json.loads(path.read_text())["config"]

        configs[arm] = RoutingKernelConfig.from_dict(winner(cache, ROUTE))
        layouts[arm] = winner(cache, AFFINITY)["layout"]
    if layouts["current"] != layouts["quality"]:
        raise ValueError("affinity mismatch")
    configs["preserve"] = _preserve_transport(configs["current"], configs["quality"])
    configs["experts_only"] = configs["current"]
    inputs = {}
    captures = {}
    for name, config in configs.items():
        if name in layers:
            layer, x, dy = layers[name]
        else:
            layer, x, dy = fixture(
                case, root / f"{case['index']}-quality" / "cache", "balanced"
            )
            torch.autograd.grad(layer(x), (x, *layer.parameters()), dy)
        if not all(
            torch.equal(a, b)
            for a, b in zip(
                layers["current"][0].parameters(), layer.parameters(), strict=True
            )
        ):
            raise RuntimeError("weights changed")
        router = layer.router
        router.config = config
        router.sinkhorn_config = config.forward
        router.autotune = "off"
        router.affinity_layout = layouts["current"]
        router._refresh_selection_spec()
        inputs[name] = (x.detach().clone().requires_grad_(True), dy.clone())
        captures[name] = capture(layer, *inputs[name], True)
        print("captured", name, flush=True)
    batches = compare_batches(captures, inputs, count=16)
    blocks, repeats = timed({k: v[0] for k, v in captures.items()})
    write(
        out / "result.json",
        {
            "case": case,
            "env": env,
            "configs": {k: v.to_dict() for k, v in configs.items()},
            "layout": layouts["current"],
            "batches": batches,
            "blocks": blocks,
            "repeats": repeats,
            "gap": GAP,
            "tensors": ["output", "input", *dict(layer.named_parameters())],
        },
    )
    for name in captures:
        print(
            name,
            sum(b[name]["changed_tokens"] for b in batches),
            max(max(b[name]["relative_l2"]) for b in batches),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("index", type=int)
    args = p.parse_args()
    root = args.root.resolve()
    out = root / f"{args.index}-transport"
    out.mkdir(exist_ok=False)
    for var in (
        "CUDA_CACHE_PATH",
        "TORCHINDUCTOR_CACHE_DIR",
        "TRITON_CACHE_DIR",
        "RTX_CUTE_OBJECT_CACHE_DIR",
    ):
        os.environ[var] = str(out / var)
    from .tuning_regression import observe

    observe()
    import torch

    with torch.cuda.stream(torch.cuda.Stream()):
        run(root, json.loads((root / "panel.json").read_text())[args.index], out)
