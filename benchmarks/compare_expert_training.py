"""Paired complete forward/backward graph replays with frozen weights and live routes."""

import argparse
import gc
import json
import time
from dataclasses import replace
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch

from rtx import moe

from . import profile_model_panel as panel
from .expert_dual_pack import use_dual
from .refine_transformer_block import Bound

ORDERS = ("ABBABAAB", "BAABABBA", "BAABABBA", "ABBABAAB")


def summarize(groups):
    ratios = [median(g["B"]) / median(g["A"]) for g in groups]
    return {"group_b_over_a": ratios, "speedup_a_over_b": 1 / median(ratios)}


def compiled(fn):
    return torch.compile(
        fn,
        fullgraph=True,
        dynamic=False,
        options={"triton.cudagraphs": False, "emulate_precision_casts": True},
    )


def run(name, option, root, path):
    root = root / name
    if not (root / "plan.txt").exists():
        raise ValueError("Run the control profile first")
    spec = replace(panel.MODELS[name], recipe="projected")
    plan, tables, opts = panel.configure(spec, root, False)
    assert repr(plan) == (root / "plan.txt").read_text()
    torch.manual_seed(811)
    torch._dynamo.config.recompile_limit = 4 * spec.depth
    model = panel.Transformer(spec, **opts)
    layers = list(model.layers)

    @compiled
    def head(x, targets):
        x = model.norm(x.float()).bfloat16()
        return torch.nn.functional.cross_entropy(
            torch.nn.functional.linear(
                x, model.embedding.weight[:257].bfloat16()
            ).float(),
            targets,
        )

    data = torch.randint(0, 257, (4, 2, spec.tokens), device="cuda")
    batch = data[0].clone()
    ids, targets = batch.unbind(0)

    def capture(mode):
        train = [compiled(Bound(layer, plan)) for layer in layers]

        def fwd():
            x = model.embedding(ids).bfloat16()
            for layer in train:
                x = layer(x, tables)
            return head(x, targets)

        impl = moe._prepared_nvfp4 if mode == "control" else use_dual(mode == "packed")
        with patch.object(moe, "_prepared_nvfp4", impl):
            for _ in range(2):
                model.zero_grad(set_to_none=True)
                fwd().backward()
            model.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
            fw, bw = [torch.cuda.CUDAGraph() for _ in range(2)]
            pool = torch.cuda.graph_pool_handle()
            with torch.cuda.graph(fw, pool=pool, stream=torch.cuda.current_stream()):
                loss = fwd()
            with torch.cuda.graph(bw, pool=pool, stream=torch.cuda.current_stream()):
                loss.backward()
            fw.replay()
            bw.replay()
            grads = [p.grad for p in model.parameters()]
            model.zero_grad(set_to_none=True)
            print(mode, loss.item(), torch.cuda.memory_reserved() / 2**30, flush=True)
        return fw, bw, loss, grads, train

    arms = [capture(m) for m in ("control", option)]
    errors = []
    for i in range(4):
        batch.copy_(data[i])
        checks = []
        for fw, bw, loss, grads, _ in arms:
            fw.replay()
            bw.replay()
            for p, g in zip(model.parameters(), grads, strict=True):
                p.grad = g
            checks.append((loss.item(), panel.sample_gradients(model)))
            model.zero_grad(set_to_none=True)
        e = float((checks[0][1] - checks[1][1]).norm() / checks[0][1].norm())
        errors.append([checks[0][0], checks[1][0], e])
        assert abs(checks[0][0] - checks[1][0]) < 1e-4 and e < 0.01, errors
    # The two pools share immutable model parameters. Keep both sets of
    # gradients and graph objects alive until all timed replays finish.
    stats = []

    def arm(label, fw, bw, *keep):
        def once():
            a, b, c = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
            a.record()
            fw.replay()
            b.record()
            bw.replay()
            c.record()
            stats.append((label, a, b, c))

        return once

    launches = {"A": arm("A", *arms[0]), "B": arm("B", *arms[1])}
    for i, order in enumerate(("AB" * 5, *ORDERS)):
        if i > 1:
            time.sleep(4)
        for label in order:
            launches[label]()
            stats[-1][-1].synchronize()
    output = {
        "checks": errors,
        "model": name,
        "variant": option,
        "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name(),
    }
    for key in ("forward", "backward", "joint"):
        groups = []
        for i, order in enumerate(ORDERS):
            groups.append({"order": order, "A": [], "B": []})
            for expected, (label, a, b, c) in zip(
                order, stats[10 + i * 8 : 10 + (i + 1) * 8], strict=True
            ):
                assert label == expected
                left, right = {"forward": (a, b), "backward": (b, c), "joint": (a, c)}[
                    key
                ]
                groups[-1][label].append(left.elapsed_time(right))
        output[key] = {"groups": groups, "summary": summarize(groups)}
        print(key, output[key]["summary"])
    path.write_text(json.dumps(output, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("moe512", "moe768", "moe1b"))
    parser.add_argument("variant", choices=("packed", "recompute"))
    parser.add_argument("control_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args.model, args.variant, args.control_root, args.output)


if __name__ == "__main__":
    main()
