"""Paired compiled SwiGLU controls on the same packed Imagenette checkpoint."""
import argparse
import gc
import json
import os
from pathlib import Path

import torch

from benchmarks.compiled_packed_imagenette import OPTIONS, build
from benchmarks.diagnose_vit_swiglu import (DenseSwiGLU, capture_mlp, inputs_from_checkpoint,
                                             measure, slice_or_repeat)
from benchmarks.probe_packed_imagenette import compare, install_resized
from benchmarks.train_packed_imagenette import Images, stage
from rtx import mlp


def memory(fn):
    """Live allocations attributable to building and retaining this arm."""
    gc.collect()
    torch.cuda.synchronize()
    start = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    arm = fn()
    gc.collect()
    torch.cuda.synchronize()
    return arm, dict(live_bytes=torch.cuda.memory_allocated()-start,
                     build_peak_bytes=torch.cuda.max_memory_allocated()-start)


def classifier(snapshot, images, inputs, desc):
    arms, sizes, checks = {}, {}, {}
    for name, factory in (("A", DenseSwiGLU), ("B", None)):
        arms[name], sizes[name] = memory(lambda: build(snapshot, inputs, None, None, mlp_factory=factory))
        checks[name] = arms[name][3]()

    def step(name):
        stage(inputs, images, desc)
        arms[name][1].replay()

    def restore(name):
        arms[name][0]()

    for name in arms:
        restore(name)
        step(name)
        first = tuple(t.clone() for t in arms[name][2])
        norms = [first[2].item()]
        for _ in range(3):
            restore(name)
            step(name)
            # Packed attention's backward uses atomic reductions. Check the
            # forward exactly and report the spread in the global norm.
            torch.testing.assert_close(arms[name][2][:2], first[:2], rtol=0, atol=0)
            torch.testing.assert_close(arms[name][2][2], first[2], rtol=1e-3, atol=0)
            norms.append(arms[name][2][2].item())
        checks[name]["replay_norms"] = norms
    checks["between_logits"] = compare(arms["A"][2][1], arms["B"][2][1])
    return measure(lambda: step("A"), lambda: step("B"), prepare=restore,
                   metadata=dict(attribution=sizes, checks=checks, case="classifier",
                                 A="bf16_swiglu", B="mxfp8_swiglu", tokens=len(inputs[0])))


def layer_pair(snapshot, inputs, tokens, control, plan):
    # Obtain x and dY on the original image pack before repeating rows.
    if len(inputs[0]) == tokens:
        snapshot["mlp_config"] = json.loads(control.read_text())
    x0, dy0, layer = inputs_from_checkpoint(snapshot, inputs)
    x = slice_or_repeat(x0, tokens).requires_grad_()
    dy = slice_or_repeat(dy0, tokens)
    layer.config = mlp.MXFP8MLPConfig.from_dict(plan)
    dense = DenseSwiGLU(layer)
    arms, sizes = {}, {}
    for name, mod in (("A", dense), ("B", layer)):
        fn = torch.compile(mod, fullgraph=True, dynamic=False, options=OPTIONS)
        arms[name], sizes[name] = memory(lambda: capture_mlp(fn, x, dy, None))
        graph, values = arms[name]
        ref = tuple(t.clone() for t in values)
        for _ in range(12):
            graph.replay()
            torch.testing.assert_close(values, ref, rtol=0, atol=0)
        if not all(torch.isfinite(t).all() for t in ref):
            raise ArithmeticError("nonfinite layer values")
    names = ("y", "dx", "dgate", "ddown")
    def errors(ref):
        return {k: compare(a, b) for k, a, b in zip(names, ref, arms["B"][1], strict=True)}
    checks = dict(vs_dense=errors(arms["A"][1]))
    layer.config = mlp.MXFP8MLPConfig.from_json(control.read_text())
    old_graph, old = capture_mlp(layer, x, dy, None)
    checks["vs_original"] = errors(old)
    torch.testing.assert_close(old, arms["B"][1], rtol=0, atol=0)
    return measure(arms["A"][0].replay, arms["B"][0].replay,
                   metadata=dict(attribution=sizes, checks=checks, case="layer",
                                 A="bf16_swiglu", B="mxfp8_swiglu", tokens=tokens))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "checkpoint", "plan", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--control", type=Path, help="Original RTX plan for a layer comparison")
    p.add_argument("--tokens", type=int, required=True)
    args = p.parse_args()
    images = Images(args.data)
    install_resized(images)
    ids, _, aug, n = next(images.epoch(98326))
    desc = ids, -1 if args.tokens == 14176 else 0, aug, n
    inputs = tuple(t.clone() for t in images.batch(*desc[:3]))
    snapshot = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    plan = json.loads(args.plan.read_text())
    if args.control:
        result = layer_pair(snapshot, inputs, args.tokens, args.control, plan)
        result["control"] = json.loads(args.control.read_text())
    else:
        if len(inputs[0]) != args.tokens:
            raise ValueError("classifier requires an actual image pack")
        snapshot["mlp_config"] = plan
        result = classifier(snapshot, images, inputs, desc)
    result["plan"] = plan
    result["metadata"].update(device=os.environ.get("CUDA_VISIBLE_DEVICES"), options=OPTIONS,
                              epoch_seed=98326, checkpoint=args.checkpoint.name)
    args.output.write_text(json.dumps(result, allow_nan=False))
    print(result["summary"], flush=True)


if __name__ == "__main__":
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
