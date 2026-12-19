"""Matched compiled SwiGLU training graphs for the saved-product dW schedules."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

import rtx
from benchmarks.cute49_trials import graph, measure, signature
from rtx.autotune.mlp import make_mlp_adapter, mlp_structural_seeds


def compare(m, k, h, overlap, quick):
    torch.manual_seed(491)
    layer = rtx.MXFP8MLP(k, h, device="cuda", backward_state="mxfp8")
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn_like(x)
    params = (x, *layer.parameters())
    adapter = make_mlp_adapter(x, *params[1:], backward_state="mxfp8")
    cfg = mlp_structural_seeds(adapter, "mxfp8", "train")[0]
    assert cfg.saved_gate_quant and cfg.saved_reblock
    runs, owners = {}, []
    for warps in (0, 4, 8):
        layer.config = replace(cfg, saved_reblock_warps=warps, backward_overlap=overlap)
        assert adapter.rejection(layer.config) is None
        compiled = torch.compile(
            layer, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
        )
        result = []

        def step(compiled=compiled, result=result):
            y = compiled(x)
            result[:] = [y, *torch.autograd.grad(y, params, dy)]

        g = graph(step)
        digest = signature(*result)
        if not warps:
            ref = digest
        assert digest == ref
        owners.append((compiled, result))
        runs["base" if not warps else str(warps)] = g

    with torch.no_grad():
        x.normal_()
        dy.normal_()
    for g in runs.values():
        g.replay()
    for _, results in owners[1:]:
        torch.testing.assert_close(results, owners[0][1], rtol=0, atol=0)
    assert signature(*owners[0][1]) != ref
    rec = measure(runs, 2, quick)
    rec.update(config=adapter.config_id(cfg), digest=ref)
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("output", type=Path)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    record = {}
    for m, k, h in [(16384, 768, 2048), (8192, 1536, 4096), (2048, 768, 2048)]:
        for overlap in (True, False):
            torch._dynamo.reset()
            with torch.cuda.stream(torch.cuda.Stream()):
                shape = f"{m}-{k}-{h}-{overlap}"
                rec = compare(m, k, h, overlap, args.quick)
                print(shape, rec["median_us"], rec["speedup"], flush=True)
                record[shape] = rec
                args.output.write_text(
                    json.dumps(record, indent=2, allow_nan=False) + "\n"
                )
