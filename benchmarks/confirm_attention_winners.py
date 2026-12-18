"""Confirm plans chosen outside compilation on the full caller-facing operation."""
import argparse
from itertools import accumulate
import json
import os
from pathlib import Path
import tempfile

import torch

import rtx
from rtx.autotune import tune_flash_attention
from rtx.autotune.flash_attention import _TILES
from rtx.autotune.attention_plans import _capture, _errors
from rtx.autotune.mxfp8_attention import compare
from .qualify_attention_plans import HOLDOUT
from .review_varlen_attention import PACKS


def check(mode, root, compiled):
    torch.manual_seed(419)
    direct = mode in ("bf16", "inference")
    backward = mode != "inference"
    if mode == "uniform":
        lengths = PACKS["flat"]
        samples = None
        bound = 1024
    else:
        lengths = PACKS["images"] if direct else HOLDOUT["shuffled"]
        samples = [lengths, HOLDOUT["tails"], HOLDOUT["sparse"]]
        bound = 2048
    cu = torch.tensor(list(accumulate(lengths, initial=0)), device="cuda", dtype=torch.int32)
    t = sum(lengths)
    def rand(*dims):
        return torch.randn(*dims, device="cuda", dtype=torch.bfloat16, requires_grad=backward)

    if direct:
        inputs = tuple(rand(t, 8, 64) for _ in range(3))
        kw = dict(cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=bound, max_seqlen_k=bound,
                  inference_precision=None if backward else "mxfp8")
        plan = tune_flash_attention(*inputs, **kw, workload_samples=samples, autotune_cache_dir=root)
        choice = _TILES.index((plan.tile, plan.backward_tile))
        def forward(use):
            return rtx.flash_attention(*inputs, **kw, plan=plan if use else None)
    else:
        model = rtx.MXFP8SelfAttention(512, device="cuda", autotune="balanced", autotune_cache_dir=root)
        x = rand(t, 512)
        pos = torch.randn(t, 32, device=x.device)
        kw = dict(sin=pos.sin(), cos=pos.cos(), cu_seqlens=cu, max_seqlen=bound)
        model.autotune_(x, **kw, workload_samples=samples)
        choice = next(iter(model._plans.values()))
        inputs = (x, *model.parameters())
        def forward(use):
            if use:
                return model(x, **kw)
            return rtx.mxfp8_self_attention(
                x, model.q_proj.weight, model.k_proj.weight, model.v_proj.weight,
                model.out_proj.weight, qk_weight=model.qk_weight, log_gain=model.log_gain, head_dim=64, **kw)

    result = dict(mode=mode, compiled=compiled, ordinal=os.getenv("CUDA_VISIBLE_DEVICES"), torch=str(torch.__version__),
                  gpu=torch.cuda.get_device_name(), selected=choice, lengths=lengths,
                  record=json.loads(next(Path(root).rglob("*.json")).read_text()))
    if compiled:
        forward = torch.compile(forward, fullgraph=True, dynamic=False)
    if choice:
        dy = torch.randn_like(inputs[0])
        def run(use):
            y = forward(use)
            return (y.detach(), *torch.autograd.grad(y, inputs, dy)) if backward else (y,)
        a, ref = _capture(run, False, 3)
        b, out = _capture(run, True, 3)
        errors = _errors(ref, out, .005)
        if errors is None:
            raise RuntimeError("invalid selected plan")
        result.update(errors=errors, timing=compare(a, b, repeats=4, gap=4))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modes", nargs="+", choices=("uniform", "mixed", "bf16", "inference"))
    parser.add_argument("--compiled", action="store_true")
    args = parser.parse_args()
    for mode in args.modes:
        with tempfile.TemporaryDirectory() as directory, torch.cuda.stream(torch.cuda.Stream()):
            print(json.dumps(check(mode, directory, args.compiled), allow_nan=False), flush=True)
