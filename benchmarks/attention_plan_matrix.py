"""Screen both masks, MHA/GQA and D64/D128. Confirm promoted plans with spaced replays."""
import argparse
from contextlib import nullcontext
from itertools import accumulate, product
import json
import os
from pathlib import Path
import tempfile
import time

import torch

import rtx
from rtx.autotune import tune_flash_attention
from rtx.autotune.flash_attention import _TILES
from rtx.autotune.attention_plans import _capture, _errors
from rtx.autotune.mxfp8_attention import compare
from .qualify_attention_plans import HOLDOUT
from .review_varlen_attention import PACKS


def check(kind, causal, hk, d, uniform, root, compiled, screen, holdout=False):
    torch.manual_seed(419)
    module = kind.startswith("layer")
    backward = kind in ("layer", "bf16", "sink", "qk")
    lengths = PACKS["flat"] if uniform else HOLDOUT["shuffled"]
    bound = 1024 if uniform else 2048
    samples = None if uniform else [lengths, HOLDOUT["tails"], HOLDOUT["sparse"]]
    if holdout:
        lengths = (120, 1928, 911, 1137, 1664, 384, 1493, 555) * 2
    t = sum(lengths)
    cu = torch.tensor(list(accumulate(lengths, initial=0)), device="cuda", dtype=torch.int32)

    def rand(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16, requires_grad=backward)

    if module:
        layer = rtx.MXFP8SelfAttention(8*d, num_kv_heads=hk, causal=causal, device="cuda",
                                       autotune="balanced", autotune_cache_dir=root)
        x = rand(t, 8*d)
        angle = torch.randn(t, d//2, device=x.device)
        kw = dict(sin=angle.sin(), cos=angle.cos(), cu_seqlens=cu, max_seqlen=bound)
        inputs = (x, *layer.parameters())
        torch.cuda.synchronize()
        start = time.monotonic()
        layer.autotune_(x, **kw, workload_samples=samples)
        chosen = next(iter(layer._plans.values()))

        def call(use):
            if use:
                return layer(x, **kw)
            return rtx.mxfp8_self_attention(
                x, layer.q_proj.weight, layer.k_proj.weight, layer.v_proj.weight, layer.out_proj.weight,
                qk_weight=layer.qk_weight, log_gain=layer.log_gain, causal=causal, head_dim=d, **kw)
    else:
        q, k, v = rand(t, 8, d), rand(t, hk, d), rand(t, hk, d)
        kw = dict(causal=causal, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=bound, max_seqlen_k=bound)
        if kind == "inference":
            kw["inference_precision"] = "mxfp8"
        if kind == "sink":
            kw["sink_logit"] = torch.randn((t, 8), device="cuda", requires_grad=True)
        if kind == "qk":
            from rtx.formats.qk_mxfp8 import make_qk_mxfp8_tensor
            def pack(a):
                codes = torch.full((*a.shape[:-1], d//32), 123, dtype=torch.uint8, device=a.device)
                data = (a.detach() * 16).to(torch.float8_e4m3fn)
                return make_qk_mxfp8_tensor(data, codes, a.dtype).requires_grad_()
            q, k = pack(q), pack(k)
        inputs = (q, k, v) + ((kw["sink_logit"],) if kind == "sink" else ())
        torch.cuda.synchronize()
        start = time.monotonic()
        plan = tune_flash_attention(q, k, v, **kw, workload_samples=samples, autotune_cache_dir=root)
        chosen = _TILES.index((plan.tile, plan.backward_tile))

        def call(use):
            return rtx.flash_attention(q, k, v, **kw, plan=plan if use else None)

    torch.cuda.synchronize()
    elapsed = time.monotonic() - start
    path = next(Path(root).rglob("*.json"), None)
    row = dict(kind=kind, causal=causal, hk=hk, d=d, uniform=uniform, gpu=torch.cuda.get_device_name(),
               ordinal=os.getenv("CUDA_VISIBLE_DEVICES"), torch=str(torch.__version__), selected=chosen,
               seconds=elapsed, record=json.loads(path.read_text()) if path else None, compiled=compiled,
               lengths=lengths, holdout=holdout)
    if path is None:
        # A cold compile can exhaust the budget before a complete comparison.
        row.update(selected=None, status="no_complete_trials")
        return row
    if chosen and not screen:
        if compiled:
            call = torch.compile(call, fullgraph=True, dynamic=False)
        dy = torch.randn((t, 8*d) if module else (t, 8, d), device="cuda", dtype=torch.bfloat16)
        def run(use):
            y = call(use)
            return (y.detach(), *torch.autograd.grad(y, inputs, dy)) if backward else (y,)
        a, ref = _capture(run, False, 3)
        b, out = _capture(run, True, 3)
        errors = _errors(ref, out, .005)
        if errors is None:
            raise ValueError("selected plan failed confirmation")
        row.update(errors=errors, timing=compare(a, b, repeats=4, gap=4))
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kinds", nargs="+", choices=("layer", "layer_eval", "bf16", "bf16_eval",
                                                    "inference", "sink", "qk"))
    parser.add_argument("--mask", choices=("causal", "bidi", "both"), default="both")
    layouts = parser.add_mutually_exclusive_group()
    layouts.add_argument("--uniform", action="store_true")
    layouts.add_argument("--holdout", action="store_true", help="Confirm on unseen sequence lengths")
    parser.add_argument("--screen", action="store_true")
    parser.add_argument("--compiled", action="store_true")
    parser.add_argument("--kv", type=int, choices=(2, 8))
    parser.add_argument("--dim", type=int, choices=(64, 128))
    args = parser.parse_args()
    masks = (True, False) if args.mask == "both" else (args.mask == "causal",)
    for kind, causal, hk, d in product(args.kinds, masks, (8, 2), (64, 128)):
        if (args.kv and args.kv != hk) or (args.dim and args.dim != d):
            continue
        grad = torch.no_grad() if kind.endswith("_eval") or kind == "inference" else nullcontext()
        with tempfile.TemporaryDirectory() as root, torch.cuda.stream(torch.cuda.Stream()), grad:
            row = check(kind, causal, hk, d, args.uniform, root, args.compiled, args.screen, args.holdout)
            print(json.dumps(row, allow_nan=False), flush=True)
        if args.compiled:
            torch._dynamo.reset()
