"""Time the deterministic attention alternatives from the dense D512 trace."""

import argparse
import json
from functools import partial
from pathlib import Path

import torch
from torch.nn import functional as F

from rtx import flash_attention
from rtx.autotune.flash_attention import tune_flash_attention

from .compare_situ_mx import capture, measure, screen
from .compare_situ_published_model import settings
from .tail_fast_rope import Pair


def sdpa(q, k, v):
    return F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    ).transpose(1, 2)


def run(folder):
    torch.manual_seed(743)
    src = torch.randn(16, 512, 1536, device="cuda").bfloat16()
    angle = torch.outer(
        torch.arange(512, device="cuda").float(),
        10000 ** (-torch.arange(32, device="cuda") / 32),
    )
    args = [
        x.detach().requires_grad_()
        for x in Pair.apply(src, src.new_ones(2, 64), angle.cos(), angle.sin(), 8)
    ]
    dy = torch.randn_like(args[0])
    ref_args = [x.float().detach().requires_grad_() for x in args]
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        out = sdpa(*ref_args)
        ref = (out.detach(), *torch.autograd.grad(out, ref_args, dy.float()))
    plan = tune_flash_attention(*args, autotune_cache_dir=folder / "attention_cache")
    print(plan)
    graphs = {}
    scores = {}
    for k, fn in (("sdpa", sdpa), ("rtx", partial(flash_attention, plan=plan))):
        g = graphs[k] = capture(fn, args, dy)
        _, scores[k] = screen(g, ref)
        assert all(c > 0.999 and err < 0.02 for c, err in scores[k])
        print(k, scores[k])
        expected = [x.clone() for x in (g[2], *g[3])]
        g[0].replay()
        g[1].replay()
        assert all(
            torch.equal(a, b) for a, b in zip(expected, (g[2], *g[3]), strict=True)
        )
    record = measure(graphs, ("sdpa", "rtx"), 16)
    record.update(
        scores=scores,
        plan=str(plan),
        torch=str(torch.__version__),
        device=str(torch.cuda.get_device_properties(0).uuid),
    )
    (folder / "attention.json").write_text(
        json.dumps(record, allow_nan=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    a = p.parse_args()
    settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(a.out)
