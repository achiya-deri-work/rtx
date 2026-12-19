"""Compiled projected cross-attention training with matched independent packs."""

import argparse
import json
from itertools import accumulate
from pathlib import Path

import torch

import rtx
from benchmarks.bench_projected_cute import IDS
from benchmarks.review_training_paths import capture, pair
from rtx.self_attention import _plan_key

CASES = {
    "decoder": ([256] * 16, [1024] * 16, 64, 8, False),
    "long": ([256] * 4, [4096] * 4, 64, 8, False),
    "medium": ([512] * 8, [2048] * 8, 64, 8, False),
    "wide": ([512] * 2, [8192] * 2, 64, 8, False),
    "large": ([1024] * 4, [4096] * 4, 128, 8, False),
    "causal": ([512] * 8, [2048] * 8, 128, 2, True),
    "ragged": (
        [23, 0, 256, 400, 512, 128, 197, 345],
        [512, 131, 1024, 4096, 0, 3801, 2500, 3559],
        64,
        8,
        False,
    ),
}


def run(case, output, candidate="combined_cute"):
    torch.manual_seed(8921)
    qs, ks, d, hk, causal = CASES[case]
    width = 8 * d
    model = rtx.MXFP8CrossAttention(width, head_dim=d, num_kv_heads=hk, causal=causal, device="cuda")
    batch = {}
    for suffix, lengths in (("q", qs), ("k", ks)):
        batch["cu_seqlens_" + suffix] = torch.tensor(
            list(accumulate(lengths, initial=0)), device="cuda", dtype=torch.int32
        )
        batch["max_seqlen_" + suffix] = max(lengths)
        phase = torch.randn(sum(lengths), d // 2, device="cuda")
        batch["sin_" + suffix], batch["cos_" + suffix] = phase.sin(), phase.cos()
    x, memory = (
        torch.randn(sum(lens), width, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        for lens in (qs, ks)
    )
    dy = torch.randn_like(x)
    signature = _plan_key(model._arguments(x, memory, **batch))[0]

    def arm(name):
        plan = rtx.MXFP8AttentionPlan(signature, IDS[name])

        def forward(x, memory):
            return model(x, memory, **batch, plan=plan)

        compiled = torch.compile(forward, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
        return capture(lambda: compiled(x, memory), (x, memory, *model.parameters()), dy)

    report = pair(
        arm("combined_qkv"),
        arm(candidate),
        {
            "candidate": candidate,
            "case": case,
            "q": qs,
            "k": ks,
            "d": d,
            "kv": hk,
            "causal": causal,
            "torch": torch.__version__,
        },
    )
    output.write_text(json.dumps(report, allow_nan=False))
    if max(report["metadata"]["relative_l2"]) > 0.005:
        raise ArithmeticError("output or gradient relative L2 above 0.005")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--candidate", choices=("combined_cute", "combined_cute_small_query"), default="combined_cute"
    )
    args = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args.case, args.output, args.candidate)
