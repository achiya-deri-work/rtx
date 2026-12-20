"""Check trained SwiGLU row scaling against the original grouped GEMM."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from benchmarks.profile_sparse_moe import build, load
from benchmarks.sparse_outer import prepare_evaluation
from benchmarks.sparse_swiglu import rel
from rtx._grouped_lowp import _expert_mm
from rtx._nvfp4_moe import _gate, _swiglu_down
from rtx.fp4 import _outer_tensor_scale


@torch.no_grad()
def run(args):
    params, batches = load(args, count=8)
    model = build(params, "nvfp4", attention="mxfp8")
    prepare_evaluation(model)
    rows = []
    for i, (ids, _, pos, cu) in enumerate(batches):
        x = model.embed(ids.cuda()).bfloat16()
        tables = model.attention_inputs(ids.cuda(), pos.cuda(), cu.cuda())
        for l, b in enumerate(model.blocks):
            x0 = b.attention(x, *tables)
            z = b.mid(x0.float()).bfloat16()
            route = b.router(z)
            pre = _gate(
                z,
                b.gu.view(60, 512, 768),
                route.expert_ids,
                route.inverse,
                b.nvfp4_outer[:2],
                "amax",
            )
            down = b.down.view(60, 768, 256)
            ws = b.nvfp4_outer[2:]
            p, alt = _swiglu_down(pre, down, ws, "power2")
            # Emulate power-of-two row scales using the tensor-scale GEMM.
            peak = p.abs().amax(-1, keepdim=True).float()
            rs = torch.where(
                peak > 0, torch.exp2(torch.ceil(torch.log2(peak / 2688))), 1
            )
            ref = _expert_mm(
                (p / rs).bfloat16(), down, torch.cat((torch.ones_like(ws), ws))
            )
            expected = (ref * rs).bfloat16()
            standard = _expert_mm(
                p, down, torch.cat((_outer_tensor_scale(p, "power2"), ws))
            )
            g, u = pre.float().chunk(2, -1)
            nominal = (F.silu(g) * u).bfloat16()
            rows.append(
                {
                    "layer": l + 1,
                    "batch": i,
                    "product_diff": int((p != nominal).sum()),
                    "matching_policy_diff": int((alt != expected).sum()),
                    "vs_tensor": rel(alt, standard),
                    "diff_elements": int((alt != standard).sum()),
                }
            )
            # Propagate only the baseline so later layers see identical inputs.
            x = b(x, *tables)
    args.output.write_text(json.dumps(rows, allow_nan=False))
    if any(r["product_diff"] or r["matching_policy_diff"] for r in rows):
        raise AssertionError("Fused product or projection disagrees with row reference")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--corpus", type=Path, default=Path("training_data/byte150/fineweb.npy")
    )
    parser.add_argument("--output", type=Path, required=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(parser.parse_args())
