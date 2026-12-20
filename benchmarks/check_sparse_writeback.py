"""Compare derived NVFP4 weight banks against hybrid on a trained sparse model."""

import argparse
import json
from pathlib import Path

import torch

from benchmarks.profile_sparse_moe import build
from benchmarks.sparse_outer import prepare_evaluation
from rtx.configs.nvfp4 import NVFP4QuantConfig
from rtx.fp4 import _outer_tensor_scale
from rtx.kernels.nvfp4_quant import compile_nvfp4_quant


@torch.no_grad()
def compare(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    model = build(
        checkpoint["model"],
        "nvfp4",
        attention=checkpoint["config"].get("attention", "bf16"),
    )
    state = prepare_evaluation(model, weight_pack="writeback")
    config = NVFP4QuantConfig(
        scale_layout="mma128", values_per_lane=8, load_bits=128, packed_store_bits=32
    )
    results = []
    for layer, b in enumerate(model.blocks, 1):
        for index, name in enumerate(("gu", "down"), 1):
            w = getattr(b, name)
            data, scale, _ = state.banks[id(w)]
            q, s = torch.empty_like(data), torch.empty_like(scale)
            outer = _outer_tensor_scale(w, "power2")
            compile_nvfp4_quant(*w.shape, config)(w, q, s, outer)
            results.append(
                {
                    "layer": layer,
                    "weight": name,
                    "values": w.numel(),
                    "hybrid_outer": outer.item(),
                    "writeback_outer": b.nvfp4_outer[index].item(),
                    "changed_bytes": int((q != data).sum()),
                    "changed_effective_scales": int(
                        (
                            s.float() * outer != scale.float() * b.nvfp4_outer[index]
                        ).sum()
                    ),
                }
            )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        results = compare(args.checkpoint)
    args.output.write_text(json.dumps(results, allow_nan=False))
    if any(r["changed_bytes"] or r["changed_effective_scales"] for r in results):
        raise AssertionError(
            "Packed weights or effective block scales differ from hybrid"
        )
