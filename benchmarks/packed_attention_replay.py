"""Localize repeatability of fixed-input attention gradients without updates."""

import argparse
import json
from pathlib import Path

import torch

from rtx import MXFP8Attention
from rtx.optim import AdamW
from rtx.self_attention import MXFP8AttentionConfig


def measure(length, packed, repeats):
    torch.manual_seed(741)
    kwargs = {"device": "cuda", "dtype": torch.bfloat16}
    config = MXFP8AttentionConfig(
        projection_precision="mxfp8",
        qkv_projection="combined",
        output_storage="mxfp8",
        output_backward="mxfp8",
    )
    model = MXFP8Attention(512, config=config, autotune="off", **kwargs)
    if packed:
        opt = AdamW(model, autotune="off")
    x = torch.randn(1024, 512, requires_grad=True, **kwargs)
    dy = torch.randn_like(x)
    cu = torch.arange(0, 1025, length, device="cuda", dtype=torch.int32)
    phase = torch.randn(1024, 32, device="cuda")
    params = dict(model.named_parameters())
    rng = torch.cuda.get_rng_state()

    def once():
        torch.cuda.set_rng_state(rng)
        y = model(x, cu_seqlens=cu, max_seqlen=length, sin=phase.sin(), cos=phase.cos())
        grads = torch.autograd.grad(y, (x, *params.values()), dy)
        return dict(zip(["output", "input", *params], (y.detach(), *grads), strict=True))

    ref = once()
    assert all(v.isfinite().all() for v in ref.values())
    report = {}
    for _ in range(repeats):
        obs = once()
        for key, value in obs.items():
            assert value.isfinite().all()
            delta = (value.float() - ref[key].float()).abs()
            if not delta.any():
                continue
            entry = report.setdefault(key, {"changed": 0, "max_abs": 0.0, "max_rel_l2": 0.0})
            entry["changed"] += 1
            entry["max_abs"] = max(entry["max_abs"], delta.max().item())
            entry["max_rel_l2"] = max(
                entry["max_rel_l2"], (delta.norm() / ref[key].float().norm().clamp_min(1e-12)).item()
            )
    assert "output" not in report
    if packed:
        assert all(set(st) == {"master"} for st in opt.state.values())
    return {"packed": packed, "length": length, "repeats": repeats, "changed": report}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = [measure(n, p, 16) for p in [False, True] for n in [64, 512]]
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(results)
