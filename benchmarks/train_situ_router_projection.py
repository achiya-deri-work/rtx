"""Matched E128 router precision study on the same device within a pair."""

import argparse
import gc
import hashlib
from dataclasses import asdict
from pathlib import Path

import torch
from torch._inductor import config

from . import compare_situ_h128_scale as scale
from .situ_share_dy import _READERS, ShareGradient
from .train_situ_h128_learning import (
    LIMIT,
    SEEDS,
    STEPS,
    Training,
    digest,
    settings,
    write,
)
from .train_situ_h128_pool import STUDY as PREVIOUS
from .train_situ_h128_pool import stream

ROOT = scale.ROOT / "rotary_tiles"
STUDY = ROOT / "learning"


def signature(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def run(a, ids, control, rewrite):
    gc.collect()
    torch.cuda.empty_cache()
    trainer = Training(a, "publish", ids, control)
    for layer, common in zip(
        trainer.live.model.layers, trainer.common.layers, strict=True
    ):
        assert layer.mlp.router.affinity_precision == (
            "bf16_fp32" if a.bf16_router else "fp32"
        )
        assert common.mlp.router.affinity_precision == "fp32"
        assert layer.self_attn.qk_tiles == 2
        assert asdict(layer.mlp.plan) == {
            "half_panel": False,
            **a.router_reference["nv"],
        }
    for k in _READERS:
        if "situ_" in k:
            assert rewrite.counts[k] >= a.depth, rewrite.counts
    return trainer.run()


def cohort(opt, folder):
    folder.mkdir(parents=True, exist_ok=True)
    rewrite = ShareGradient()
    if config.post_grad_custom_pre_pass is not None:
        raise RuntimeError("Expected an unused post-grad pass")
    with (
        config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False),
        scale.wide_repair_plans(),
    ):
        for seed in SEEDS:
            prior = scale.load(PREVIOUS / f"e128_{opt}" / f"publish{seed}.json")
            assert prior["torch"] == str(torch.__version__)
            control = None
            for mode, name in (("fp32", "tiles32"), ("bf16_fp32", "router32")):
                path = ROOT / f"{name}.json"
                ref = scale.load(path)
                a = argparse.Namespace(
                    tokens=32768, tall=False, depth=4, router_reference=ref, study=STUDY
                )
                scale.configure(a, ref)
                a.qk_tiles = ref["qk_tiles"]
                a.seed, a.steps, a.opt = seed, LIMIT, opt
                a.inline_phases = False
                a.bf16_router = mode == "bf16_fp32"
                if opt == "adamw":
                    a.schedules = None
                ids = stream(a, seed)
                dest = folder / f"{mode}_{seed}.json"
                print("start", opt, mode, seed, flush=True)
                if dest.exists():
                    result = scale.load(dest)
                else:
                    result = run(a, ids, control, rewrite)
                    result.update(router_projection=mode, reference=signature(path))
                assert result["device"] == str(torch.cuda.get_device_properties(0).uuid)
                assert (
                    result["opt"],
                    result["seed"],
                    result["arm"],
                    result["router_projection"],
                ) == (opt, seed, "publish", mode)
                assert result["reference"] == signature(path) and result[
                    "protocol"
                ] == signature(STUDY / "protocol.md")
                assert result["data"] == digest([ids[:STEPS]]) and result[
                    "consumed"
                ] == digest([ids[: result["step"]]])
                for k in ("data", "validation", "init", "torch", "params", "tokens"):
                    assert result[k] == prior[k], k
                if control:
                    assert control["zero"] == result["zero"]
                    assert len(result["budget"]) == 5
                else:
                    control = result
                if not dest.exists():
                    write(dest, result)
                del ids
                print("saved", dest, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("optimizer", choices=("muon", "adamw"))
    p.add_argument("--out", type=Path, default=STUDY)
    args = p.parse_args()
    settings()
    with (
        torch._dynamo.config.patch(recompile_limit=48),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        cohort(args.optimizer, args.out / args.optimizer)
