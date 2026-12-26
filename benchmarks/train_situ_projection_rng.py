"""Sustained training with inline draws in both NVFP4 projection and SiTU paths."""

import argparse
from pathlib import Path

import torch
from torch._inductor import config

from . import train_situ_neighbors as control
from .situ_partner_rng import TrainingSeeds

ROOT = control.ROOT.parent / "projection_rng"
ROLES = ("qkv", "o", "shared", "routed")
REMOVED = (
    4
    * (2 * 256 + 32768 * 768 * 4 // 8 + 32768 * (2 * 768 + 2048 + 5 * 768 + 2048) // 16)
    * 4
)


def verify(record, ref, mx):
    for key in (
        "opt",
        "seed",
        "torch",
        "params",
        "tokens",
        "device",
        "zero",
        "init",
        "data",
        "validation",
        "reference",
        "recipe",
        "protocol",
        "independent_norms",
    ):
        assert record[key] == ref[key], key
    assert record["study"] == control.signature(ROOT / "protocol.md")
    assert record["recipe"] == "nv" and record["inlined"] == dict.fromkeys(ROLES, 4)
    assert record["removed_uniform_bytes"] == REMOVED
    n = min(record["step"], ref["step"])
    assert n >= 3000
    if record["history"][:n] != ref["history"][:n]:
        for i, (a, b) in enumerate(
            zip(record["history"][:n], ref["history"][:n], strict=True), 1
        ):
            if a != b:
                raise AssertionError(("changed training update", i, a, b))
    for a, b in zip(record["fixed"], ref["fixed"], strict=True):
        assert all(a[k] == b[k] for k in ("step", "native", "bf16")), a["step"]
    control.match(mx, record)
    return n


def run(opt, folder):
    ref = control.study.load(control.REFERENCE)
    a = control.configuration(opt, ref)
    a.panel_reference = ref
    folder.mkdir(parents=True, exist_ok=True)
    rewrite = TrainingSeeds(ROLES)
    assert config.post_grad_custom_pre_pass is None
    with (
        config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False),
        control.study.scale.wide_repair_plans(),
    ):
        for seed in control.SEEDS:
            a.seed = seed
            previous = control.ROOT / opt / f"nv{seed}.json"
            base = control.study.load(previous)
            mx = control.study.load(control.ROOT / opt / f"mx{seed}.json")
            assert base["device"] == str(torch.cuda.get_device_properties(0).uuid)
            assert base["torch"] == str(torch.__version__)
            path = folder / f"inline{seed}.json"
            if path.exists():
                verify(control.study.load(path), base, mx)
                continue
            ids = control.stream(a, seed)
            print("start", opt, seed, flush=True)
            before = rewrite.counts.copy()
            result = control.trial(a, ids, "nv", mx, rewrite)
            diff = rewrite.counts - before
            result.update(
                study=control.signature(ROOT / "protocol.md"),
                inlined={k: diff[k] for k in ROLES},
                removed_uniform_bytes=diff["bytes"],
            )
            matched = verify(result, base, mx)
            assert result["consumed"] == control.digest([ids[: result["step"]]])
            control.write(path, result)
            print(
                "saved",
                seed,
                "identical steps",
                matched,
                "vs MX",
                mx["fixed"][-1]["ms"] / result["fixed"][-1]["ms"],
                flush=True,
            )
            del ids


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=("muon", "adamw"))
    p.add_argument("--out", type=Path, default=ROOT)
    args = p.parse_args()
    control.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=48),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        run(args.opt, args.out / args.opt)
