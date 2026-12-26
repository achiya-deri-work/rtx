"""Check paired derivative cache hints against the archived masked-byte models."""

import argparse
import json
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.cpp_extension import load

from . import compare_masked_updates as timing
from . import train_masked_dense as dense
from .report_masked_dense import ROOT, TOKENS


def run(d, opt, *, rounding=False, confirm=False, packs=(), reverse=False):
    if packs:
        from rtx.experimental_situ_eden import _PACK_GRIDS

        if len(set(packs)) != len(packs) or not set(packs) <= _PACK_GRIDS.keys():
            raise ValueError("Expected distinct joint pack schedules")
        confirm = True
    prior = ROOT / "refresh" / f"d{d}"
    source = (ROOT / "d512" if d == 512 else prior) / "plans.json"
    archive = json.loads((prior / f"stack{opt}.json").read_bytes())
    assert archive["torch"] == str(torch.__version__)
    assert archive["device"] == str(torch.cuda.get_device_properties(0).uuid)
    a = SimpleNamespace(
        seed=741,
        batch=TOKENS // 512,
        seq=512,
        steps=12 + 16 * timing.REPEATS,
        masked_bytes=True,
        inline_phases=True,
        opt=opt,
        group_dense_muon=opt == "muon",
        plans=json.loads(source.read_bytes()),
    )
    assert a.plans["situ"]["nv"]["adjoint_path"] == "paired_wide"
    ids, task = dense.batches(dense.DATA, a)
    held = ids[a.steps :]
    assert dense.job.digest([held]) == archive["validation"]
    assert dense.job.digest(ids[: a.steps].split(64)) == archive["training"]

    counts = {}

    def make(tag):
        cfg = deepcopy(a)
        if tag in packs:
            cfg.plans["situ"]["nv"]["joint_pack"] = tag
        if tag not in ("nv", "mx"):
            cfg.plans["situ"]["nv"]["adjoint_path"] = "paired_evict"
        if confirm or tag in ("situ", "projections", "both"):
            from torch._inductor import config

            from rtx.experimental_dense_inductor import DenseScaleRounding

            assert config.post_grad_custom_pre_pass is None
            torch.compiler.reset()
            rewrite = DenseScaleRounding(
                situ=tag in ("situ", "both") or tag in packs,
                projections=tag in ("projections", "both") or tag in packs,
            )
            with config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False):
                arm = dense.DecoderArm(
                    cfg,
                    "mx" if tag == "mx" else "publish",
                    ids,
                    model_factory=dense.build,
                )
            counts[tag] = dict(rewrite.counts)
            print("rewrites", tag, counts[tag], flush=True)
            depth = len(arm.model.layers)
            assert rewrite.counts["situ"] == depth * rewrite.situ
            assert rewrite.counts["projections"] == 2 * depth * rewrite.projections
        else:
            arm = dense.DecoderArm(
                cfg, "mx" if tag == "mx" else "publish", ids, model_factory=dense.build
            )
        assert arm.init == archive["init"]
        if packs and tag != "mx":
            assert all(
                layer.mlp.plan.joint_pack == (tag if tag in packs else "")
                for layer in arm.model.layers
            )
        dense.verify(arm, opt)
        return arm

    def check(arms):
        scores = {}
        for tag, arm in arms.items():
            dense.verify(arm, opt)
            key = ("mx" if tag == "mx" else "nv") + ("_tuned" if d == 1024 else "")
            assert arm.history == archive["history"][key][: arm.cursor], (
                tag,
                arm.cursor,
            )
            scores[tag] = arm.check(held)
            assert torch.isfinite(torch.tensor(scores[tag])).all()
            if arm.cursor == a.steps:
                assert all(torch.isfinite(t).all() for t in arm.opt.state())
        reference = "both" if packs else "evict"
        for tag in arms.keys() - {"mx", reference}:
            assert scores[tag] == scores[reference]
            assert torch.equal(arms[tag].rng, arms[reference].rng)
            dense.job.equal(arms[tag].opt.state(), arms[reference].opt.state())
        return scores

    keys = (
        ["mx", "evict", "situ", "projections", "both"]
        if rounding
        else ["mx", "nv", "evict"]
    )
    if confirm:
        keys = ["mx", "evict", "both"]
    if packs:
        keys = ["mx", "both", *packs]
    order = ((opt == "adamw") != confirm) ^ reverse
    result = timing.interleave(keys, order, make, check)
    if packs:
        result.update(packs=list(packs), reverse=order)
    if rounding or confirm:
        result["counts"] = counts
        result["confirm"] = confirm
    result.update(
        width=d,
        opt=opt,
        task=task,
        screen=sha256(source.read_bytes()).hexdigest(),
        **{
            k: archive[k] for k in ("device", "torch", "training", "validation", "init")
        },
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("d", type=int, choices=(512, 1024))
    p.add_argument("opt", choices=("adamw", "muon"))
    p.add_argument("out", type=Path)
    variants = p.add_mutually_exclusive_group()
    variants.add_argument("--rounding", action="store_true")
    variants.add_argument("--confirm", action="store_true")
    variants.add_argument("--packs", nargs="+", default=[])
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    if a.out.exists() or (a.d == 1024 and a.opt == "adamw"):
        p.error("Use a fresh output path and a recipe with a refresh archive")
    load(
        name="rtx_e32_capture",
        sources=[str(Path(__file__).with_name("situ_e32_capture.cpp"))],
        with_cuda=True,
        is_python_module=False,
    )
    dense.job.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        data = run(
            a.d,
            a.opt,
            rounding=a.rounding,
            confirm=a.confirm,
            packs=a.packs,
            reverse=a.reverse,
        )
    with a.out.open("x") as out:
        print(json.dumps(data, allow_nan=False), file=out)
