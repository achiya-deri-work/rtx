"""Measure D512 end-to-end training with QK gradients packed in inverse RoPE."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from types import MethodType, SimpleNamespace

import torch
from torch._inductor import config
from torch.utils.cpp_extension import load

from rtx.experimental_dense_inductor import DenseScaleRounding

from . import compare_masked_updates as timing
from . import e32_rotary as fusion
from . import train_masked_dense as dense
from .report_masked_dense import ROOT

REF = ROOT / "refresh/rounding"


def run(board, reverse, tiles):
    opt = ("adamw", "muon")[board]
    path = REF / f"cfrnd512_{board}.json"
    control = json.loads(path.read_bytes())
    plan = ROOT / "d512/plans.json"
    assert sha256(plan.read_bytes()).hexdigest() == control["screen"]
    assert control["device"] == str(torch.cuda.get_device_properties(0).uuid)
    assert control["torch"] == str(torch.__version__)
    a = SimpleNamespace(
        seed=741,
        batch=16,
        seq=512,
        steps=524,
        masked_bytes=True,
        inline_phases=True,
        opt=opt,
        group_dense_muon=bool(board),
        plans=json.loads(plan.read_bytes()),
    )
    a.plans["situ"]["nv"]["adjoint_path"] = "paired_evict"
    ids, task = dense.batches(dense.DATA, a)
    held = ids[a.steps :]
    assert task == control["task"]
    assert dense.job.digest(ids[: a.steps].split(64)) == control["training"]
    assert dense.job.digest([held]) == control["validation"]
    counts = {}

    def create(key):
        torch.compiler.reset()
        mx = key == "mx"
        fused = key.startswith("tile")
        rewrite = (
            fusion.RotaryRounding()
            if fused
            else DenseScaleRounding(situ=not mx, projections=not mx)
        )

        def build(cfg, mode):
            model = dense.build(cfg, mode)
            if fused:
                for layer in model.layers:
                    att = layer.self_attn
                    p = att.qkv_proj.plan
                    assert not p["prepack"] and p["parallel"] == "dw_first"
                    att.qkv_proj.plan = tuple(
                        p[k] for k in ("fwd", "dx", "dw", "parallel")
                    )
                    att.qk_tiles = int(key[-1])
                    att.forward = MethodType(fusion._packed_attention, att)
            return model

        with config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False):
            arm = dense.DecoderArm(
                a, "mx" if mx else "publish", ids, model_factory=build
            )
        assert arm.init == control["init"] and arm.replay.graph is not None
        assert (arm.opt.dense_plan is not None) == bool(board)
        for layer in arm.model.layers:
            att = layer.self_attn
            assert not att.causal and att.qk_norm.eps == 1e-6
            assert att.rope.cos.dtype == att.rope.sin.dtype == torch.float32
            assert (att.forward.__func__ is fusion._packed_attention) == fused
        counts[key] = dict(rewrite.counts)
        expected = control["counts"]["mx" if mx else "both"].copy()
        if fused:
            expected["rotary"] = 6
        assert counts[key] == expected, (counts[key], expected)
        return arm

    def check(arms):
        scores = {}
        for key, arm in arms.items():
            tag = "mx" if key == "mx" else "both"
            assert arm.history == control["history"][tag][: arm.cursor], (
                key,
                arm.cursor,
            )
            scores[key] = arm.check(held)
            assert scores[key] == next(
                c["scores"][tag] for c in control["checks"] if c["step"] == arm.cursor
            )
            if key.startswith("tile"):
                assert torch.equal(arms["nv"].rng, arm.rng)
                dense.job.equal(arms["nv"].opt.state(), arm.opt.state())
        return scores

    keys = ("mx", "nv", *(f"tile{t}" for t in tiles))
    data = timing.interleave(keys, reverse, create, check)
    return dict(
        data,
        counts=counts,
        reverse=reverse,
        archive=sha256(path.read_bytes()).hexdigest(),
        opt=opt,
        source={
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in map(Path, (__file__, fusion.__file__, dense.__file__))
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    p.add_argument("out", type=Path)
    p.add_argument("--tiles", type=int, nargs="+", choices=(1, 2, 4), default=[1])
    p.add_argument("--reverse", action="store_true")
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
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
        result = run(args.board, bool(args.board) ^ args.reverse, args.tiles)
    with args.out.open("x") as f:
        json.dump(result, f, allow_nan=False)
