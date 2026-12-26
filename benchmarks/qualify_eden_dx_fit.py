"""Replay archived QK/O dX training using the opt-in RTX projection module."""

import argparse
import json
from functools import partial
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch._inductor import config

from rtx import _routing_hard as hard
from rtx.autotune.eden_projection import DirectSchedule
from rtx.experimental_dx_inductor import ProjectionScaleRounding
from rtx.experimental_eden_layers import EdenProjection
from rtx.experimental_situ_inductor import E32SiTUBackward

from .train_e32_selective_dy import base, setup


def build(a, key):
    model = base.archive.job.build(a, key)
    assert key == "publish" and len(model.layers) == 6
    for layer in model.layers:
        att = layer.self_attn
        assert not att.causal and att.qk_norm.eps == 1e-6
        assert layer.mlp.sinkhorn_length == 512
        for name, policy in (("qkv_proj", "qk"), ("out_proj", "all")):
            old = getattr(att, name)
            assert isinstance(old, base.archive.job.Direct)
            mod = EdenProjection(old.weight, gradient_policy="direct", dx_fit=policy)
            # Hold the archived tile and launch choices fixed across replays.
            shape = mod.weight.new_empty((8192, 512))
            mod._training_plans[mod._key(shape)] = SimpleNamespace(
                config=DirectSchedule(False, *old.plan)
            )
            setattr(att, name, mod)
    return model


def capture(a, ids, ref):
    torch.compiler.reset()
    routed = E32SiTUBackward()
    dense = ProjectionScaleRounding()

    def rewrite(graph):
        routed(graph)
        dense(graph)

    factory = partial(hard.HardRoutingPlan, narrow_repair=True)
    with (
        patch.object(hard, "HardRoutingPlan", wraps=factory) as repair,
        config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False),
    ):
        arm = base.archive.experiment.DecoderArm(a, "publish", ids, model_factory=build)
    assert repair.call_count >= 6 and arm.replay.graph is not None
    assert routed.counts == dict(ref["counts"]["publish"], bytes=1152 * 6 * 8192)
    assert dense.counts["situ"] == 6 and dense.counts["projections"] == 12, dense.counts
    return arm


def replay(board):
    arm = None
    for seed in base.archive.SEEDS:
        a, ids, ref, meta, plan = setup(board, seed)
        control = json.loads(
            (
                base.archive.CONTROL.parent / "out_mean" / f"{a.opt}{seed}.json"
            ).read_bytes()
        )
        extra, window = base.prior.additional_holdout(a)
        assert (
            meta == control["meta"]
            and window == control["extra"]
            and plan == control["plan"]
        )
        arm = capture(a, ids, ref) if arm is None else base.reuse(arm, a, ids, ref)
        assert arm.init == ref["init"]
        for checkpoint in control["checks"]:
            step = checkpoint["step"]
            while arm.cursor < step:
                arm.advance(min(93, step - arm.cursor))
            assert arm.cursor == arm.opt.step.item() == arm.replay.count == step
            assert arm.history == control["history"]["qko_dx"][:step], (seed, step)
            assert arm.check(ids[a.steps :]) == checkpoint["scores"]["qko_dx"]
            print(a.opt, seed, step, "matched", flush=True)
        assert arm.cursor == a.steps == 1500
        assert torch.stack([t.isfinite().all() for t in arm.opt.state()]).all()
        ref_final = control["final"]["qko_dx"]
        assert arm.check(extra) == ref_final["native"]
        assert sha256(arm.rng.numpy()).hexdigest() == ref_final["rng"]
        print(a.opt, seed, "native", ref_final["native"], "RNG matched", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("board", type=int, choices=(0, 1))
    args = parser.parse_args()
    base.study.setup()
    torch.set_float32_matmul_precision("highest")
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        replay(args.board)
