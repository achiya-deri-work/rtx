"""A single projection forward, MXFP8 dX and the original NVFP4 dW.

Test updates 13-160 or 13-1500. At step 160 the two runs share one
prefix, then separate with identical weights, state, counters and RNG.
"""

import json
import time
from hashlib import sha256
from pathlib import Path

import torch
from torch._inductor import config

from rtx import experimental_direct_projection as direct
from rtx.fp8_bwd import _intern_bwd_config, _mxfp8_dx_compiler_visible

from . import early_gradient_window as screen

trial, train, tail = screen.trial, screen.train, screen.tail
ROOT = screen.audit.ROOT / "window"
LENGTHS = (37,) * 4 + (112, 112, 112, 111) * 2 + (112, 112, 111, 111)


class Output(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, key):
        ctx.save_for_backward(x, w)
        ctx.key = key
        return direct._direct_forward(x, w, "projection_wide")

    @staticmethod
    def backward(ctx, grad):
        x, w = ctx.saved_tensors
        y = grad.contiguous()
        u = torch.rand(y.numel() // 8 + 256, device=y.device, dtype=torch.float32)
        # Retain the original scale draws and layout for dW, including
        # the unused dX pack. No second forward or discarded GEMM.
        _, _, qw, aw, _, fw, xt, xa, _, _ = direct._direct_axes(y, u[256:], [x, w])
        dw = direct._gemm(qw, xt, aw, xa, fw, "64x64")
        dx = _mxfp8_dx_compiler_visible(y, x, w, ctx.key)
        return dx, dw, None


class Layer(torch.nn.Module):
    def __init__(self, proj, key):
        super().__init__()
        self.weight = proj.weight
        self.key = key

    def forward(self, x):
        return Output.apply(
            x.contiguous().view(-1, 512), self.weight, self.key
        ).view_as(x)


def build(a, key):
    assert key == "publish" and a.plans["out"]["nv"] == {
        "prepack": False,
        "dx": "plain",
        "dw": "64x64",
        "parallel": "dw_first",
        "fwd": "projection_wide",
    }
    model = train.build(a, key)
    _, b = train.mx_linear(a.plans["out"]["mx"], 8192, 512, 512)
    cfg = _intern_bwd_config(b)
    for layer in model.layers:
        att = layer.self_attn
        att.out_proj = Layer(att.out_proj, cfg)
    return model


def make(a, ids, k, ref):
    if k == "long":
        torch.compiler.reset()
        rules = trial.packed.DenseScaleRounding(projection_zero_safe=True)
        with config.patch(post_grad_custom_pre_pass=rules, fx_graph_cache=False):
            arm = train.DecoderArm(a, "publish", ids, model_factory=build)
        assert dict(rules.counts) == ref["counts"]["s16"]["round"]
        assert arm.replay.graph is not None
    else:
        arm, counts = trial.capture(a, "s16" if k == "early" else k, ids)
        assert counts == ref["counts"]["s16" if k == "early" else k]
    assert ref["init"] == arm.init
    return arm


def run(opt, seed):
    raw = (ROOT / f"{opt}{seed}.json").read_bytes()
    study = json.loads(raw)
    original = (screen.audit.ROOT / f"{opt}{seed}.json").read_bytes()
    assert study["archive"] == sha256(original).hexdigest()
    ref = json.loads(original)
    screen.audit.check(ref, opt, seed)
    a = trial.study.tokens.source.config(opt, seed)
    plan = trial.packed.plan_bytes(512, opt, overlap=True)
    assert sha256(plan).hexdigest() == ref["plans"]
    a.plans = json.loads(plan)
    ids, task = train.batches(train.DATA, a)
    held = ids[a.steps :]
    extra, window = trial.holdout(a)
    assert window == ref["extra"] and task == ref["task"]
    assert study["device"] == str(torch.cuda.get_device_properties(0).uuid)
    assert study["torch"] == str(torch.__version__)
    assert (
        train.job.digest(ids[:1500].split(64)) == ref["data"]
        and train.job.digest([held]) == ref["validation"]
    )
    keys = ("mx", "s16", "long")
    reverse = ref["reverse"]
    arms = {}
    setup = {}
    for k in (*keys, "early"):
        start = time.monotonic()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        arm = arms[k] = make(a, ids, k, ref)
        setup[k] = {
            "seconds": time.monotonic() - start,
            "peak": torch.cuda.max_memory_allocated() - before,
        }
        assert tail.names(arm) == tail.names(arms["mx"])
        if k != "long":
            assert arm.history == ref["history"]["s16" if k == "early" else k][:12]
    screen.restore(arms["long"], screen.save(arms["s16"]))
    rows = []
    checks = []
    for g in range(4):
        if g:
            time.sleep(4)
            keys = ("mx", "s16", "long", "early")
        for k in trial.timing.order(keys, g, reverse):
            arm = arms[k]
            count = LENGTHS[
                sum(r["key"] == k for r in rows) + (4 if k == "early" else 0)
            ]
            start = time.perf_counter()
            gpu = arm.advance(count)
            wall = (time.perf_counter() - start) * 1000 / count
            rows.append(
                {
                    "key": k,
                    "group": g,
                    "step": arm.cursor,
                    "count": count,
                    "wall_ms": wall,
                    "gpu_ms": gpu,
                    "phase_ms": arm.phase_times[-1],
                }
            )
        if not g:
            long = arms["long"]
            assert long.cursor == 160
            target = study["results"]["out_dx"]
            assert long.history[12:] == target["history"], next(
                i
                for i, (x, y) in enumerate(zip(long.history[12:], target["history"]))
                if x != y
            )
            assert long.check(held) == target["scores"][-1]
            screen.restore(arms["early"], screen.save(long))
        for key, arm in arms.items():
            train.verify(arm, opt)
            assert arm.cursor == arms["mx"].cursor
            if key in ("mx", "s16"):
                assert arm.history == ref["history"][key][: arm.cursor]
            if key != "mx":
                assert torch.equal(arm.rng, arms["s16"].rng)
        scores = {k: arm.check(held) for k, arm in arms.items()}
        checks.append({"step": arms["mx"].cursor, "scores": scores})
        print("check", seed, arms["mx"].cursor, scores, flush=True)
    final = {}
    for k, arm in arms.items():
        assert arm.cursor == 1500 and torch.isfinite(torch.tensor(arm.history)).all()
        assert torch.stack([v.isfinite().all() for v in arm.opt.state()]).all()
        native = arm.check(extra)
        common = (
            native
            if k == "mx"
            else train.common_readout(
                arms["mx"], arm, extra, {"mx": final["mx"]["native"]}
            )["publish"]
        )
        assert arm.check(extra) == native
        final[k] = {
            "native": native,
            "common": common,
            "rng": sha256(arm.rng.numpy()).hexdigest(),
        }
        if k in ("mx", "s16"):
            assert final[k] == ref["final"][k]
    print("final", opt, seed, final, flush=True)
    return {
        "opt": opt,
        "seed": seed,
        "study": sha256(raw).hexdigest(),
        "source": {
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in map(
                Path, (__file__, screen.__file__, trial.__file__, direct.__file__)
            )
        },
        "device": ref["device"],
        "torch": ref["torch"],
        "setup": setup,
        "rows": rows,
        "checks": checks,
        "final": final,
        "history": {k: arms[k].history for k in ("long", "early")},
    }


if __name__ == "__main__":
    screen.main(run)
