"""Cross the forward value and local gradient rule at each dense encoder sublayer."""

import argparse
import gc
import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.utils.cpp_extension import load

from rtx.fp8 import mxfp8_linear

from . import masked_precision_tail as tail
from . import train_masked_dense as train
from .report_masked_dense import ROOT, verify


class Value(torch.autograd.Function):
    """Preserve every output bit, sending the upstream gradient to just one path."""

    @staticmethod
    def forward(ctx, output, surrogate):
        return output.view_as(output)

    @staticmethod
    def backward(ctx, dy):
        return None, dy


class Linear(nn.Module):
    def __init__(self, mx, nv, mx_forward, cross):
        super().__init__()
        self.weight, self.f, self.b = mx.weight, mx.f, mx.b
        self.nv, self.mx_forward, self.cross = nv, mx_forward, cross

    def product(self, x, mx):
        if mx:
            return mxfp8_linear(
                x,
                self.weight,
                autotune=False,
                dynamic_config=self.f,
                backward_config=self.b,
            )
        return train.direct_projection(x, self.weight, **self.nv)

    def forward(self, x):
        x = x.contiguous()
        output = self.product(x, self.mx_forward)
        derivative = self.product(x, not self.mx_forward) if self.cross else output
        return Value.apply(output.detach(), derivative)


class SiTU(nn.Module):
    dense_only = True

    def __init__(self, mx, nv, mx_forward, cross):
        super().__init__()
        self.gate_up_proj, self.down_proj = mx.gate_up_proj, mx.down_proj
        self.nv, self.mx = train.SiTUSchedule(**nv), mx.plan
        self.mx_forward, self.cross = mx_forward, cross

    def product(self, x, mx):
        g, w = self.gate_up_proj.weight, self.down_proj.weight
        if mx:
            return train.saved_situ(x.flatten(0, 1), g, w, **self.mx).view_as(x)
        return train.situ_eden(x, g, w, schedule=self.nv, rotation_size=16)

    def forward(self, x):
        output = self.product(x, self.mx_forward)
        derivative = self.product(x, not self.mx_forward) if self.cross else output
        return Value.apply(output.detach(), derivative)


def build(a, key):
    model = train.build(a, "mx")
    for layer in model.layers:
        att = layer.self_attn
        for role in ("out", "qkv"):
            name = role + "_proj"
            setattr(
                att,
                name,
                Linear(getattr(att, name), a.plans[role]["nv"], key == "mx", a.cross),
            )
        layer.mlp = SiTU(layer.mlp, a.plans["situ"]["nv"], key == "mx", a.cross)
    return model


def run(opt, seed, cross):
    folder = ROOT / "d512"
    plans = (folder / "plans.json").read_bytes()
    raw = (folder / f"{opt}{seed}.json").read_bytes()
    ref = json.loads(raw)
    prior = json.loads((ROOT / "precision_tail" / f"d512{opt}{seed}.json").read_bytes())
    verify(ref, opt, seed, width=512, screen=sha256(plans).hexdigest())
    assert ref["torch"] == str(torch.__version__)
    assert ref["device"] == str(torch.cuda.get_device_properties(0).uuid)
    assert prior["archive"] == sha256(raw).hexdigest()
    a = SimpleNamespace(
        opt=opt,
        seed=seed,
        batch=16,
        seq=512,
        steps=1500,
        masked_bytes=True,
        inline_phases=True,
        plans=json.loads(plans),
        group_dense_muon=opt == "muon",
        cross=cross,
    )
    ids, task = train.batches(train.DATA, a)
    held = ids[a.steps :]
    extra, window = tail.additional_holdout(a)
    assert window == prior["extra"]
    assert task == ref["task"] and train.job.digest([held]) == ref["validation"]
    assert train.job.digest(ids[: a.steps].split(64)) == ref["data"]
    arms = {
        k: train.DecoderArm(a, tail.ROLES[k], ids, model_factory=build)
        for k in ref["setup"]
    }
    assert tail.names(arms["A"]) == tail.names(arms["B"])
    for k, arm in arms.items():
        assert (
            arm.init == ref["init"] and arm.history[0][:2] == ref["history"][k][0][:2]
        )
        train.verify(arm, opt)
    records = []
    for step in range(12, 1501, 93):
        checks = {}
        for k, arm in arms.items():
            if step > 12:
                arm.advance(93)
            checks[k] = arm.check(held)
            assert torch.equal(arm.rng, torch.cuda.get_rng_state())
            if not cross:
                assert arm.history == ref["history"][k][:step], (opt, seed, k, step)
                expected = (
                    ref["start_scores"][k]
                    if step == 12
                    else next(
                        r["native"]
                        for r in ref["rows"]
                        if r["arm"] == k and r["step"] == step
                    )
                )
                assert checks[k] == expected
        common = train.common_readout(arms["A"], arms["B"], held, {"mx": checks["A"]})[
            "publish"
        ]
        assert arms["B"].check(held) == checks["B"]
        records.append({"step": step, "native": checks, "common": common})
        if step == 12 or step % 372 == 12:
            print(
                "checked",
                opt,
                seed,
                "cross" if cross else "control",
                step,
                checks,
                flush=True,
            )
    scores = tail.end_scores(arms, held, extra)
    if not cross:
        assert scores == prior["final"]
    rng = {k: sha256(arm.rng.numpy()).hexdigest() for k, arm in arms.items()}
    for k in arms:
        source = ("B" if k == "A" else "A") if cross else k
        assert rng[k] == prior["tails"]["12"][source]["rng"], (k, source, rng)
    return {
        "opt": opt,
        "seed": seed,
        "cross": cross,
        "init": ref["init"],
        "archive": prior["archive"],
        "source": sha256(Path(__file__).read_bytes()).hexdigest(),
        "data": ref["data"],
        "validation": ref["validation"],
        "extra": window,
        "device": ref["device"],
        "torch": ref["torch"],
        "group_dense_muon": a.group_dense_muon,
        "rng": rng,
        "records": records,
        "final": scores,
        "history": {k: arm.history for k, arm in arms.items()},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=train.OPTS)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--seeds", nargs="+", type=int, choices=train.SEEDS, default=train.SEEDS
    )
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    load(
        name="rtx_e32_capture",
        sources=[str(Path(__file__).with_name("situ_e32_capture.cpp"))],
        with_cuda=True,
        is_python_module=False,
    )
    train.job.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        for seed in args.seeds:
            for cross in (False, True):
                path = (
                    args.out
                    / f"{args.opt}{seed}_{'cross' if cross else 'control'}.json"
                )
                if path.exists():
                    raise FileExistsError(path)
                result = run(args.opt, seed, cross)
                with path.open("x") as f:
                    json.dump(result, f, allow_nan=False)
                print("saved", path, flush=True)
                gc.collect()
