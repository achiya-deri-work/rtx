"""Isolate local dW corrections on the same Muon D512 NVFP4 trajectories."""

import argparse
import gc
import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.utils.cpp_extension import load

from . import masked_precision_gradients as split
from . import report_masked_precision_gradients as audit
from .eden_gradient_split import _Fork, _Value

train = split.train
GROUPS = (("v", "o"), ("qk", "situ"))


class Rows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w, part):
        ctx.part = part
        return w.view_as(w), w.view_as(w)

    @staticmethod
    def backward(ctx, nv, mx):
        if ctx.part == "all":
            return mx, None
        if ctx.part == "nn":
            return nv, None
        first, last = (nv, mx) if ctx.part == "v" else (mx, nv)
        start = nv.shape[0] * 2 // 3
        return torch.cat((first[:start], last[start:]), 0), None


class QKV(split.Linear):
    def forward(self, x):
        xn, xm = _Fork.apply(x.contiguous(), False)
        wn, wm = Rows.apply(self.weight, self.part)
        nv = train.direct_projection(xn, wn, **self.nv)
        mx = split.phase.mxfp8_linear(
            xm, wm, autotune=False, dynamic_config=self.f, backward_config=self.b
        )
        return _Value.apply(nv, mx)


def build(a, key):
    assert key == "publish" and a.grad in ("nn", "all", "v", "o", "qk", "situ")
    model = train.build(a, "mx")
    for layer in model.layers:
        att = layer.self_attn
        qkv = QKV(att.qkv_proj, a.plans["qkv"]["nv"], False, True)
        qkv.part = a.grad if a.grad in ("v", "qk", "all") else "nn"
        att.qkv_proj = qkv
        o = split.Linear(att.out_proj, a.plans["out"]["nv"], False, True)
        o.use_x, o.use_w = False, a.grad in ("o", "all")
        att.out_proj = o
        mlp = split.SiTU(layer.mlp, a.plans["situ"]["nv"], False, True)
        mlp.use_x, mlp.use_w = False, a.grad in ("situ", "all")
        layer.mlp = mlp
    return model


def run(seed, group, out):
    runs = split.audit.load_pair(split.audit.DEFAULT, "muon", seed)
    target = runs["nn"][1]
    assert target["torch"] == str(torch.__version__)
    a = SimpleNamespace(
        opt="muon",
        seed=seed,
        batch=16,
        seq=512,
        steps=1500,
        masked_bytes=True,
        inline_phases=True,
        plans=json.loads((split.phase.ROOT / "d512" / "plans.json").read_bytes()),
        group_dense_muon=True,
    )
    ids, _ = train.batches(train.DATA, a)
    extra, window = split.phase.tail.additional_holdout(a)
    assert (
        window == target["extra"]
        and train.job.digest([ids[a.steps :]]) == target["validation"]
    )
    assert train.job.digest(ids[: a.steps].split(64)) == target["data"]
    mx = train.DecoderArm(a, "mx", ids, model_factory=train.build)
    assert mx.history == runs["mm"][1]["history"]["A"][:12]
    for key in ("nn", *(("all",) if seed == 741 else ()), *GROUPS[group]):
        a.grad = key
        path = out / f"g{group}_{seed}_{key}.json"
        if path.exists():
            raise FileExistsError(path)
        with patch.object(split, "build", build):
            result = split.trial(a, ids, extra, window, mx, runs)
        result["device"] = str(torch.cuda.get_device_properties(0).uuid)
        result["role_source"] = sha256(Path(__file__).read_bytes()).hexdigest()
        if key == "all":
            prior = audit.load_pair(audit.DEFAULT, "muon", seed)["nm"]
            for k in ("history", "records", "additional", "rng"):
                assert result[k] == prior[k], k
        with path.open("x") as f:
            json.dump(result, f, allow_nan=False)
        print("saved", path, result["additional"], flush=True)
        gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", type=int, choices=(0, 1))
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--seeds", nargs="+", type=int, choices=train.SEEDS, default=train.SEEDS
    )
    args = parser.parse_args()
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
            run(seed, args.group, args.out)
            gc.collect()
