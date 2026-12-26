"""Select dX and dW precision independently within the D512 NVFP4 model."""

import argparse
import gc
import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.cpp_extension import load

from . import masked_precision_directions as phase
from . import report_masked_precision_directions as audit
from .eden_gradient_split import split_vjp

train = phase.train
GRADS = ("nn", "mm", "mn", "nm")  # Input first, then weights.


class Linear(phase.Linear):
    def forward(self, x):
        def nv(x, w):
            return train.direct_projection(x, w, **self.nv)

        def mx(x, w):
            return phase.mxfp8_linear(
                x, w, autotune=False, dynamic_config=self.f, backward_config=self.b
            )

        return split_vjp(nv, mx, (x.contiguous(), self.weight), self.use_x, self.use_w)


class SiTU(phase.SiTU):
    def forward(self, x):
        def nv(x, g, w):
            return train.situ_eden(x, g, w, schedule=self.nv, rotation_size=16)

        def mx(x, g, w):
            return train.saved_situ(x.flatten(0, 1), g, w, **self.mx).view_as(x)

        return split_vjp(
            nv,
            mx,
            (x, self.gate_up_proj.weight, self.down_proj.weight),
            self.use_x,
            self.use_w,
        )


def build(a, key):
    assert key == "publish" and a.grad in GRADS
    model = train.build(a, "mx")
    for layer in model.layers:
        att = layer.self_attn
        for role in ("out", "qkv"):
            name = role + "_proj"
            proj = Linear(getattr(att, name), a.plans[role]["nv"], False, True)
            proj.use_x, proj.use_w = a.grad[0] == "m", a.grad[1] == "m"
            setattr(att, name, proj)
        layer.mlp = SiTU(layer.mlp, a.plans["situ"]["nv"], False, True)
        layer.mlp.use_x, layer.mlp.use_w = proj.use_x, proj.use_w
    return model


def trial(a, ids, extra, window, mx, runs):
    key = a.grad
    control = key in ("nn", "mm")
    target = runs["nm" if key == "mm" else "nn"][1]
    arm = train.DecoderArm(a, "publish", ids, model_factory=build)
    assert phase.tail.names(arm) == phase.tail.names(mx)
    assert arm.init == target["init"]
    assert arm.history[0][:2] == target["history"]["B"][0][:2]
    held = ids[a.steps :]
    checks = []

    def score(data):
        native = arm.check(data)
        assert torch.equal(arm.rng, torch.cuda.get_rng_state())
        common = train.common_readout(mx, arm, data, {"mx": mx.check(data)})["publish"]
        assert arm.check(data) == native
        return {"native": native, "common": common}

    for i, step in enumerate(audit.STEPS):
        if i:
            arm.advance(93)
        row = {"step": step, **score(held)}
        checks.append(row)
        if i % 4 == 0:
            print("grad", a.opt, a.seed, key, step, row["common"], flush=True)
        if control:
            assert arm.history == target["history"]["B"][:step], (key, step)
            assert row["native"] == target["records"][i]["native"]["B"]
            assert row["common"] == target["records"][i]["common"]
            if step == 105:
                break
    train.verify(arm, a.opt)
    assert torch.isfinite(torch.tensor(arm.history)).all()
    assert torch.stack([t.isfinite().all() for t in arm.opt.state()]).all()
    rng = sha256(arm.rng.numpy()).hexdigest()
    if not control:
        assert arm.cursor == 1500
        assert rng == runs["nn"][1]["rng"]["B"]
    return {
        "opt": a.opt,
        "seed": a.seed,
        "grad": key,
        "init": arm.init,
        "rng": rng,
        "archive": target["archive"],
        "data": target["data"],
        "validation": target["validation"],
        "device": target["device"],
        "torch": target["torch"],
        "extra": window,
        "records": checks,
        "history": arm.history,
        "additional": None if control else score(extra),
        "source": sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def run(opt, seed, out):
    runs = audit.load_pair(audit.DEFAULT, opt, seed)
    target = runs["nn"][1]
    assert target["device"] == str(torch.cuda.get_device_properties(0).uuid)
    assert target["torch"] == str(torch.__version__)
    a = SimpleNamespace(
        opt=opt,
        seed=seed,
        batch=16,
        seq=512,
        steps=1500,
        masked_bytes=True,
        inline_phases=True,
        plans=json.loads((phase.ROOT / "d512" / "plans.json").read_bytes()),
        group_dense_muon=opt == "muon",
    )
    ids, _ = train.batches(train.DATA, a)
    extra, window = phase.tail.additional_holdout(a)
    assert (
        window == target["extra"]
        and train.job.digest([ids[a.steps :]]) == target["validation"]
    )
    assert train.job.digest(ids[: a.steps].split(64)) == target["data"]
    mx = train.DecoderArm(a, "mx", ids, model_factory=train.build)
    assert mx.history == runs["mm"][1]["history"]["A"][:12]
    for key in GRADS:
        a.grad = key
        path = out / f"{opt}{seed}_{key}.json"
        if path.exists():
            raise FileExistsError(path)
        result = trial(a, ids, extra, window, mx, runs)
        with path.open("x") as f:
            json.dump(result, f, allow_nan=False)
        print("saved", path, result["additional"], flush=True)
        gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("opt", choices=train.OPTS)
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
            run(args.opt, seed, args.out)
            gc.collect()
