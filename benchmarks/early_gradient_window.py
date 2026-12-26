"""Switch local D512 gradients on a fixed interval of a captured graph.

Both branches see identical inputs, weights and upstream gradients. Only
the NVFP4 output advances the forward pass. Keep masks on the device so
the same CUDA graph and random stream serve all interventions.
"""

import argparse
import gc
import json
from hashlib import sha256
from pathlib import Path

import torch
from torch._inductor import config
from torch.utils.cpp_extension import load

from . import masked_precision_directions as phase
from . import masked_situ_transfer as trial
from . import report_situ_transfer as audit
from .eden_gradient_split import _Value

train, tail = trial.train, phase.tail
FIELDS = ("qkv_dx", "out_dx", "situ_dx", "qk_dw", "v_dw", "out_dw", "gu_dw", "down_dw")
MASKS = {
    "native": (),
    "all": FIELDS,
    "dx": FIELDS[:3],
    "dw": FIELDS[3:],
    "attention": tuple(k for k in FIELDS if k not in ("situ_dx", "gu_dw", "down_dw")),
    "situ": ("situ_dx", "gu_dw", "down_dw"),
    **{k: (k,) for k in FIELDS},
}
STEPS = (64, 100, 150, 160)


class Fork(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, choice):
        ctx.save_for_backward(choice)
        return x.view_as(x), x.view_as(x)

    @staticmethod
    def backward(ctx, nv, mx):
        (choice,) = ctx.saved_tensors
        return torch.where(choice, mx, nv), None


def qkv_rows(bits, width):
    return torch.cat((bits[3].expand(width * 2), bits[4].expand(width))).view(-1, 1)


class Linear(phase.Linear):
    def forward(self, x):
        xn, xm = Fork.apply(x.contiguous(), self.bits[0 if self.qkv else 1])
        mask = qkv_rows(self.bits, self.weight.shape[1]) if self.qkv else self.bits[5]
        wn, wm = Fork.apply(self.weight, mask)
        nv = train.direct_projection(xn, wn, **self.nv)
        mx = phase.mxfp8_linear(
            xm, wm, autotune=False, dynamic_config=self.f, backward_config=self.b
        )
        return _Value.apply(nv, mx)


class SiTU(phase.SiTU):
    def forward(self, x):
        xn, xm = Fork.apply(x, self.bits[2])
        gn, gm = Fork.apply(self.gate_up_proj.weight, self.bits[6])
        dn, dm = Fork.apply(self.down_proj.weight, self.bits[7])
        nv = train.situ_eden(xn, gn, dn, schedule=self.nv, rotation_size=16)
        mx = train.saved_situ(xm.flatten(0, 1), gm, dm, **self.mx).view_as(x)
        return _Value.apply(nv, mx)


def build(a, key):
    assert key == "publish"
    model = train.build(a, "mx")
    for layer in model.layers:
        att = layer.self_attn
        for role in ("qkv", "out"):
            name = role + "_proj"
            linear = Linear(getattr(att, name), a.plans[role]["nv"], False, True)
            linear.bits = a.bits
            linear.qkv = role == "qkv"
            setattr(att, name, linear)
        layer.mlp = SiTU(layer.mlp, a.plans["situ"]["nv"], False, True)
        layer.mlp.bits = a.bits
    return model


def prepare(opt, seed):
    raw = (audit.ROOT / f"{opt}{seed}.json").read_bytes()
    ref = json.loads(raw)
    audit.check(ref, opt, seed)
    assert ref["device"] == str(torch.cuda.get_device_properties(0).uuid)
    assert ref["torch"] == str(torch.__version__)
    a = trial.study.tokens.source.config(opt, seed)
    plan = trial.packed.plan_bytes(512, opt, overlap=True)
    assert sha256(plan).hexdigest() == ref["plans"]
    a.plans = json.loads(plan)
    a.bits = torch.zeros(len(FIELDS), dtype=torch.bool, device="cuda")
    ids, task = train.batches(train.DATA, a)
    assert (
        task == ref["task"]
        and train.job.digest(ids[: a.steps].split(64)) == ref["data"]
    )
    assert train.job.digest([ids[a.steps :]]) == ref["validation"]
    torch.compiler.reset()
    rules = trial.packed.DenseScaleRounding(projection_zero_safe=True)
    with config.patch(post_grad_custom_pre_pass=rules, fx_graph_cache=False):
        arm = train.DecoderArm(a, "publish", ids, model_factory=build)
    assert arm.replay.graph is not None
    assert dict(rules.counts) == ref["counts"]["s16"]["round"], rules.counts
    assert arm.init == ref["init"] and arm.history == ref["history"]["s16"][:12]
    assert arm.check(ids[a.steps :]) == ref["checks"][0]["scores"]["s16"]
    return a, arm, ref, sha256(raw).hexdigest()


def save(arm):
    return (
        [p.detach().clone() for p in arm.opt.state()],
        arm.rng.clone(),
        arm.history.copy(),
    )


def restore(arm, snapshot):
    state, rng, history = snapshot
    tail.copy_state(arm, state)
    arm.rng = rng.clone()
    arm.history = history.copy()
    arm.replay.count = arm.cursor = len(history)


def set_mask(bits, key):
    bits.copy_(torch.tensor([k in MASKS[key] for k in FIELDS], device=bits.device))


def run(opt, seed):
    a, arm, ref, archive = prepare(opt, seed)
    original = save(arm)
    held = arm.ids[a.steps :]
    results = {}
    for name in MASKS:
        restore(arm, original)
        set_mask(a.bits, name)
        checks = []
        for step in STEPS:
            arm.advance(step - arm.cursor)
            train.verify(arm, opt)
            checks.append(arm.check(held))
        if name == "native":
            assert arm.history == ref["history"]["s16"][: arm.cursor]
        assert arm.history[12][:2] == ref["history"]["s16"][12][:2]
        assert torch.isfinite(torch.tensor(arm.history)).all()
        assert torch.stack([t.isfinite().all() for t in arm.opt.state()]).all()
        results[name] = {
            "history": arm.history[12:],
            "scores": checks,
            "rng": sha256(arm.rng.numpy()).hexdigest(),
        }
        print(opt, seed, name, [round(v[0], 5) for v in checks], flush=True)
    assert len({r["rng"] for r in results.values()}) == 1
    restore(arm, original)
    set_mask(a.bits, "native")
    arm.advance(148)
    assert arm.history == ref["history"]["s16"][:160]
    return {
        "source": {
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in map(
                Path,
                (
                    __file__,
                    trial.__file__,
                    phase.__file__,
                    _Value.forward.__code__.co_filename,
                ),
            )
        },
        "archive": archive,
        "seed": seed,
        "opt": opt,
        "masks": MASKS,
        "steps": STEPS,
        "results": results,
        "device": ref["device"],
        "torch": ref["torch"],
    }


def main(fn=run):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=trial.LOCKED)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--seeds", type=int, nargs="+", choices=trial.SEEDS, default=trial.SEEDS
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
            target = args.out / f"{args.opt}{seed}.json"
            if target.exists():
                raise FileExistsError(target)
            result = fn(args.opt, seed)
            with target.open("x") as f:
                json.dump(result, f, allow_nan=False)
            gc.collect()


if __name__ == "__main__":
    main()
