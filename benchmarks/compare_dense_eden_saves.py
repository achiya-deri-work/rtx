"""Test both projection save decisions independently in D1024 training."""

import json
from copy import deepcopy
from hashlib import sha256
from types import SimpleNamespace

import torch

from . import check_dense_eden_stack as test
from . import compare_masked_updates as timing
from .report_dense_eden_stack import ROOT, reference_dir, review

KEYS = ("archive", "neither", "qkv", "out", "both")


def schedules(doc):
    original = json.loads((reference_dir(1024, doc["opt"]) / "plans.json").read_bytes())
    tuned = deepcopy(original)
    for role, item in zip(("qkv", "out", "situ"), doc["tuning"][:3], strict=True):
        assert item["key"] == role
        tuned[role]["nv"] = item["plan"]
    policies = {"archive": original}
    for mode in KEYS[1:]:
        p = deepcopy(tuned)
        for role in ("qkv", "out"):
            p[role]["nv"]["prepack"] = mode in (role, "both")
        policies[mode] = p
    (selected,) = [key for key in KEYS[1:] if policies[key] == tuned]
    return policies, selected


def run(opt, root, width):
    assert width == 1024
    source = ROOT / "stack1024" / f"{opt}.json"
    bundle = json.loads(source.read_bytes())
    review(
        **bundle, reference=(reference_dir(width, opt) / f"{opt}741.json").read_bytes()
    )
    doc = bundle["train"]
    assert doc["device"] == str(torch.cuda.get_device_properties(0).uuid)
    assert doc["torch"] == str(torch.__version__)
    plans, selected = schedules(doc)
    a = SimpleNamespace(
        opt=opt,
        seed=741,
        batch=16,
        seq=512,
        steps=1500,
        inline_phases=True,
        masked_bytes=True,
        group_dense_muon=opt == "muon",
    )
    ids, task = test.train.batches(test.train.DATA, a)
    held = ids[a.steps :]
    assert task == doc["task"] and test.job.digest([held]) == doc["validation"]
    assert test.job.digest(ids[: a.steps].split(64)) == doc["data"]

    def create(key):
        torch.compiler.reset()
        a.plans = plans[key]
        with test.harness(width) as rule:
            arm = test.train.DecoderArm(
                a, "publish", ids, model_factory=test.original_build
            )
        assert arm.init == doc["init"] and dict(rule.counts) == doc["counts"]
        test.original_verify(arm, opt)
        for layer in arm.model.layers:
            assert layer.self_attn.qkv_proj.plan == plans[key]["qkv"]["nv"]
            assert layer.self_attn.out_proj.plan == plans[key]["out"]["nv"]
        return arm

    def validate(arms):
        base = arms["archive"]
        ref = base.check(held)
        assert torch.isfinite(torch.tensor(ref)).all()
        for arm in arms.values():
            test.original_verify(arm, opt)
            assert doc["history"]["B"][: arm.cursor] == arm.history
            if arm is not base:
                assert arm.check(held) == ref
                assert torch.equal(arm.rng, base.rng)
                test.job.equal(arm.opt.state(), base.opt.state())
        return ref

    result = timing.interleave(KEYS, opt == "muon", create, validate)
    result.update(
        device=doc["device"],
        opt=opt,
        torch=doc["torch"],
        chosen=selected,
        source=sha256(source.read_bytes()).hexdigest(),
        schedules={
            k: {role: plan[role]["nv"] for role in ("qkv", "out", "situ")}
            for k, plan in plans.items()
        },
    )
    with (root / "saves.json").open("x") as f:
        json.dump(result, f, allow_nan=False)


if __name__ == "__main__":
    test.main(run)
