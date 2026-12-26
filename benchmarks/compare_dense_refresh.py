"""Bidirectional training. Keep the optimizer and schedules independently testable."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.cpp_extension import load

from . import compare_masked_updates as timing
from . import train_masked_dense as dense
from .report_masked_dense import ROOT, SHAPES, TOKENS


def keys(opt):
    tags = ["mx", "nv"]
    if opt == "muon":
        tags += ["mx_batch", "nv_batch"]
    return tags + ["mx_tuned", "nv_tuned"]


def run(opt, screen):
    raw = screen.read_bytes()
    selected = json.loads(raw)
    d = selected["width"]
    old = ROOT / f"d{d}"
    default = json.loads((old / "plans.json").read_bytes())
    archive = json.loads((old / f"{opt}741.json").read_bytes())
    assert selected["torch"] == archive["torch"] == str(torch.__version__)
    assert selected["tokens"] == default["tokens"] == TOKENS
    assert archive["device"] == str(torch.cuda.get_device_properties(0).uuid)
    assert all(selected[role]["hot_trials"] == 0 for role in ("out", "qkv", "situ"))
    a = SimpleNamespace(
        seed=741,
        batch=TOKENS // 512,
        seq=512,
        steps=12 + 16 * timing.REPEATS,
        masked_bytes=True,
        inline_phases=True,
        opt=opt,
    )
    ids, task = dense.batches(dense.DATA, a)
    held = ids[a.steps :]
    assert dense.job.digest([held]) == archive["validation"]
    assert task["validation_bytes"] == archive["task"]["validation_bytes"]

    def make(tag):
        batch = opt == "muon" and "_" in tag
        a.group_dense_muon = batch
        a.plans = selected if tag.endswith("_tuned") else default
        arm = dense.DecoderArm(
            a,
            "mx" if tag.startswith("mx") else "publish",
            ids,
            model_factory=dense.build,
        )
        assert arm.init == archive["init"]
        assert (arm.opt.dense_plan is not None) == batch
        if batch:
            assert set(arm.opt.dense_rates) == {d, SHAPES[d][0]}
        dense.verify(arm, opt)
        return arm

    def check(arms):
        scores = {}
        for tag, arm in arms.items():
            dense.verify(arm, opt)
            if not tag.endswith("_tuned"):
                expected = archive["history"]["A" if tag.startswith("mx") else "B"]
                assert arm.history == expected[: arm.cursor], (tag, arm.cursor)
            scores[tag] = arm.check(held)
            assert torch.isfinite(torch.tensor(scores[tag])).all()
            if arm.cursor == a.steps:
                assert all(torch.isfinite(t).all() for t in arm.opt.state())
        for base in ("mx", "nv"):
            original = arms[base]
            assert torch.equal(original.rng, arms[base + "_tuned"].rng)
            if opt == "muon":
                batched = arms[base + "_batch"]
                assert scores[base] == scores[base + "_batch"]
                assert torch.equal(original.rng, batched.rng)
                dense.job.equal(original.opt.state(), batched.opt.state())
        return scores

    doc = timing.interleave(keys(opt), opt == "adamw", make, check)
    doc.update(
        width=d,
        opt=opt,
        device=archive["device"],
        torch=str(torch.__version__),
        task=task,
        training=dense.job.digest(ids[: a.steps].split(64)),
        validation=archive["validation"],
        init=archive["init"],
        screen=sha256(raw).hexdigest(),
        old_screen=archive["screen"],
        sources={
            str(p): sha256(p.read_bytes()).hexdigest()
            for p in map(
                Path,
                [
                    "benchmarks/compare_dense_refresh.py",
                    "benchmarks/train_masked_dense.py",
                    "benchmarks/compare_situ_published_model.py",
                    "benchmarks/situ_dense_muon.py",
                ],
            )
        },
    )
    return doc


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=("adamw", "muon"))
    p.add_argument("screen", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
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
        data = run(a.opt, a.screen)
    a.out.write_text(json.dumps(data, allow_nan=False) + "\n")
