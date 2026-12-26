"""Qualify the three tunable EDEN modules together in dense masked encoders."""

import argparse
import json
import os
import time
from contextlib import contextmanager
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch._inductor import config

import rtx
from rtx.experimental_eden_layers import EdenProjection, EdenSiTU

from . import confirm_dense_pack as study
from .check_deep_e128_restart import fingerprint
from .report_dense_eden_stack import reference_dir

train = study.dense
job = train.job
original_build = train.build
original_verify = train.verify
original_rows = job.split_rows
original_readout = train.common_readout
TRIALS = 32


def split_rows(name, width):
    if name.endswith(".mlp.gate_up_weight"):
        return width // 2
    return original_rows(name, width)


def readout(mx, nv, validation, native):
    def parameters():
        for name, tensor in nv.model.named_parameters():
            yield (
                name.replace(".mlp.gate_up_weight", ".mlp.gate_up_proj.weight").replace(
                    ".mlp.down_weight", ".mlp.down_proj.weight"
                ),
                tensor,
            )

    alias = SimpleNamespace(
        key=nv.key, model=SimpleNamespace(named_parameters=parameters)
    )
    return original_readout(mx, alias, validation, native)


def verify(arm, opt):
    if arm.key == "mx":
        return original_verify(arm, opt)
    assert arm.replay.graph is not None
    assert not arm.opt.banks and arm.opt.step.item() == arm.cursor == arm.replay.count
    cfg = arm.model.config
    assert len(arm.opt.embedded) == (4 * cfg.num_layers if opt == "muon" else 0)
    assert arm.model.lm_head.weight is arm.model.embed_tokens.weight
    parts = {id(p): rows for p, _, _, rows in arm.opt.embedded}
    for block in arm.model.layers:
        att = block.self_attn
        assert not att.causal and att.qk_norm.eps == 1e-6
        assert att.rope.cos.dtype == att.rope.sin.dtype == torch.float32
        assert att.forward.__func__ is train.situ_h128_front._attention
        if opt == "muon":
            assert parts[id(att.qkv_proj.weight)] == 64
            assert parts[id(att.out_proj.weight)] == cfg.hidden_size
            assert parts[id(block.mlp.gate_up_weight)] == cfg.intermediate_size
            assert parts[id(block.mlp.down_weight)] == cfg.hidden_size


def layers(model):
    for block in model.layers:
        yield "qkv", block.self_attn.qkv_proj
        yield "out", block.self_attn.out_proj
        yield "situ", block.mlp


def build(a, key):
    model = original_build(a, key)
    if key == "mx":
        return model
    before = list(map(id, model.parameters()))
    for block in model.layers:
        att = block.self_attn
        for attr in ("qkv_proj", "out_proj"):
            layer = getattr(att, attr)
            setattr(
                att,
                attr,
                EdenProjection(
                    layer.weight,
                    gradient_policy="direct",
                    pipeline_search=model.config.hidden_size == 512,
                    prepack=False if model.config.hidden_size == 512 else None,
                ),
            )
        block.mlp = EdenSiTU(block.mlp.gate_up_proj.weight, block.mlp.down_proj.weight)
        block.mlp.dense_only = True
    assert list(map(id, model.parameters())) == before
    return model


def tune(model, cache):
    policy = rtx.AutotunePolicy.preset("thorough", max_trials=TRIALS, max_seconds=180)
    gen = torch.Generator("cuda").manual_seed(776)
    x = torch.randn(
        16,
        512,
        model.config.hidden_size,
        dtype=torch.bfloat16,
        device="cuda",
        generator=gen,
    )
    rng = torch.cuda.get_rng_state()
    weights = job.digest(model.parameters())
    report = []
    configs = {}
    for key, mod in layers(model):
        start = time.monotonic()
        mod.autotune_(x, tuning_policy=policy, output_dir=cache / key)
        result = mod.tuning_result(x)
        elapsed = time.monotonic() - start
        cfg = asdict(result.config)
        if key in configs:
            assert configs[key] == cfg and result.evaluated_trials == 0
        else:
            configs[key] = cfg
            print(key, result.evaluated_trials, cfg, flush=True)
        report.append(
            {
                "key": key,
                "seconds": elapsed,
                "trials": result.evaluated_trials,
                "plan": cfg,
            }
        )
        if key != "situ" and model.config.hidden_size == 1024:
            report[-1]["phases"] = result.tuning_evidence
    assert (
        torch.equal(rng, torch.cuda.get_rng_state())
        and job.digest(model.parameters()) == weights
    )
    return report


@contextmanager
def harness(width):
    rewrite = study.DenseScaleRounding(projection_zero_safe=width == 512)
    with (
        config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False),
        patch.object(job, "split_rows", split_rows),
        patch.object(train, "common_readout", readout),
        patch.object(train, "verify", verify),
    ):
        yield rewrite


def mark(arm):
    return {
        "history": arm.history[-8:],
        "cursor": arm.cursor,
        "state": fingerprint((j, t) for j, t in enumerate(arm.opt.state())),
        "rng": fingerprint([("cuda", arm.rng)]),
    }


def save(arm, path):
    verify(arm, arm.study_opt)
    checkpoint = {
        "model": arm.model.state_dict(),
        "optimizer": [t.detach() for t in arm.opt.state()],
        "history": arm.history,
        "rng": arm.rng,
        "cursor": arm.cursor,
    }
    with path.open("xb") as f:
        torch.save(checkpoint, f)
    result = [mark(arm)]
    arm.history = arm.history.copy()
    arm.ids = torch.cat([arm.ids[: arm.cursor], arm.ids[:8]])
    arm.advance(8)
    result.append(mark(arm))
    return result


def run(opt, root, width):
    archive = reference_dir(width, opt)
    reference = archive / f"{opt}741.json"
    ref = json.loads(reference.read_bytes())
    assert ref["device"] == str(torch.cuda.get_device_properties(0).uuid)
    assert ref["torch"] == str(torch.__version__)
    root.mkdir(exist_ok=True, parents=True)
    if any((root / name).exists() for name in ("state.pt", "train.json")):
        raise FileExistsError(root)
    plans = root / "plans.json"
    plans.write_bytes((archive / "plans.json").read_bytes())
    assert sha256(plans.read_bytes()).hexdigest() == ref["screen"]
    tuning = []
    saved = []

    def factory(a, key):
        model = build(a, key)
        if key == "publish":
            tuning.extend(tune(model, root / "training"))
        return model

    def check(arm, mode):
        verify(arm, mode)
        if arm.key == "publish" and arm.cursor == 1500:
            saved.append(arm)

    with (
        harness(width) as rule,
        patch.object(train, "build", factory),
        patch.object(train, "verify", check),
    ):
        result = train.run(opt, 741, plans, 93, None, group_dense_muon=opt == "muon")
        (arm,) = saved
        arm.study_opt = opt
        marks = save(arm, root / "state.pt")
    for k in (
        "opt",
        "seed",
        "device",
        "torch",
        "recipe",
        "params",
        "data",
        "task",
        "validation",
        "init",
        "orders",
        "screen",
    ):
        assert result[k] == ref[k], k
    assert result["history"]["A"] == ref["history"]["A"]
    result.update(
        tuning=tuning,
        marks=marks,
        counts=dict(rule.counts),
        pid=os.getpid(),
        reference=sha256(reference.read_bytes()).hexdigest(),
        matched=result["history"]["B"] == ref["history"]["B"],
    )
    print("matched", result["matched"], "pass", result["counts"], flush=True)
    with (root / "train.json").open("x") as f:
        json.dump(result, f, allow_nan=False)


def main(fn=run):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=train.OPTS)
    p.add_argument("root", type=Path)
    p.add_argument("--width", type=int, choices=train.SHAPES, default=512)
    args = p.parse_args()
    study.load(
        name="rtx_e32_capture",
        sources=[str(Path(__file__).with_name("situ_e32_capture.cpp"))],
        with_cuda=True,
        is_python_module=False,
    )
    job.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        fn(args.opt, args.root, args.width)


if __name__ == "__main__":
    main()
