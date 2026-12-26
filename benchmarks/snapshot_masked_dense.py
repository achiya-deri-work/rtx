"""Restore the trained dense encoder and verify its original masked scores."""

import json
from dataclasses import asdict
from hashlib import sha256
from types import SimpleNamespace

import torch

from . import train_masked_dense as train
from .e32_masked import score
from .report_masked_dense import ROOT, verify


def stack_state(state, record):
    """Map the two EdenSiTU parameter names to the plain model for inference."""
    if state["cursor"] != record["steps"] or state["history"] != record["history"]["B"]:
        raise ValueError("Checkpoint does not match the archived training trajectory")
    weights = state["model"].copy()
    for i in range(record["recipe"]["depth"]):
        for role in ("gate_up", "down"):
            name = f"layers.{i}.mlp.{role}"
            if name + "_proj.weight" in weights:
                raise ValueError("Ambiguous SiTU checkpoint keys")
            weights[name + "_proj.weight"] = weights.pop(name + "_weight")
    return weights


def restore(width, seed, checkpoint, *, stack_opt=None):
    root = ROOT / f"d{width}"
    opt = stack_opt or "adamw"
    raw = (root / f"{opt}{seed}.json").read_bytes()
    record = json.loads(raw)
    plans = (root / "plans.json").read_bytes()
    verify(record, opt, seed, width=width, screen=sha256(plans).hexdigest())
    assert record["torch"] == str(torch.__version__)
    a = SimpleNamespace(
        seed=seed, batch=16, seq=512, steps=1500, plans=json.loads(plans)
    )
    data, task = train.batches(train.DATA, a)
    held = data[a.steps :].clone()
    assert train.job.digest([held]) == record["validation"] and task == record["task"]
    del data
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if stack_opt:
        state = stack_state(state, record)
    model = train.build(a, "publish")
    assert train.job.digest(model.parameters()) == record["init"]
    model.load_state_dict(state, strict=True)
    weights = train.job.digest(model.state_dict().values())
    assert weights == train.job.digest(state[k] for k in model.state_dict())
    assert model.embed_tokens.weight is model.lm_head.weight
    # Validate in the same compiled training mode before changing any modules.
    with torch.enable_grad():
        fn = train.job.objective(model, score)
        vals = [torch.stack(fn(batch)).detach() for batch in held]
        native = torch.stack(vals).mean(0).tolist()
    expected = next(
        r["native"] for r in record["rows"] if r["arm"] == "B" and r["step"] == 1500
    )
    assert native == expected, (native, expected)
    cfg = model.config
    plain = train.job.DecoderOnlyTransformer(cfg, device="cuda")
    plain.load_state_dict(state, strict=True)
    for layer in plain.layers:
        layer.self_attn.causal = False
        assert (
            layer.self_attn.qk_norm is not None
            and layer.self_attn.rope.cos.dtype == torch.float32
        )
    train.situ_h128_front.install(plain, "paired")
    train.masked_embedding.install(plain)
    assert train.job.digest(plain.state_dict().values()) == weights
    meta = {
        k: record[k]
        for k in (
            "recipe",
            "steps",
            "params",
            "seed",
            "torch",
            "validation",
            "init",
            "opt",
        )
    }
    meta.update(
        log_sha256=sha256(raw).hexdigest(),
        weights=weights,
        original=native,
        device=str(torch.cuda.get_device_properties(0).uuid),
    )
    return plain.eval(), held, meta


def evidence(net, mode, *, shapes):
    result = []
    for block in net.layers:
        attn = block.self_attn
        assert not attn.causal and attn.qk_norm.eps == 1e-6
        if mode == "bf16":
            continue
        modules = [block.mlp, attn.qkv_proj, attn.out_proj]
        assert all(not list(m.parameters()) for m in modules)
        plans = (
            [{n: asdict(p) for n, p in block.mlp.plans.items()}]
            if mode == "mx"
            else [
                {key[1]: asdict(p) for key, p in mod._plans.items()} for mod in modules
            ]
        )
        assert all(set(p) == {b * t for b, t in shapes} for p in plans)
        result.append(plans)
    return result
