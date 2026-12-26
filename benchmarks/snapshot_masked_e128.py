"""Verify and materialize the E128 masked encoder's packed training weights."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import torch

from . import train_masked_e128 as train
from .e32_masked import score
from .report_masked_e128 import ROOT, verify
from .situ_h128_front import install

job = train.job


def inputs(board, seed):
    opt = train.OPTS[board]
    raw = (ROOT / f"{opt}{seed}.json").read_bytes()
    ref = json.loads(raw)
    verify(ref, opt, seed)
    assert ref["device"] == str(torch.cuda.get_device_properties(0).uuid)
    assert ref["torch"] == str(torch.__version__)
    args = train.configure(opt, seed, ref["repeats"])
    ids, task = train.batches(train.audit.TOKENS, args)
    assert task == ref["task"]
    assert job.digest(ids[: args.steps].split(64)) == ref["data"]
    assert job.digest([ids[args.steps :]]) == ref["validation"]
    meta = {
        k: ref[k]
        for k in (
            "init",
            "params",
            "steps",
            "seed",
            "torch",
            "opt",
            "device",
            "recipe",
            "data",
            "validation",
        )
    }
    meta.update(
        log_sha256=sha256(raw).hexdigest(),
        native=ref["start_scores"]["B"],
        endpoints=[
            (r["step"], r["native"], r.get("common"))
            for r in ref["rows"]
            if r["arm"] == "B"
        ],
    )
    return args, ids, ref, meta


def snapshot(board, seed, path):
    if path.exists():
        raise FileExistsError(path)
    a, ids, ref, meta = inputs(board, seed)
    held = ids[a.steps :]
    with train.packed.test.setup(a.opt):
        arm = train.packed.create(a, ids, "grouped")
        train.verify_model(arm, True)
        assert arm.init == ref["init"]
        train.audit.check(arm)
        assert train.audit.measure(arm.fn, held) == meta["native"]
        for step, native, _ in meta["endpoints"]:
            arm.advance(a.repeats)
            train.audit.check(arm)
            assert arm.cursor == step and arm.history == ref["history"]["B"][:step], (
                step
            )
            assert train.audit.measure(arm.fn, held) == native, step
            if (step - 12) % 372 == 0:
                print("verified", a.opt, step, native, flush=True)
        # The routed leaves in arm.model have only scalar storage. Use their
        # optimizer masters in the same BF16 conversion as the common readout.
        target = job.build(a, "mx")
        assert job.digest(target.parameters()) == ref["init"]
        train.packed.previous.copy_model(arm, target)
        fn = job.objective(target, score)
        common = train.audit.measure(fn, held)
        assert common == meta["endpoints"][-1][2], common
        state = {k: v.detach().cpu() for k, v in target.state_dict().items()}
    meta["weights"] = job.digest(state.values())
    with path.open("xb") as f:
        torch.save({"state": state, "meta": meta}, f)
    print("saved", meta["weights"], flush=True)


def restore(board, seed, path):
    a, ids, _, meta = inputs(board, seed)
    blob = torch.load(path, map_location="cpu", weights_only=True)
    meta["weights"] = job.digest(blob["state"].values())
    assert blob["meta"] == meta
    model = train.packed.test.old.build(a, "mx")
    assert job.digest(model.parameters()) == meta["init"]
    model.load_state_dict(blob["state"], strict=True)
    assert job.digest(model.state_dict().values()) == meta["weights"]
    assert model.lm_head.weight is model.embed_tokens.weight
    # Replace the training-only packed QKV producer while preserving SDPA.
    install(model, "paired")
    for layer in model.layers:
        att, bank = layer.self_attn, layer.mlp
        assert not att.causal and att.qk_norm.eps == 1e-6
        assert att.rope.cos.dtype == att.rope.sin.dtype == torch.float32
        assert (
            bank.router.config.qb_backend == "native_warp_fused"
            and bank.router.config.packed_row_backend == "warp"
        )
        assert (
            bank.router.affinity_precision == "bf16_fp32"
            and bank.sinkhorn_length == 512
        )
        assert bank.down.shape == (128, 768, 128) and bank.router.top_k == 4
    return model.eval(), ids[a.steps :].clone(), json.loads(json.dumps(meta))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    p.add_argument("seed", type=int, choices=train.SEEDS)
    p.add_argument("path", type=Path)
    args = p.parse_args()
    train.control.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        snapshot(args.board, args.seed, args.path)
        _, held, meta = restore(args.board, args.seed, args.path)
        print("restored", meta["weights"], tuple(held.shape))
