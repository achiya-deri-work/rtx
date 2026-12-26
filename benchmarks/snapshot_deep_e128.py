"""Recover the 331M masked encoder through update 1500 and export BF16 masters."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import torch

from . import train_tuned_e128 as tuned
from .e32_masked import score
from .masked_precision_tail import additional_holdout
from .situ_h128_front import install

train = tuned.job
job = train.job


def inputs(board):
    opt = train.OPTS[board]
    a, ids, held, ref = tuned.load(opt)
    meta = {
        k: ref[k]
        for k in (
            "init",
            "steps",
            "seed",
            "params",
            "device",
            "opt",
            "torch",
            "recipe",
            "data",
            "validation",
            "equal_data",
        )
    }
    meta["log_sha256"] = sha256(
        (tuned.ROOT / "depth8" / f"{opt}742.json").read_bytes()
    ).hexdigest()
    return a, ids, held, ref, meta


def snapshot(board, folder, path):
    if path.exists():
        raise FileExistsError(path)
    a, ids, held, ref, meta = inputs(board)
    with train.packed.test.setup(a.opt):
        arm = tuned.arm(a, ids, folder, "grouped", [])
        tuned.validate(arm, ref, "B")
        for i in range(16):
            arm.advance(93)
            tuned.validate(arm, ref, "B")
            if i % 4 == 3:
                print(a.opt, arm.cursor, arm.history[-1], flush=True)
        assert arm.cursor == meta["steps"] == 1500
        end = next(r for r in ref["rows"] if r["step"] == 1500 and r["arm"] == "B")
        assert train.audit.measure(arm.fn, held) == end["native"]
        extra, description = additional_holdout(a)
        assert description == ref["extra"]
        assert train.audit.measure(arm.fn, extra) == meta["equal_data"]["nv"]
        print("both native evaluations verified", flush=True)
        target = tuned.search.build(a, "mx")
        assert job.digest(target.parameters()) == ref["init"]
        train.packed.previous.copy_model(arm, target)
        state = {k: v.detach().cpu() for k, v in target.named_parameters()}
        assert sum(v.numel() for v in state.values()) == meta["params"]
        meta["weights"] = job.digest(state.values())

    with path.open("xb") as f:
        torch.save({"meta": meta, "params": state}, f)
    print("saved", meta["weights"], flush=True)
    with train.packed.test.setup(a.opt):
        fn = job.objective(target, score)
        common = train.audit.measure(fn, held)
        assert common == end["common"], common
        common = train.audit.measure(fn, extra)
        assert common == meta["equal_data"]["nv_as_mx"], common
        print("both MX evaluations verified", flush=True)


def restore(board, path):
    a, _, held, ref, meta = inputs(board)
    blob = torch.load(path, map_location="cpu", weights_only=True)
    weights = blob["params"]
    meta["weights"] = job.digest(weights.values())
    assert meta == blob["meta"]
    with train.packed.test.setup(a.opt):
        model = tuned.search.build(a, "mx")
    assert job.digest(model.parameters()) == ref["init"]
    assert dict(model.named_parameters()).keys() == weights.keys()
    with torch.no_grad():
        for name, p in model.named_parameters():
            p.copy_(weights[name])
    assert job.digest(model.parameters()) == meta["weights"]
    assert model.lm_head.weight is model.embed_tokens.weight
    install(model, "paired")
    for layer in model.layers:
        att = layer.self_attn
        assert not att.causal and att.qk_norm.eps == 1e-6
        assert att.rope.cos.dtype == att.rope.sin.dtype == torch.float32
        assert layer.mlp.down.shape == (128, 768, 128)
    return model.eval(), held.clone(), json.loads(json.dumps(meta))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    train.control.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        snapshot(args.board, args.folder, args.out)
        _, held, meta = restore(args.board, args.out)
        print("restored", meta["weights"], tuple(held.shape))
