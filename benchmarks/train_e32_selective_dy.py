"""Matched whole-update measurements for selective dY in the bidirectional E32 encoder."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

from . import e32_selective_dy as pack
from . import masked_e32_nearest as base
from . import report_e32_projection_fit as archive

KEYS = pack.KEYS


def sources():
    return {
        p.name: sha256(p.read_bytes()).hexdigest()
        for p in map(
            Path,
            (
                __file__,
                pack.__file__,
                pack.situ_angle.__file__,
                base.__file__,
                base.timing.__file__,
                pack.direct.__file__,
                pack.dual.__file__,
            ),
        )
    }


def setup(board, seed):
    a, ids, ref, meta = base.archive.inputs(board, seed)
    a.ordered_embedding = True
    a.group_dense_muon = bool(board)
    plan = (base.archive.CONTROL.parent / "jointdw1.json").read_bytes()
    shared = json.loads(plan)["plans"]["nv"]
    a.tuning = dict(a.tuning, sharednv=dict(shared, adjoint_path="paired_evict"))
    return a, ids, ref, meta, sha256(plan).hexdigest()


def capture(a, ids, ref, key):
    if key == "mx":
        arm, counts = base.capture(a, key, ids, ref)
        assert not counts
        return arm, {}
    with pack.specialize(key) as calls:
        arm, counts = base.capture(a, "nv", ids, ref)
    assert calls == {"o": 54, "qkv": 54}, calls
    assert all(
        not l.self_attn.causal and l.self_attn.qk_norm is not None
        for l in arm.model.layers
    )
    return arm, {"calls": dict(calls), "round": counts}


def trial(board, seed, owners, counts):
    a, ids, ref, meta, plan = setup(board, seed)
    raw = (archive.ROOT / f"stack_{a.opt}{seed}.json").read_bytes()
    old = json.loads(raw)
    extra, window = base.prior.additional_holdout(a)
    assert old["extra"] == window and old["meta"] == meta
    final = {}

    def create(k):
        if k not in owners:
            owners[k], counts[k] = capture(a, ids, ref, k)
            return owners[k]
        return base.reuse(owners[k], a, ids, ref)

    def check(arms):
        step = arms["nv"].cursor
        scores = {}
        for k, arm in arms.items():
            assert arm.init == ref["init"] and arm.replay.graph is not None
            if k != "mx":
                assert torch.equal(arm.rng, arms["nv"].rng)
                assert arm.history[0][:2] == arms["nv"].history[0][:2]
            scores[k] = arm.check(ids[a.steps :])
            if k in pack.BASE:
                assert arm.history == old["history"][k][:step], (k, step)
                assert scores[k] == next(
                    c["scores"][k] for c in old["checks"] if c["step"] == step
                )
            if step == 1500:
                assert torch.stack([v.isfinite().all() for v in arm.opt.state()]).all()
                native = arm.check(extra)
                common = (
                    native if k == "mx" else base.prior.common(arms["mx"], arm, extra)
                )
                assert arm.check(extra) == native
                final[k] = {
                    "native": native,
                    "common": common,
                    "rng": sha256(arm.rng.numpy()).hexdigest(),
                }
                if k in pack.BASE:
                    assert final[k] == old["final"][k], k
        assert len({tuple(arms[k].history[0]) for k in KEYS[1:]}) == len(KEYS) - 1
        return scores

    with patch.object(base.timing, "REPEATS", 93):
        data = base.timing.interleave(KEYS, ref["reverse"], create, check)
    data.update(
        meta=meta,
        extra=window,
        final=final,
        plan=plan,
        source=sources(),
        controls=sha256(raw).hexdigest(),
        counts=counts,
        reverse=ref["reverse"],
    )
    return data


def main(board, out):
    out.mkdir(parents=True, exist_ok=True)
    owners, counts = {}, {}
    for seed in base.archive.SEEDS:
        path = out / f"{base.archive.OPTS[board]}{seed}.json"
        if path.exists():
            raise FileExistsError(path)
        data = trial(board, seed, owners, counts)
        with path.open("x") as f:
            json.dump(data, f, allow_nan=False)
        print(
            "saved",
            path,
            {k: round(v["native"][0], 6) for k, v in data["final"].items()},
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    p.add_argument("out", type=Path)
    args = p.parse_args()
    base.study.setup()
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        main(args.board, args.out)
