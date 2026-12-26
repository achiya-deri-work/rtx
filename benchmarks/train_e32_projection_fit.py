"""Compare backward-only MXFP8 substitution and direct NVFP4 column fitting."""

import argparse
import json
from copy import copy
from functools import partial
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch
from torch._inductor import config

from rtx import _routing_hard as hard

from . import e32_projection_fit as fit
from . import masked_e32_nearest as run

study = run.study
archive = run.archive
KEYS = ("mx", "nv", "qkv", "out", "attention", "columns", "dy", "fit")


def reference(opt, seed, root):
    base = {
        k: json.loads((run.ROOT / f"learning_{opt}{seed}_{k}.json").read_bytes())
        for k in ("mx", "nv")
    }
    for key in ("qkv", "out", "attention"):
        folder = run.ROOT.parent / "periods" if key == "attention" else root
        base[key] = json.loads((folder / f"{opt}{seed}_{key}.json").read_bytes())
    return base


def capture(a, key, ids, ref):
    if key in ("mx", "nv"):
        arm, counts = run.capture(a, key, ids, ref)
        return arm, {"seeded": counts}
    cfg = copy(a)
    cfg.policy = key
    rules = fit.Rules()
    torch.compiler.reset()
    factory = partial(hard.HardRoutingPlan, narrow_repair=True)
    with (
        patch.object(hard, "HardRoutingPlan", wraps=factory) as repair,
        fit.specialize(key) as counts,
        config.patch(post_grad_custom_pre_pass=rules, fx_graph_cache=False),
    ):
        arm = archive.experiment.DecoderArm(
            cfg, "publish", ids, model_factory=fit.build
        )
    assert (
        arm.replay.graph is not None
        and repair.call_count >= 6
        and arm.init == ref["init"]
    )
    assert rules.routed.counts == dict(ref["counts"]["publish"], bytes=1152 * 6 * 8192)
    assert rules.widths == {
        (1536 if name == "qkv" else 512): 6 for name in fit.roles(key)
    }
    assert rules.dense.counts["situ"] == 6 and rules.dense.counts[
        "projections"
    ] == 12 - sum(rules.widths.values())
    assert counts == {k: 108 for k in ("dy", "columns") if key in (k, "fit")}, counts
    return arm, {
        "specialized": dict(counts),
        "mx": dict(rules.widths),
        "inline": dict(rules.dense.counts),
    }


def compare(board, seed, root, owners, counters, keys):
    a, ids, ref, meta = archive.inputs(board, seed)
    path = root / f"stack_{a.opt}{seed}.json"
    if path.exists():
        raise FileExistsError(path)
    source = reference(a.opt, seed, root)
    extra, window = run.prior.additional_holdout(a)
    assert all(d["meta"] == meta and d["extra"] == window for d in source.values())
    a.ordered_embedding = True
    a.group_dense_muon = bool(board)
    chosen = json.loads((archive.CONTROL.parent / "jointdw1.json").read_bytes())[
        "plans"
    ]["nv"]
    a.tuning = dict(a.tuning, sharednv=dict(chosen, adjoint_path="paired_evict"))
    final = {}

    def create(k):
        if k in owners:
            return run.reuse(owners[k], a, ids, ref)
        owners[k], counters[k] = capture(a, k, ids, ref)
        return owners[k]

    def check(arms):
        step = arms["nv"].cursor
        scores = {}
        for k, arm in arms.items():
            if k != "mx":
                assert torch.equal(arm.rng, arms["nv"].rng)
                assert arm.history[0][:2] == arms["nv"].history[0][:2]
            if k in source:
                old = source[k]
                if arm.history != old["history"][:step]:
                    bad = next(
                        (i, row, target)
                        for i, (row, target) in enumerate(
                            zip(arm.history, old["history"])
                        )
                        if row != target
                    )
                    raise AssertionError((k, bad))
            scores[k] = arm.check(ids[a.steps :])
            if k in source:
                target = next(r for r in source[k]["checks"] if r["step"] == step)
                assert scores[k] == target["native"]
            if step == 1500:
                assert torch.stack([t.isfinite().all() for t in arm.opt.state()]).all()
                native = arm.check(extra)
                common = (
                    native if k == "mx" else run.prior.common(arms["mx"], arm, extra)
                )
                final[k] = {
                    "native": native,
                    "common": common,
                    "rng": sha256(arm.rng.numpy()).hexdigest(),
                }
                if k in source:
                    assert all(v == source[k][f] for f, v in final[k].items())
        assert len(
            {
                tuple(arms[k].history[0])
                for k in keys
                if k in ("nv", "columns", "dy", "fit")
            }
        ) == sum(k in ("nv", "columns", "dy", "fit") for k in keys)
        return scores

    with patch.object(run.timing, "REPEATS", 93):
        data = run.timing.interleave(keys, ref["reverse"], create, check)
    data.update(
        meta=meta,
        extra=window,
        counts=counters,
        final=final,
        reverse=ref["reverse"],
        source={
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in map(
                Path,
                (
                    __file__,
                    fit.__file__,
                    run.__file__,
                    run.timing.__file__,
                    fit.situ_angle.__file__,
                ),
            )
        },
    )
    with path.open("x") as f:
        json.dump(data, f, allow_nan=False)
    print(
        a.opt, seed, {k: round(d["native"][0], 6) for k, d in final.items()}, flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    p.add_argument("root", type=Path)
    p.add_argument(
        "--seeds", type=int, nargs="+", choices=archive.SEEDS, default=archive.SEEDS
    )
    args = p.parse_args()
    study.setup()
    owners, counters = {}, {}
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        for seed in args.seeds:
            compare(args.board, seed, args.root, owners, counters, KEYS)
