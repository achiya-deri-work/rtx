"""Replicate projection-only two-choice dY on the dense D512 and D1024 encoders."""

import argparse
import gc
import json
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch
from torch._inductor import config

from . import e32_projection_fit as fit
from . import masked_situ_joint as dense

wide, train, timing = dense.wide, dense.train, dense.timing
KEYS = ("mx", "nv", "dy")


def run(width, opt, seed):
    raw = dense.parent(width, opt, seed).read_bytes()
    ref = json.loads(raw)
    assert str(torch.cuda.get_device_properties(0).uuid) == ref["device"] and ref[
        "torch"
    ] == str(torch.__version__)
    a = dense.tokens.source.config(opt, seed)
    plans = (wide.tail.ROOT / f"d{width}/plans.json").read_bytes()
    a.plans = json.loads(plans)
    a.plans["situ"]["nv"]["adjoint_path"] = "paired_evict"
    ids, task = train.batches(train.DATA, a)
    held = ids[a.steps :]
    extra, window = wide.tail.additional_holdout(a)
    assert ref["extra"] == window and train.job.digest([held]) == ref["validation"]
    assert train.job.digest(ids[: a.steps].split(64)) == ref["data"]
    reverse = bool((seed + train.OPTS.index(opt)) % 2)
    depth = train.SHAPES[width][1]
    counts = {}
    final = {}

    def create(k):
        rewrite = wide.Rewrite(False) if width == 1024 else wide.streams.Rules("nn")
        torch.compiler.reset()
        with (
            config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False),
            fit.specialize(k) if k == "dy" else nullcontext({}) as calls,
        ):
            arm = train.DecoderArm(
                a, "mx" if k == "mx" else "publish", ids, model_factory=train.build
            )
        counts[k] = {**rewrite.round.counts, "dy": calls.get("dy", 0)}
        assert counts[k]["dy"] == (18 * depth if k == "dy" else 0), counts
        if k != "mx":
            assert counts[k]["situ"] == depth and counts[k]["projections"] == 2 * depth
        assert not rewrite.changed
        assert arm.init == ref["init"] and arm.replay.graph is not None
        assert (arm.opt.dense_plan is not None) == a.group_dense_muon
        assert all(
            not l.self_attn.causal and l.self_attn.qk_norm is not None
            for l in arm.model.layers
        )
        return arm

    def check(arms):
        mx, nv, dy = (arms[k] for k in KEYS)
        step = mx.cursor
        assert torch.equal(nv.rng, dy.rng)
        assert (
            dy.history[0][:2] == nv.history[0][:2]
            and dy.history[0][2] != nv.history[0][2]
        )
        assert wide.tail.names(mx) == wide.tail.names(nv) == wide.tail.names(dy)
        for arm in arms.values():
            train.verify(arm, opt)
        scores = {k: v.check(held) for k, v in arms.items()}
        for k, label in (("mx", "mx"), ("nv", "nn")):
            assert arms[k].history == ref["history"][label][:step], (k, step)
            if width == 512:
                expected = next(
                    t["scores"][label] for t in ref["checks"] if t["step"] == step
                )
            elif step == 12:
                expected = ref["start_scores"]["native"][label]
            else:
                expected = next(
                    t["native"]
                    for t in ref["rows"]
                    if t["key"] == label and t["step"] == step
                )
            assert scores[k] == expected
        if step == 1500:
            native = {k: v.check(extra) for k, v in arms.items()}
            for k, arm in arms.items():
                assert torch.stack([t.isfinite().all() for t in arm.opt.state()]).all()
                common = (
                    native[k]
                    if k == "mx"
                    else train.common_readout(mx, arm, extra, native)["publish"]
                )
                assert arm.check(extra) == native[k]
                final[k] = {
                    "native": native[k],
                    "common": common,
                    "rng": sha256(arm.rng.numpy()).hexdigest(),
                }
            old = ref["final" if width == 512 else "additional"]
            for k, label in (("mx", "mx"), ("nv", "nn")):
                assert all(final[k][f] == old[f][label] for f in ("native", "common"))
        return scores

    with patch.object(timing, "REPEATS", 93):
        doc = timing.interleave(KEYS, reverse, create, check)
    doc.update(
        width=width,
        opt=opt,
        seed=seed,
        task=task,
        reverse=reverse,
        counts=counts,
        extra=window,
        final=final,
        archive=sha256(raw).hexdigest(),
        plan=sha256(plans).hexdigest(),
        meta={k: ref[k] for k in ("device", "torch", "data", "validation", "init")},
        sources={
            **dense.sources(),
            **{
                p.name: sha256(p.read_bytes()).hexdigest()
                for p in map(Path, (__file__, fit.__file__, fit.situ_angle.__file__))
            },
        },
    )
    return doc


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=train.OPTS)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--seeds", type=int, nargs="+", choices=train.SEEDS, default=train.SEEDS
    )
    p.add_argument(
        "--widths", type=int, nargs="+", choices=(512, 1024), default=(512, 1024)
    )
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    fit.study.setup()
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        for width in args.widths:
            for seed in args.seeds:
                path = args.out / f"d{width}_{args.opt}{seed}.json"
                if path.exists():
                    raise FileExistsError(path)
                result = run(width, args.opt, seed)
                with path.open("x") as f:
                    json.dump(result, f, allow_nan=False)
                print("saved", path, result["final"], flush=True)
                gc.collect()
