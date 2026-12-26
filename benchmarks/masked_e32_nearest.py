"""Capture one E32 backward with a fixed half threshold in both scale directions."""

import argparse
import json
from collections import Counter
from functools import partial
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch
from torch._inductor import config

from rtx import _routing_hard as hard
from rtx.experimental_dense_inductor import DenseScaleRounding
from rtx.experimental_situ_inductor import E32SiTUBackward
from rtx.kernels import situ_e32

from . import compare_masked_updates as timing
from . import learn_masked_e32_gradients as prior
from . import verify_situ_streams as streams

study = prior.study
archive = study.archive
ROOT = archive.CONTROL.parent / "gradients"
KEYS = ("mx", "nv", "half")


def capture(a, key, ids, ref, *, mx_pass=None):
    torch.compiler.reset()
    routed = E32SiTUBackward()
    dense = DenseScaleRounding()

    def rewrite(graph):
        routed(graph)
        dense(graph)

    # During warmup and capture only, specialize the same CuTe Prepare
    # constructors. Keep all sign draws, seed ordinals and outer factors.
    original = situ_e32.Seeded
    counts = Counter()

    def bind(base, offset):
        mode, rows, groups, *_ = base._compile_key
        counts[f"{mode}/{rows}/{groups}/{offset}"] += 1
        if key == "half":
            return streams.Nearest(base)
        return original(base, offset)

    factory = partial(hard.HardRoutingPlan, narrow_repair=True)
    with (
        patch.object(hard, "HardRoutingPlan", wraps=factory) as repair,
        patch.object(situ_e32, "Seeded", bind),
        config.patch(
            post_grad_custom_pre_pass=mx_pass if key == "mx" else rewrite,
            fx_graph_cache=False,
        ),
    ):
        arm = archive.experiment.DecoderArm(a, "mx" if key == "mx" else "publish", ids)
    assert repair.call_count >= 6 and arm.replay.graph is not None
    assert arm.init == ref["init"]
    if key != "mx":
        assert routed.counts == dict(ref["counts"]["publish"], bytes=1152 * 6 * 8192)
        assert dense.counts["situ"] == 6 and dense.counts["projections"] == 12
        assert sum(counts.values()) == 9 * 6 * 12, counts
        assert arm.history[0][:2] == ref["history"]["publish"][0][:2]
    else:
        assert not counts
    return arm, dict(counts)


def reuse(arm, a, ids, ref):
    if arm.key == "mx":
        prior.reset_mx(arm, a, ids, ref)
    else:
        with patch.object(study, "select") as switch:
            study.reset(arm, a, ids, ref)
            switch.assert_called_once_with(arm, "nv")
    assert arm.replay.graph is not None
    arm.replay.count = 0
    arm.replay.warmup = 0
    arm.phase_times.clear()
    arm.advance(12)
    return arm


def run(board, root):
    root.mkdir(exist_ok=True, parents=True)
    owners = {}
    counts = {}
    for seed in archive.SEEDS:
        experiment(board, root, seed, owners, counts)


def experiment(board, root, seed, owners, counts):
    a, ids, ref, meta = archive.inputs(board, seed)
    path = root / f"half_{a.opt}{seed}.json"
    if path.exists():
        raise FileExistsError(path)
    a.ordered_embedding = True
    a.group_dense_muon = bool(board)
    chosen = json.loads((archive.CONTROL.parent / "jointdw1.json").read_bytes())[
        "plans"
    ]["nv"]
    a.tuning = dict(a.tuning, sharednv=dict(chosen, adjoint_path="paired_evict"))
    held = ids[a.steps :]
    extra, window = prior.additional_holdout(a)
    final = {}

    def create(k):
        if k in owners:
            return reuse(owners[k], a, ids, ref)
        owners[k], counts[k] = capture(a, k, ids, ref)
        return owners[k]

    def check(arms):
        c = next(d for d in ref["checks"] if d["step"] == arms["nv"].cursor)
        assert counts["nv"] == counts["half"]
        assert torch.equal(arms["nv"].rng, arms["half"].rng)
        assert arms["nv"].history[0][:2] == arms["half"].history[0][:2]
        assert arms["nv"].history[0][2] != arms["half"].history[0][2]
        scores = {k: arm.check(held) for k, arm in arms.items()}
        for k in ("mx", "nv"):
            arm = arms[k]
            assert arm.history == ref["history"][arm.key][: arm.cursor]
            assert scores[k] == c["validation"][arm.key]
        if c["step"] == 1500:
            for k, arm in arms.items():
                assert torch.stack([t.isfinite().all() for t in arm.opt.state()]).all()
                native = arm.check(extra)
                common = native if k == "mx" else prior.common(arms["mx"], arm, extra)
                result = {
                    "native": native,
                    "common": common,
                    "rng": sha256(arm.rng.numpy()).hexdigest(),
                }
                if k != "half":
                    earlier = json.loads(
                        (ROOT / f"learning_{a.opt}{seed}_{k}.json").read_bytes()
                    )
                    assert earlier["meta"] == meta and earlier["extra"] == window
                    assert all(v == earlier[name] for name, v in result.items())
                final[k] = result
        return scores

    with patch.object(timing, "REPEATS", 93):
        data = timing.interleave(KEYS, ref["reverse"], create, check)
    data.update(
        meta=meta,
        extra=window,
        counts=counts,
        final=final,
        reverse=ref["reverse"],
        source={
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in map(
                Path,
                (
                    __file__,
                    streams.__file__,
                    timing.__file__,
                    study.__file__,
                    prior.__file__,
                ),
            )
        },
    )
    with path.open("x") as f:
        json.dump(data, f, allow_nan=False)
    print(a.opt, seed, final["half"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    p.add_argument("root", type=Path)
    args = p.parse_args()
    study.setup()
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        run(args.board, args.root)
