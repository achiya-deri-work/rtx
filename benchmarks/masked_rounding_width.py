"""D1024 replication of SiTU backward gradient scale rounding, with complete updates."""

import argparse
import gc
import json
import time
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import Tensor
from torch._inductor import config
from torch.utils.cpp_extension import load

from . import masked_precision_tail as tail
from . import verify_situ_streams as streams

train, inline, timing = streams.train, streams.inline, streams.timing
KEYS = ("mx", "nn", "nearest")


@torch.library.custom_op(
    "rtx_study::wide_nearest_pair", mutates_args=(), device_types="cuda"
)
def nearest(
    first: list[Tensor],
    second: list[Tensor],
    seeds: Tensor,
    index: int,
    start: int,
    other: int,
    gate: bool,
    tile: str,
) -> list[Tensor]:
    from rtx.kernels.mxfp8_saved import launch
    from rtx.kernels.situ_partner_tile import DenseJoint

    if tile != "64x64x256" or len(first) != 6 or len(second) != 6:
        raise ValueError("Expected the D1024 training plan")
    key = inline._key(seeds, index, first[0].device)

    def bind(values, mode):
        if values[0].device != key.device or values[0].data_ptr() % 8:
            raise ValueError("Invalid operand")
        return inline.dense._join_spec(
            *values,
            key,
            mode,
            16,
            16,
            True,
            1,
            None,
            0,
            False,
            16,
            seed_rounder=streams.Nearest,
        )

    a, m, k, p, x = bind(first, "partner_z_gu" if gate else "partner_z")
    b, u, v, q, y = bind(second, "partner_z")
    launch(DenseJoint(a, b, m, k, u, v, *inline.dense._JOINT_TILES[tile]), m, k, *p, *q)
    return [*x, *y]


nearest.register_fake(inline._fake_pair)


class Rewrite:
    def __init__(self, use_nearest):
        self.use_nearest = use_nearest
        self.round = inline.DenseScaleRounding()
        self.changed = 0

    def __call__(self, graph):
        self.round(graph)
        if self.use_nearest:
            for node in graph.nodes:
                if node.target == inline._pair._opoverload:
                    inline._replace(node, nearest, node.args)
                    self.changed += 1
            graph.lint()


def sources():
    return {
        p.name: sha256(p.read_bytes()).hexdigest()
        for p in map(
            Path,
            (
                __file__,
                streams.__file__,
                train.__file__,
                tail.__file__,
                inline.__file__,
                inline.dense.__file__,
                timing.__file__,
            ),
        )
    }


def run(opt, seed):
    base = tail.ROOT / "d1024"
    plans = (base / "plans.json").read_bytes()
    archive = (base / f"{opt}{seed}.json").read_bytes()
    ref = json.loads(archive)
    tail.verify(ref, opt, seed, width=1024, screen=sha256(plans).hexdigest())
    assert ref["device"] == str(torch.cuda.get_device_properties(0).uuid)
    assert ref["torch"] == str(torch.__version__)
    a = SimpleNamespace(
        opt=opt,
        seed=seed,
        batch=16,
        seq=512,
        steps=1500,
        masked_bytes=True,
        inline_phases=True,
        plans=json.loads(plans),
        group_dense_muon=opt == "muon",
    )
    a.plans["situ"]["nv"]["adjoint_path"] = "paired_evict"
    ids, task = train.batches(train.DATA, a)
    held = ids[a.steps :]
    extra, window = tail.additional_holdout(a)
    assert ref["task"] == task and train.job.digest([held]) == ref["validation"]
    assert train.job.digest(ids[: a.steps].split(64)) == ref["data"]
    reverse = (seed + train.OPTS.index(opt)) % 2
    setup, arms, rows = {}, {}, []
    for key in KEYS[::-1] if reverse else KEYS:
        print("begin", opt, seed, key, flush=True)
        torch.compiler.reset()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        rules = Rewrite(key == "nearest")
        with config.patch(post_grad_custom_pre_pass=rules, fx_graph_cache=False):
            arm = train.DecoderArm(
                a, "mx" if key == "mx" else "publish", ids, model_factory=train.build
            )
        arms[key] = arm
        setup[key] = {
            "seconds": time.monotonic() - start,
            "resident": torch.cuda.memory_allocated() - before,
            "peak": torch.cuda.max_memory_allocated() - before,
            "counts": dict(rules.round.counts),
            "changed": rules.changed,
        }
        print("setup", key, setup[key], flush=True)
        if key != "mx":
            assert (
                rules.round.counts["situ"] == 8
                and rules.round.counts["projections"] == 16
            )
        assert rules.changed == (16 if key == "nearest" else 0)
        train.verify(arm, opt)
        assert (
            arm.init == ref["init"]
            and (arm.opt.dense_plan is not None) == a.group_dense_muon
        )
    mx, nn, test = [arms[k] for k in KEYS]
    assert tail.names(mx) == tail.names(nn) == tail.names(test)
    assert test.history[0][:2] == nn.history[0][:2]
    assert test.history != nn.history

    def validate():
        assert nn.cursor == test.cursor == mx.cursor
        assert torch.equal(nn.rng, test.rng)
        for arm, letter in ((mx, "A"), (nn, "B")):
            assert arm.history == ref["history"][letter][: arm.cursor], (
                letter,
                arm.cursor,
            )
        for arm in arms.values():
            train.verify(arm, opt)
            assert torch.isfinite(torch.tensor(arm.history)).all()

    def read(data):
        native = {k: arm.check(data) for k, arm in arms.items()}
        common = {"mx": native["mx"]}
        for k in ("nn", "nearest"):
            common[k] = train.common_readout(mx, arms[k], data, native)["publish"]
            assert arms[k].check(data) == native[k]
        return {"native": native, "common": common}

    validate()
    start_scores = read(held)
    for group in range(4):
        if group:
            time.sleep(4)
        for k in timing.order(KEYS, group, reverse):
            arm = arms[k]
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            gpu = arm.advance(93)
            wall = (time.perf_counter() - start) * 1000 / 93
            peak = torch.cuda.max_memory_allocated() - before
            native = arm.check(held)
            assert torch.equal(arm.rng, torch.cuda.get_rng_state())
            rows.append(
                {
                    "key": k,
                    "step": arm.cursor,
                    "group": group,
                    "wall_ms": wall,
                    "gpu_ms": gpu,
                    "phase_ms": arm.phase_times[-1],
                    "peak_extra": peak,
                    "native": native,
                }
            )
        validate()
        held_scores = read(held)
        for k in KEYS:
            row = next(r for r in reversed(rows) if r["key"] == k)
            assert row["native"] == held_scores["native"][k]
            row["common"] = held_scores["common"][k]
        print("checked", opt, seed, mx.cursor, held_scores, flush=True)
    assert mx.cursor == a.steps
    for arm in arms.values():
        assert torch.stack([t.isfinite().all() for t in arm.opt.state()]).all()
    scores = read(extra)
    print("extra", opt, seed, scores, flush=True)
    return dict(
        opt=opt,
        seed=seed,
        archive=sha256(archive).hexdigest(),
        sources=sources(),
        setup=setup,
        rows=rows,
        task=task,
        start_scores=start_scores,
        additional=scores,
        extra=window,
        rng={k: sha256(arm.rng.numpy()).hexdigest() for k, arm in arms.items()},
        history={k: arm.history for k, arm in arms.items()},
        **{
            k: ref[k]
            for k in (
                "device",
                "torch",
                "init",
                "data",
                "validation",
                "screen",
                "recipe",
            )
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=train.OPTS)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--seeds", type=int, nargs="+", choices=train.SEEDS, default=train.SEEDS
    )
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    load(
        name="rtx_e32_capture",
        sources=[str(Path(__file__).with_name("situ_e32_capture.cpp"))],
        with_cuda=True,
        is_python_module=False,
    )
    train.job.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        for seed in args.seeds:
            path = args.out / f"{args.opt}{seed}.json"
            if path.exists():
                raise FileExistsError(path)
            result = run(args.opt, seed)
            with path.open("x") as f:
                json.dump(result, f, allow_nan=False)
            print("saved", path, flush=True)
            gc.collect()
