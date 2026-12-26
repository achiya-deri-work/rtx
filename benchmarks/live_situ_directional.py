"""Paired fused E128 updates with independent weight scales and trajectory checks."""

import argparse
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch
from torch._inductor import config

from rtx.kernels import situ_square_weights as weights

from . import live_fused_prices as fused
from . import train_situ_directional as train

pair = fused.pair
live = fused.live
job = pair.job
control = train.control
ROOT = train.ROOT / "paired"
COUNT = pair.COUNT


def paths(opt, seed):
    mx, square = train.paths(opt, seed)
    return {
        "square" if seed == 711 else "mx": square if seed == 711 else mx,
        "directional": train.ROOT / f"{opt}{seed}.json",
    }


def fingerprints():
    sources = [
        Path(__file__),
        Path(pair.__file__),
        Path(fused.__file__),
        Path(train.kernel.__file__),
        Path(job.__file__),
        ROOT / "protocol.md",
        Path("rtx/_routing_hard.py"),
        Path("rtx/kernels/routing_selection.py"),
        Path("rtx/routing.py"),
        Path("rtx/experimental_situ_step.py"),
        Path(weights.__file__),
    ]
    return {
        **live.signatures(),
        **{
            str(p.resolve().relative_to(Path.cwd())): pair.signature(p) for p in sources
        },
    }


def build(args, key):
    model = original_build(args, key)
    for layer in model.layers:
        router = layer.mlp.router
        assert (
            router.config.qb_backend == "native_warp_wide" and router.autotune == "off"
        )
        router.config = replace(
            router.config, qb_backend="native_warp_fused", qb_threads=256
        )
        router._refresh_selection_spec()
    return model


original_build = job.build


def check(arm, held, ref, key, tracked=None):
    n = arm.cursor
    point = ref["fixed"][n // COUNT - 1]
    assert point["step"] == n
    if arm.history[-COUNT:] != ref["history"][n - COUNT : n]:
        for i in range(n - COUNT, n):
            if arm.history[i] != ref["history"][i]:
                raise AssertionError((key, i + 1, arm.history[i], ref["history"][i]))
    assert torch.equal(arm.rng, torch.cuda.get_rng_state())
    native = tracked if tracked is not None and key == "mx" else arm.check(held)
    assert native == point["native"], (key, n, native, point["native"])
    assert torch.equal(arm.rng, torch.cuda.get_rng_state())
    return native


def window(arm, fn, held, key, ref):
    start = time.perf_counter()
    gpu = arm.advance(COUNT) * COUNT
    train_ms = 1000 * (time.perf_counter() - start)
    _, tracked = pair.evaluate(fn, held, True)
    print("window", key, arm.cursor, round(gpu, 2), tracked["score"], flush=True)
    wall = 1000 * (time.perf_counter() - start)
    native = check(arm, held, ref, key, tracked["score"])
    return {
        "key": key,
        "step": arm.cursor,
        "gpu_ms": gpu,
        "train_ms": train_ms,
        "wall_ms": wall,
        "tracked": tracked,
        "native": native,
    }


def run(opt, seed):
    sources = paths(opt, seed)
    refs = {k: control.study.load(p) for k, p in sources.items()}
    a = control.configuration(opt, control.study.load(control.REFERENCE))
    a.seed = seed
    ids = control.stream(a, seed)
    held = ids[control.LIMIT :]
    meta = {
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
        "data": control.digest([ids[:3000]]),
        "validation": control.digest([held]),
        "seed": seed,
        "opt": opt,
    }
    assert all(all(r[k] == v for k, v in meta.items()) for r in refs.values())
    reverse = opt == "muon"
    orders = [
        s.translate(str.maketrans("AB", "BA")) if reverse else s for s in job.ORDERS
    ]
    keys = list(sources)
    vector, lanes = (8, 16) if reverse else (4, 32)
    rewrite = live.Matched(train.inline.ROLES, vector=vector, lanes=lanes)
    arms = {}
    warm = {}
    rows = []
    banks = Counter()
    square = weights.StreamingSquareWeights

    def make(rows, width, gate, native, panel):
        assert native and (rows, width) == ((256, 768) if gate else (768, 128))
        banks["gate" if gate else "down"] += 1
        return train.kernel.Directional(rows, width, gate, native, panel)

    with (
        fused.install(True),
        patch.object(job, "build", build),
        patch.object(live.eden_sparse, "saved_situ_experts", live.saved),
        config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False),
        control.study.scale.wide_repair_plans(),
    ):
        for key in keys[::-1] if reverse else keys:
            before = time.perf_counter()
            with patch.object(
                weights,
                "StreamingSquareWeights",
                make if key == "directional" else square,
            ):
                arm = job.Arm(a, "mx" if key == "mx" else "publish", ids)
                assert arm.init == refs[key]["init"]
                arm.advance(COUNT - arm.cursor)
                fn = (
                    arm.fn
                    if key == "mx"
                    else job.objective(pair.live.view(arm.model, a))
                )
                _, tracked = pair.evaluate(fn, held, True)
                native = check(arm, held, refs[key], key, tracked["score"])
                warm[key] = {
                    "setup_s": time.perf_counter() - before,
                    "native": native,
                    "tracked": tracked,
                }
                arms[key] = (arm, fn)
                print("ready", seed, key, warm[key], flush=True)
        counts = dict(rewrite.counts)
        assert banks["gate"] == banks["down"] >= 4
        assert counts["shared_dx"] == counts["shared_output"] == counts["qkv"] >= 4, (
            counts
        )
        for g, order in enumerate(orders):
            if g:
                time.sleep(4)
            for letter in order:
                key = keys[letter == "B"]
                with patch.object(
                    weights,
                    "StreamingSquareWeights",
                    make if key == "directional" else square,
                ):
                    row = window(*arms[key], held, key, refs[key])
                rows.append(dict(group=g, **row))
        tail = {}
        for key, (arm, _) in arms.items():
            assert arm.cursor == 1700
            tail[key] = []
            with patch.object(
                weights,
                "StreamingSquareWeights",
                make if key == "directional" else square,
            ):
                while arm.cursor < 3000:
                    arm.advance(COUNT)
                    tail[key].append(check(arm, held, refs[key], key))
            assert arm.opt.step.item() == 3000
            assert all(torch.isfinite(x).all() for x in arm.opt.state())
            print("matched", seed, key, arm.cursor, flush=True)
        assert counts == dict(rewrite.counts)
    return dict(
        **meta,
        orders=orders,
        count=COUNT,
        gap=4,
        controls={k: pair.signature(p) for k, p in sources.items()},
        sources=fingerprints(),
        warm=warm,
        counts=counts,
        banks=dict(banks),
        rows=rows,
        tail=tail,
        history={k: arm.history for k, (arm, fn) in arms.items()},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=("adamw", "muon"))
    p.add_argument("seed", type=int, choices=control.SEEDS)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    control.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=48),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        control.write(args.out, run(args.opt, args.seed))
