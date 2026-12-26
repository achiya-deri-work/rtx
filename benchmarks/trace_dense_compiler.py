"""Trace the first D512 update on a populated Inductor and RTX schedule cache."""

import argparse
import inspect
import os
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
from torch._dynamo.utils import counters
from torch._inductor import config

from . import deploy_tuned_encoder as deploy
from .profile_tuning_startup import Trace, _targets

setup = deploy.setup


def targets(prepare):
    from cutlass.base_dsl import jit_executor
    from cutlass.base_dsl.compiler import Compiler
    from cutlass.base_dsl.dsl import BaseDSL
    from torch._inductor import compile_fx
    from torch._inductor.codecache import FxGraphCache

    from rtx.kernels import _expert_cache

    funcs = {
        k: v for k, v in _targets().items() if k.startswith("cute") or k == "dynamo"
    }
    funcs.update(
        prepare=prepare,
        inductor=inspect.unwrap(compile_fx._compile_fx_inner),
        graph_lookup=inspect.unwrap(FxGraphCache._lookup_graph),
        engine=Compiler.jit,
        entry=BaseDSL._lookup_jit_entry,
        load_ir=jit_executor.load_kernels_from_ir_module,
        load_library=jit_executor.cuda_helpers.load_library_data,
        object_load=_expert_cache._plain_load,
        capacity_load=_expert_cache._load,
    )
    assert len({f.__code__ for f in funcs.values()}) == len(funcs)
    return funcs


def run(board, folder, kind, output, full=False):
    from rtx.kernels import _expert_cache

    log = setup.metadata(board, 512, kind)
    log["bindings"] = []
    trace = Trace()
    expected = setup.read(folder / f"{kind}.live.json")
    assert (
        Path(os.environ["TORCHINDUCTOR_CACHE_DIR"]).resolve()
        == (folder / f"compiler-{kind}").resolve()
    )
    with (
        deploy.dense_model(512, log["opt"], kind, folder) as (ref, make, finish, rule),
        config.patch(fx_graph_cache=True, fx_graph_remote_cache=False),
    ):

        def prepare():
            arm = make(log)
            torch.cuda.synchronize()
            return arm

        if full:
            start = setup.stamp()
            arm = prepare()
            log["startup"] = perf_counter() - start
        else:
            log["operands"] = []
            compile_static = _expert_cache.compile_static

            def inspect_op(key, *args, **kwargs):
                if key[0] == "saved_operands":
                    cls = type(key[1])
                    log["operands"].append(
                        [cls.__module__, cls.__qualname__, kwargs["enabled"]]
                    )
                return compile_static(key, *args, **kwargs)

            with (
                trace.watch(targets(prepare)),
                patch.object(_expert_cache, "compile_static", inspect_op),
            ):
                arm = prepare()
            log.update(trace.report())
        assert (
            arm.init == expected["init"] == ref["init"]
            and arm.history == expected["history"][:12]
        )
        assert arm.replay.graph is not None and arm.cursor == 12
        assert torch.equal(arm.rng, torch.cuda.get_rng_state())
        if full:
            times = []
            start = setup.stamp()
            for _ in range(16):
                t = perf_counter()
                gpu = arm.advance(93)
                times.append([arm.cursor, perf_counter() - t, gpu])
            log.update(windows=times, seconds=setup.stamp() - start)
            assert arm.history == expected["history"] and arm.cursor == 1500
            assert torch.equal(arm.rng, torch.cuda.get_rng_state())
            score = finish(arm)
            assert score == expected["score"]
            log.update(
                score=score,
                history_digest=sha256(
                    torch.tensor(arm.history, dtype=torch.float64).numpy()
                ).hexdigest(),
            )
        log.update(
            stats=dict(_expert_cache._stats),
            fx_hits=counters["inductor"]["fxgraph_cache_hit"],
            history=arm.history[:12],
            init=arm.init,
            counts=dict(rule.counts),
        )
    print(
        "startup",
        log["fx_hits"],
        log["startup"] if full else log["prepare_ns"] / 1e9,
        log["stats"],
        log["seconds"] if full else log["exclusive_ns"],
        flush=True,
    )
    setup.save(output, log)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    p.add_argument("folder", type=Path)
    p.add_argument("kind", choices=("mx", "nv"))
    p.add_argument("out", type=Path)
    p.add_argument("--full", action="store_true")
    a = p.parse_args()
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        run(a.board, a.folder, a.kind, a.out, a.full)
