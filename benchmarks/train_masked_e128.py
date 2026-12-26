"""Paired bidirectional E128 training with checked optimizer-packed NVFP4 experts."""

import argparse
import gc
import time
from pathlib import Path
from statistics import median

import torch

from . import train_situ_holdout as audit
from .e32_masked import batches
from .report_e32_masked import OPTS, SEEDS
from .situ_h128_front import _packed_attention, _panel_attention

packed, job, control = audit.packed, audit.job, audit.control


def configure(opt, seed, repeats):
    a = control.configuration(opt, control.study.load(control.REFERENCE))
    a.seed, a.repeats, a.steps = seed, repeats, 12 + repeats * 16
    a.masked_bytes = a.sample_sinkhorn = True
    a.front, a.ordered_embedding, a.align_head = "paired", True, False
    a.inline_phases, a.profile = True, False
    assert (a.batch, a.seq, a.depth, a.experts) == (64, 512, 4, 128)
    return a


def verify_model(arm, nv):
    for layer in arm.model.layers:
        att, bank = layer.self_attn, layer.mlp
        assert not att.causal and att.qk_norm.eps == 1e-6
        assert att.rope.cos.dtype == att.rope.sin.dtype == torch.float32
        assert att.forward.__func__ is (_packed_attention if nv else _panel_attention)
        assert bank.publish == nv and bank.sinkhorn_length == 512
        assert (bank.router.num_experts, bank.router.top_k, bank.capacity) == (
            128,
            4,
            1024,
        )
        assert bank.router.config.qb_backend == "native_warp_fused"
        assert bank.router.config.packed_row_backend == "warp"
    assert arm.model.embed_tokens.weight is arm.model.lm_head.weight
    assert arm.model.embed_tokens.weight.shape == (258, 768)


def common(nv, mx, held, expected):
    # The packed leaves are placeholders. Copy the routed FP32 masters rounded
    # to BF16 into the MX model, then restore its actual parameters in place.
    saved = [p.detach().clone() for p in mx.model.parameters()]
    try:
        packed.previous.copy_model(nv, mx.model)
        score = audit.measure(mx.fn, held)
    finally:
        with torch.no_grad():
            for p, t in zip(mx.model.parameters(), saved, strict=True):
                p.copy_(t)
    assert audit.measure(mx.fn, held) == expected
    return score


def run(opt, seed, repeats, *, depth=4, extra_steps=0, finish=None):
    a = configure(opt, seed, repeats)
    assert depth in (4, 8) and extra_steps >= 0
    a.depth = depth
    if extra_steps:
        from copy import copy

        data_args = copy(a)
        data_args.steps += extra_steps
    else:
        data_args = a
    ids, task = batches(audit.TOKENS, data_args)
    held = ids[data_args.steps :]
    ref = control.study.load(packed.packed.paths(opt, 711)["delayed"])
    uuid = str(torch.cuda.get_device_properties(0).uuid)
    assert uuid == ref["device"] and str(torch.__version__) == ref["torch"]
    reverse = (seed + OPTS.index(opt)) % 2
    orders = [
        s.translate(str.maketrans("AB", "BA")) if reverse else s for s in job.ORDERS
    ]
    arms, setup, rows = {}, {}, []
    with packed.test.setup(opt) as rewrite:
        for k in "BA" if reverse else "AB":
            start = time.monotonic()
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            arm = (
                packed.create(a, ids, "grouped") if k == "B" else job.Arm(a, "mx", ids)
            )
            arms[k] = arm
            setup[k] = {
                "seconds": time.monotonic() - start,
                "resident": torch.cuda.memory_allocated() - before,
                "peak_extra": torch.cuda.max_memory_allocated() - before,
            }
            verify_model(arm, k == "B")
            assert (arm.opt.dense_plan is not None) == (opt == "muon")
            audit.check(arm)
        mx, nv = arms["A"], arms["B"]
        assert len(mx.model.layers) == len(nv.model.layers) == depth
        assert mx.init == nv.init and len(nv.opt.writers) == 2 * depth
        assert isinstance(nv.opt, packed.grouped.Update)
        assert isinstance(mx.opt, job.Update)
        counts = dict(rewrite.counts)
        print("paired", seed, counts, flush=True)
        start_scores = {k: audit.measure(r.fn, held) for k, r in arms.items()}
        for i, order in enumerate(orders):
            if i:
                time.sleep(4)
            for k in order:
                arm = arms[k]
                before = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                gpu = arm.advance(repeats)
                wall = (time.perf_counter() - start) * 1000 / repeats
                peak = torch.cuda.max_memory_allocated() - before
                audit.check(arm)
                native = audit.measure(arm.fn, held)
                assert torch.equal(arm.rng, torch.cuda.get_rng_state())
                rows.append(
                    {
                        "group": i,
                        "arm": k,
                        "step": arm.cursor,
                        "gpu_ms": gpu,
                        "wall_ms": wall,
                        "peak_extra": peak,
                        "phase_ms": arm.phase_times[-1],
                        "native": native,
                    }
                )
            assert mx.cursor == nv.cursor
            scores = {k: next(r for r in reversed(rows) if r["arm"] == k) for k in arms}
            scores["B"]["common"] = common(nv, mx, held, scores["A"]["native"])
            assert audit.measure(nv.fn, held) == scores["B"]["native"]
            print(
                "checked",
                mx.cursor,
                scores["A"]["native"],
                scores["B"]["native"],
                scores["B"]["common"],
                flush=True,
            )
        assert nv.cursor == a.steps and counts == dict(rewrite.counts)
        extra = finish(data_args, mx, nv, rows) if finish is not None else {}
        assert counts == dict(rewrite.counts)
        assert all(
            torch.isfinite(t).all() for t in packed.test.state.named(nv).values()
        )
        assert all(torch.isfinite(t).all() for t in mx.opt.state())
    ratios = {}
    for clock in ("gpu_ms", "wall_ms"):
        ratios[clock] = [
            median(t[clock] for t in rows if t["group"] == g and t["arm"] == "A")
            / median(t[clock] for t in rows if t["group"] == g and t["arm"] == "B")
            for g in range(4)
        ]
    print("speedups", ratios, flush=True)
    return {
        **extra,
        "opt": opt,
        "seed": seed,
        "device": uuid,
        "torch": str(torch.__version__),
        "orders": orders,
        "setup": setup,
        "counts": counts,
        "rows": rows,
        "ratios": ratios,
        "init": mx.init,
        "params": sum(p.numel() for p in mx.model.parameters()),
        "data": job.digest(ids[: a.steps].split(64)),
        "validation": job.digest([held]),
        "task": task,
        "steps": a.steps,
        "repeats": repeats,
        "start_scores": start_scores,
        "repairs": nv.opt.repaired,
        "history": {k: r.history for k, r in arms.items()},
        "screen": control.signature(control.REFERENCE),
        "recipe": {
            "qk_norm": "rms",
            "attention": "bidirectional_bf16",
            "sinkhorn": 512,
            "qb": 32768,
            "repair": 32768,
            "A": "mxfp8",
            "B": "nvfp4_grouped",
        },
        "sources": {
            str(p): control.signature(p)
            for p in [
                Path("benchmarks") / name
                for name in (
                    "train_masked_e128.py",
                    "e32_masked.py",
                    "compare_situ_published_model.py",
                    "situ_h128_front.py",
                    "situ_packed_decoder.py",
                    "situ_bank_finish.py",
                )
            ]
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=OPTS)
    p.add_argument("out", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    p.add_argument("--repeats", type=int, choices=(2, 32, 93), default=93)
    args = p.parse_args()
    control.settings()
    args.out.mkdir(parents=True, exist_ok=True)
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        for seed in args.seeds:
            path = args.out / f"{args.opt}{seed}.json"
            if path.exists():
                raise FileExistsError(path)
            control.write(path, run(args.opt, seed, args.repeats))
            print("saved", path, flush=True)
            gc.collect()
