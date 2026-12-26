"""Frozen subset versus all six O projections and two precision controls."""

import gc
import json
import time
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch._inductor import config

from . import report_output_blocks as report
from . import screen_output_blocks as diagnostic
from . import train_output_columns as cols

src = cols.src
screen, train, trial = src.screen, src.train, src.trial
SEEDS = (911, 912, 913)
KEYS = ("mx", "s16", "six", "subset")


class Mixed(src.Layer):
    def forward(self, x):
        return cols.Output.apply(
            x.contiguous().view(-1, 512), self.weight, self.key
        ).view_as(x)


def build(a, key):
    assert key == "publish" and a.plans["out"]["nv"] == {
        "prepack": False,
        "dx": "plain",
        "dw": "64x64",
        "parallel": "dw_first",
        "fwd": "projection_wide",
    }
    model = train.build(a, key)
    _, b = train.mx_linear(a.plans["out"]["mx"], 8192, 512, 512)
    cfg = src._intern_bwd_config(b)
    assert len(model.layers) == 6
    for i in diagnostic.blocks(a.mask):
        att = model.layers[i].self_attn
        att.out_proj = Mixed(att.out_proj, cfg)
    return model


def capture(a, ids, mask, expected):
    a.mask = mask
    torch.compiler.reset()
    rules = cols.Rules()
    with config.patch(post_grad_custom_pre_pass=rules, fx_graph_cache=False):
        arm = train.DecoderArm(a, "publish", ids, model_factory=build)
    assert rules.hits == mask.bit_count() and dict(rules.counts) == expected["round"]
    assert arm.replay.graph is not None
    return arm


def holdout(a):
    raw = np.load(train.DATA, mmap_mode="r")
    size = a.batch * a.seq
    start = 3 * (len(raw) // (4 * size)) * size
    stop = start + 256 * size
    assert len(raw) // 2 + 256 * size <= start < stop <= len(raw) - 144 * size
    tokens = raw[start:stop].reshape(-1, a.batch, a.seq)
    ids = trial.corrupt(tokens, 23911)
    return torch.from_numpy(ids).cuda(), {
        "start": start,
        "stop": stop,
        "seed": 23911,
        "targets": 256 * a.batch * 77,
        "inputs": sha256(ids).hexdigest(),
        "raw": sha256(tokens).hexdigest(),
    }


def independent_replay(a, ids, arms, mask, expected):
    """Run the two prefixes again using the independently masked graph."""
    torch.compiler.reset()
    rules = trial.packed.DenseScaleRounding(projection_zero_safe=True)
    a.bits = torch.zeros(6, dtype=torch.bool, device="cuda")
    with config.patch(post_grad_custom_pre_pass=rules, fx_graph_cache=False):
        arm = train.DecoderArm(a, "publish", ids, model_factory=diagnostic.build)
    assert arm.replay.graph is not None and dict(rules.counts) == expected["round"]
    assert arm.history == arms["s16"].history[:12]
    base = screen.save(arm)
    digests = {}
    for name, code in (("six", 63), ("subset", mask)):
        screen.restore(arm, base)
        a.bits.copy_(
            torch.tensor([bool(code & (1 << i)) for i in range(6)], device="cuda")
        )
        arm.advance(148)
        ref = arms[name + "_start"]
        assert arm.history == ref.history and torch.equal(arm.rng, ref.rng)
        assert all(
            torch.equal(left, right)
            for left, right in zip(arm.opt.state(), ref.opt.state(), strict=True)
        )
        digests[name] = sha256(json.dumps(arm.history).encode()).hexdigest()
    return digests


def run(opt, seed):
    docs, hashes = report.load(report.ROOT, opt)
    mask = report.select(report.aggregate(docs))
    assert mask.bit_count() in (1, 2) and seed in SEEDS
    assert docs[0]["device"] == str(torch.cuda.get_device_properties(0).uuid)
    assert docs[0]["torch"] == str(torch.__version__)
    print("Selected", opt, report.label(mask), seed, flush=True)
    a = trial.study.tokens.source.config(opt, seed)
    plan = trial.packed.plan_bytes(512, opt, overlap=True)
    a.plans = json.loads(plan)
    ids, task = train.batches(train.DATA, a)
    held = ids[1500:]
    extra, window = holdout(a)
    reverse = bool((seed + int(opt == "muon")) % 2)
    arms = {}
    setup = {}
    counts = {}
    for k in (*KEYS, "six_start", "subset_start"):
        start = time.perf_counter()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        if k.endswith("_start"):
            arm = capture(a, ids, report.FULL if k == "six_start" else mask, counts)
        else:
            arm, record = trial.capture(a, "mx" if k == "mx" else "s16", ids)
            if k == "s16":
                counts = record
        arms[k] = arm
        setup[k] = {
            "seconds": time.perf_counter() - start,
            "peak": torch.cuda.max_memory_allocated() - before,
        }
        assert arm.init == arms["mx"].init and src.tail.names(arm) == src.tail.names(
            arms["mx"]
        )
    snapshot = screen.save(arms["s16"])
    for k in KEYS[2:]:
        assert arms[k].history == arms["s16"].history
        screen.restore(arms[k + "_start"], snapshot)
    del snapshot
    rows = []
    checks = []
    handoff = {}
    start = time.perf_counter()
    gc.collect()
    torch.cuda.synchronize()
    gc_seconds = time.perf_counter() - start
    for group in range(4):
        if group:
            time.sleep(4)
        for k in trial.timing.order(KEYS, group, reverse):
            arm = arms[k + "_start" if group == 0 and k in KEYS[2:] else k]
            count = src.LENGTHS[sum(r["key"] == k for r in rows)]
            start = time.perf_counter()
            gpu = arm.advance(count)
            wall = (time.perf_counter() - start) * 1000 / count
            rows.append(
                {
                    "key": k,
                    "group": group,
                    "count": count,
                    "step": arm.cursor,
                    "wall_ms": wall,
                    "gpu_ms": gpu,
                    "phase_ms": arm.phase_times[-1],
                }
            )
        if group == 0:
            for k in KEYS[2:]:
                prefix = arms[k + "_start"]
                assert prefix.cursor == 160
                train.verify(prefix, opt)
                start = time.perf_counter()
                screen.restore(arms[k], screen.save(prefix))
                torch.cuda.synchronize()
                handoff[k] = time.perf_counter() - start
                assert arms[k].check(held) == prefix.check(held)
        for k in KEYS:
            train.verify(arms[k], opt)
            assert arms[k].cursor == arms["mx"].cursor
            if k != "mx":
                assert torch.equal(arms[k].rng, arms["s16"].rng)
        scores = {k: arms[k].check(held) for k in KEYS}
        checks.append({"step": arms["mx"].cursor, "scores": scores})
        print(seed, checks[-1], flush=True)
    final = {}
    for k in KEYS:
        arm = arms[k]
        assert arm.cursor == 1500 and torch.isfinite(torch.tensor(arm.history)).all()
        assert torch.stack([v.isfinite().all() for v in arm.opt.state()]).all()
        native = arm.check(extra)
        common = (
            native
            if k == "mx"
            else train.common_readout(
                arms["mx"], arm, extra, {"mx": final["mx"]["native"]}
            )["publish"]
        )
        assert arm.check(extra) == native
        final[k] = {
            "native": native,
            "common": common,
            "rng": sha256(arm.rng.numpy()).hexdigest(),
        }
    replay = independent_replay(a, ids, arms, mask, counts) if seed == SEEDS[0] else {}
    print("final", seed, final, flush=True)
    return {
        "opt": opt,
        "seed": seed,
        "init": arms["mx"].init,
        "data": train.job.digest(ids[:1500].split(64)),
        "task": task,
        "extra": window,
        "plans": sha256(plan).hexdigest(),
        "mode": cols.MODE,
        "replay": replay,
        "mask": mask,
        "device": docs[0]["device"],
        "torch": torch.__version__,
        "screens": hashes,
        "setup": setup,
        "handoff": handoff,
        "gc": gc_seconds,
        "rows": rows,
        "checks": checks,
        "history": {k: arms[k].history for k in KEYS},
        "final": final,
        "source": {
            Path(f).name: sha256(Path(f).read_bytes()).hexdigest()
            for f in (
                __file__,
                report.__file__,
                diagnostic.__file__,
                cols.__file__,
                cols.op.__file__,
                src.__file__,
                trial.__file__,
            )
        },
    }


if __name__ == "__main__":
    with patch.object(trial, "SEEDS", SEEDS):
        screen.main(run)
