"""Restart the 331M bidirectional E128 on a fresh process and CUDA graph."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from . import situ_packed_state as state
from . import train_deep_e128 as deep
from .report_deep_e128 import ROOT, read

job = deep.job
CUT, END = 105, 198


def fingerprint(tensors):
    h = hashlib.sha256()
    count = 0
    size = 0
    for key, x in tensors:
        t = x.detach().cpu().contiguous()
        h.update(str((key, tuple(t.shape), t.dtype)).encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy())
        count += 1
        size += t.nbytes
    return {"tensors": count, "bytes": size, "digest": h.hexdigest()}


def snapshot(arm, held, ref):
    job.audit.check(arm)
    assert arm.history == ref["history"]["B"][: arm.cursor]
    score = job.audit.measure(arm.fn, held)
    assert score == next(
        r["native"] for r in ref["rows"] if r["arm"] == "B" and r["step"] == arm.cursor
    )
    job.audit.check(arm)
    writers = arm.opt.writers
    excluded = {id(p) for p, _ in writers}
    return {
        "step": arm.cursor,
        "score": score,
        "state": fingerprint(sorted(state.named(arm).items())),
        "rng": fingerprint([("cpu", torch.get_rng_state()), ("cuda", arm.rng)]),
        "parameters": fingerprint(
            (k, p) for k, p in arm.model.named_parameters() if id(p) not in excluded
        ),
        "layouts": fingerprint(
            ((i, j), t)
            for i, (_, w) in enumerate(writers)
            for j, t in enumerate(w.layouts)
        ),
    }


def layer_arm(a, ids):
    """Run the same packed harness with the router attached to each bank."""
    from rtx.experimental_e128 import E128Router

    class LayerBank(state.Bank):
        def route(self, z):
            return self.router(z)

    def build(args, key):
        model = job.job.build(args, key)
        for layer in model.layers:
            bank = layer.mlp
            assert isinstance(bank, LayerBank)
            bank.router = E128Router.from_router(bank.router)
        return model

    with (
        patch.object(job.job, "Bank", LayerBank),
        patch.object(job.job, "Update", job.packed.grouped.Update),
        patch.object(job.job, "Replay", state.CheckedReplay),
    ):
        return job.job.Arm(a, "publish", ids, model_factory=build)


def worker(board, folder, resume, layer_router=False):
    opt = job.OPTS[board]
    archive = ROOT / "depth8" / f"{opt}742.json"
    ref = read(archive)
    assert ref["device"] == str(torch.cuda.get_device_properties(0).uuid)
    assert ref["torch"] == str(torch.__version__)
    assert all(job.control.signature(Path(p)) == h for p, h in ref["sources"].items())
    a = job.configure(opt, 742, 93)
    a.depth = 8
    ids, _ = job.batches(job.audit.TOKENS, a)
    held = ids[a.steps :]
    ids = ids[: a.steps]
    assert job.job.digest(ids.split(64)) == ref["data"]
    assert job.job.digest([held]) == ref["validation"]
    meta = {
        "recipe": ref["recipe"],
        "archive": state.checksum(archive),
        "opt": opt,
        "seed": 742,
        "data": ref["data"],
        "validation": ref["validation"],
        "device": ref["device"],
    }

    def factory(scores, k, qb, rounds, *args, **kw):
        assert scores.shape == (32768, 128) and (k, qb, rounds) == (4, 5, 64)
        assert kw.get("stages") is None
        return deep.Checked(deep.build(scores, 4, **deep.POLICY), 4)

    path = folder / "weights.pt"
    with ExitStack() as stack:
        if not layer_router:
            stack.enter_context(patch.object(deep.hard, "HardRoutingPlan", factory))
            stack.enter_context(
                patch.object(deep.ref, "_deterministic_tie_break", deep.bounded_tie)
            )
            stack.enter_context(
                patch.object(
                    deep.BalancedRouter, "log_affinities", deep._shifted_affinity
                )
            )
        stack.enter_context(job.packed.test.setup(opt))
        arm = (
            layer_arm(a, ids) if layer_router else job.packed.create(a, ids, "grouped")
        )
        job.verify_model(arm, True)
        assert arm.init == ref["init"] and arm.replay.graph is not None
        assert len(arm.opt.writers) == 16 and isinstance(
            arm.opt, job.packed.grouped.Update
        )
        if resume:
            previous = read(folder / "original.json")
            assert previous["meta"] == meta
            digest = previous["checkpoint"]
            for _, w in arm.opt.writers:
                w.next.mul_(0.01)
            arm.advance(1)
            assert arm.opt.repaired == [(13, i) for i in range(16)]
            for tag, code in (
                (meta, "invalid"),
                ({**meta, "recipe": {**meta["recipe"], "pools": 1}}, digest),
            ):
                try:
                    state.restore_boundary(path, arm, tag, code)
                except ValueError as ex:
                    assert str(ex) == (
                        "Checkpoint bytes changed"
                        if tag == meta
                        else "Checkpoint recipe mismatch"
                    )
                else:
                    raise AssertionError("Invalid restart accepted")
            state.restore_boundary(path, arm, meta, digest)
        else:
            arm.advance(CUT - arm.cursor)
            job.audit.check(arm)
            digest = state.save_boundary(path, arm, meta)
        assert arm.cursor == CUT
        snapshots = []
        for end in [CUT, END]:
            if arm.cursor < end:
                arm.advance(end - arm.cursor)
            record = snapshot(arm, held, ref)
            if resume:
                expected = previous["snapshots"][len(snapshots)]
                for k, v in record.items():
                    assert v == expected[k], (end, k, expected[k], v)
            snapshots.append(record)
            print(opt, "resume", resume, "verified", end, record["score"], flush=True)
    return {
        "pid": os.getpid(),
        "snapshots": snapshots,
        "meta": meta,
        "checkpoint": digest,
        "size": path.stat().st_size,
    }


def run(board, out, layer_router=False):
    with TemporaryDirectory(dir=out.parent) as scratch:
        folder = Path(scratch)
        runs = []
        for name in ("original", "restored"):
            path = folder / f"{name}.json"
            subprocess.run(
                [
                    sys.executable,
                    "-P",
                    "-m",
                    "benchmarks.check_deep_e128_restart",
                    str(board),
                    str(path),
                    "--worker",
                    name,
                    *(
                        ["--layer-router"]
                        if layer_router and name == "restored"
                        else []
                    ),
                ],
                check=True,
            )
            runs.append(read(path))
        assert runs[0]["pid"] != runs[1]["pid"]
        assert all(runs[0][k] == runs[1][k] for k in runs[0] if k != "pid")
        sources = [__file__, state.__file__, job.packed.grouped.__file__]
        if layer_router:
            sources.extend(
                ["rtx/experimental_e128.py", "rtx/experimental_parallel_qb.py"]
            )
        return {
            "runs": runs,
            "restored_router": "layer" if layer_router else "benchmark",
            "forced_repairs": 16,
            "sources": {Path(p).name: state.checksum(p) for p in sources},
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    p.add_argument("out", type=Path)
    p.add_argument("--worker", choices=("original", "restored"))
    p.add_argument(
        "--layer-router",
        action="store_true",
        help="Restore the benchmark checkpoint with a layer-local E128Router",
    )
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    if args.worker:
        job.control.settings()
        with (
            torch._dynamo.config.patch(recompile_limit=96),
            torch.cuda.stream(torch.cuda.Stream()),
        ):
            result = worker(
                args.board,
                args.out.parent,
                args.worker == "restored",
                args.layer_router,
            )
    else:
        result = run(args.board, args.out, args.layer_router)
    with args.out.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
