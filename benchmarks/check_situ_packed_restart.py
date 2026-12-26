"""Restoration and range-injection checks for the two E128 optimizers."""

import time
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from torch._inductor import config

from . import situ_packed_state as state

packed = state.study
job = packed.job
old = packed.old
control = packed.control
ROOT = packed.ROOT.parent / "restart"


@contextmanager
def setup(opt):
    vector, lanes = (8, 16) if opt == "muon" else (4, 32)
    rewrite = old.live.Matched(old.train.inline.ROLES, vector=vector, lanes=lanes)
    with (
        old.fused.install(True),
        patch.object(job, "build", old.build),
        patch.object(old.live.eden_sparse, "saved_situ_experts", old.live.saved),
        patch.object(
            old.weights, "StreamingSquareWeights", old.train.kernel.Directional
        ),
        config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False),
        control.study.scale.wide_repair_plans(),
    ):
        yield rewrite


def create(a, ids):
    with (
        patch.object(job, "Bank", state.Bank),
        patch.object(job, "Update", state.Update),
        patch.object(job, "Replay", state.CheckedReplay),
    ):
        return job.Arm(a, "publish", ids)


def verify_state(left, right):
    def arrays(arm):
        yield from state.named(arm).values()
        yield arm.rng
        for p in arm.model.parameters():
            if all(s == 0 for s in p.stride()) and p.numel() > 1:
                assert p.untyped_storage().nbytes() == p.element_size()
                yield p[(0,) * p.ndim].clone()
            else:
                yield p
        for _, w in arm.opt.writers:
            yield from w.layouts

    assert left.cursor == right.cursor and left.history == right.history
    total = 0
    for x, y in zip(arrays(left), arrays(right), strict=True):
        assert x.data_ptr() != y.data_ptr() or not x.numel()
        assert x.shape == y.shape and x.dtype == y.dtype
        assert torch.equal(
            x.reshape(-1).view(torch.uint8), y.reshape(-1).view(torch.uint8)
        )
        total += x.nbytes
    return total


def restart(a, arm, meta, scratch):
    # Use an independently warmed captured graph with different pointers.
    trial = create(a, arm.ids)
    for _, w in trial.opt.writers:
        w.next.mul_(0.01)
    trial.advance(1)
    assert trial.opt.repaired == [(13, i) for i in range(8)]
    assert not trial.opt.flags.any()
    for _, w in trial.opt.writers:
        rounded = w.master.bfloat16()
        assert torch.equal(w.outer, w.next * (1 / 768))
        assert w.next.item() == rounded.abs().amax().item()
        layouts = [t.clone() for t in w.layouts]
        w.encode(rounded)
        assert all(
            torch.equal(x.view(torch.uint8), y.view(torch.uint8))
            for x, y in zip(layouts, w.layouts, strict=True)
        )
    trial.advance(1)
    assert (
        len(trial.opt.repaired) == 8
        and torch.isfinite(torch.tensor(trial.history)).all()
    )
    try:
        trial.model.state_dict()
    except RuntimeError as e:
        assert "save_boundary" in str(e)
    else:
        raise AssertionError("Ordinary save exposed placeholders")

    torch.cuda.set_rng_state(arm.rng)
    with TemporaryDirectory(dir=scratch) as tmp:
        path = Path(tmp) / "e128.pt"
        before = time.perf_counter()
        code = state.save_boundary(path, arm, meta)
        save = time.perf_counter() - before
        for tag, expected in (({**meta, "seed": -1}, code), (meta, "invalid")):
            try:
                state.restore_boundary(path, trial, tag, expected)
            except ValueError:
                pass
            else:
                raise AssertionError("Invalid checkpoint accepted")
        before = time.perf_counter()
        state.restore_boundary(path, trial, meta, code)
        torch.cuda.synchronize()
        load = time.perf_counter() - before
        size = path.stat().st_size
    assert not trial.opt.repaired
    equal = verify_state(arm, trial)
    for n in (1, 7):
        arm.advance(n)
        trial.advance(n)
        assert equal == verify_state(arm, trial)
    result = {
        "checkpoint_bytes": size,
        "save_s": save,
        "restore_s": load,
        "sha256": code,
        "equal_bytes_per_check": equal,
        "checked_steps": [100, 101, 108],
        "forced_repairs": 8,
    }
    print("restart", a.opt, result, flush=True)
    return trial, result
