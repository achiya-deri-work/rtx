"""Strict per-step range checks and restart for the packed E128 study."""

import hashlib
import math
import os
import tempfile
from pathlib import Path

import torch

from . import compare_situ_packed_decoder as study

job = study.job


class Bank(study.PackedBank):
    def _save_to_state_dict(self, *args, **kwargs):
        raise RuntimeError(
            "Packed expert leaves contain no weights. Use save_boundary."
        )

    def _load_from_state_dict(self, *args, **kwargs):
        raise RuntimeError("Use restore_boundary on a warmed packed trainer.")


class Update(study.adapter.PackedUpdate):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Allocate each flag at a separate 16-byte aligned address before capture.
        first = self.writers[0][1].violation
        self.flags = first.new_zeros(len(self.writers), 16 // first.element_size())
        for row, (_, w) in zip(self.flags, self.writers, strict=True):
            w.violation = row[:1]
        self.repaired = []


@torch.no_grad()
def recover(writer):
    """Called after the update, before the first consumer of the new bank."""
    rounded = writer.master.bfloat16()
    top = rounded.abs().amax().float().clamp_min_(1e-20)
    if not math.isfinite(top.item()):
        raise FloatingPointError(
            "Nonfinite routed master. Restore the last checkpoint."
        )
    writer.next.copy_(top)
    torch.mul(writer.next, 1 / 768, out=writer.outer)
    writer.encode(rounded)
    writer.violation.zero_()


class CheckedReplay(job.Replay):
    def __call__(self, tokens, *, timing=None):
        result = super().__call__(tokens, timing=timing)
        opt = self.step.__self__.opt
        # One small host transfer after replay, including during warmup.
        for i, row in enumerate(opt.flags.tolist()):
            if row[0]:
                recover(opt.writers[i][1])
                opt.repaired.append((self.count, i))
        return result


def named(arm):
    opt = arm.opt
    names = {id(p): key for key, p in arm.model.named_parameters()}
    slots = {"step": opt.step, "lr": opt.lr, "rates": opt.rates}

    def add(p, **entries):
        for role, buf in entries.items():
            slots[f"{names[id(p)]}/{role}"] = buf

    for p, m in opt.ordinary:
        add(p, master=m, **opt.adam.state[m])
    for p, m, momentum, _ in opt.embedded:
        add(p, master=m, momentum=momentum)
    for p, w in opt.writers:
        add(p, master=w.master, first=w.m, outer=w.outer, pending=w.next)
        if not opt.muon:
            add(p, second=w.v)
    for key, t in arm.model.named_buffers():
        slots[f"buffer/{key}"] = t
    if {id(t) for t in opt.tensors} - {id(t) for t in slots.values()}:
        raise ValueError("Missing optimizer state")
    if len(names) != sum(k.endswith("/master") for k in slots):
        raise ValueError("Incomplete parameter map")
    return slots


def checksum(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def identity(arm, run):
    return {
        "version": 1,
        "init": arm.init,
        "muon": arm.opt.muon,
        "run": run,
        "torch": str(torch.__version__),
        "banks": [(w.mode, w.pack.panel) for _, w in arm.opt.writers],
    }


def validate(slots, cursor):
    for k, t in slots.items():
        if t.is_floating_point() and not torch.isfinite(t).all():
            raise ValueError(f"Nonfinite checkpoint field {k}")
        if (k == "step" or k.endswith("/step")) and t.item() != cursor:
            raise ValueError("Step counter mismatch")
        if k.endswith("/outer"):
            root = k.removesuffix("/outer")
            top = (
                slots[root + "/master"]
                .bfloat16()
                .abs()
                .amax()
                .float()
                .clamp_min_(1e-20)
                .item()
            )
            if (
                slots[root + "/pending"].item() != top
                or t.item() <= 0
                or top > t.item() * 1792
            ):
                raise ValueError("Inconsistent scale history")


@torch.no_grad()
def save_boundary(path, arm, run):
    path = Path(path)
    if (
        arm.opt.flags.any()
        or arm.cursor != len(arm.history)
        or arm.replay.count != arm.cursor
    ):
        raise ValueError("Expected a complete, checked update")
    slots = {k: t.detach().cpu().clone() for k, t in named(arm).items()}
    validate(slots, arm.cursor)
    state = {
        "meta": identity(arm, run),
        "slots": slots,
        "history": arm.history,
        "cursor": arm.cursor,
        "rng": arm.rng.clone(),
        "cpu_rng": torch.get_rng_state(),
        "repairs": arm.opt.repaired,
    }
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            torch.save(state, tmp)
            tmp.flush()
            os.fsync(tmp.fileno())
            digest = checksum(tmp.name)
            os.link(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    return digest


@torch.no_grad()
def restore_boundary(path, arm, run, digest):
    if checksum(path) != digest:
        raise ValueError("Checkpoint bytes changed")
    if arm.replay.graph is None or torch.cuda.current_stream() != arm.replay.stream:
        raise ValueError("Expected a warmed replay on its capture stream")
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if state["meta"] != identity(arm, run):
        raise ValueError("Checkpoint recipe mismatch")
    cursor = state["cursor"]
    if not arm.replay.warmup < cursor <= len(arm.ids) or cursor != len(
        state["history"]
    ):
        raise ValueError("Invalid data cursor")
    src = state["slots"]
    dst = named(arm)
    if src.keys() != dst.keys() or any(
        src[k].shape != t.shape or src[k].dtype != t.dtype for k, t in dst.items()
    ):
        raise ValueError("Changed optimizer layout")
    validate(src, cursor)
    for k, t in dst.items():
        t.copy_(src[k])
    for p, m in arm.opt.ordinary:
        p.copy_(m)
    for p, m, _, _ in arm.opt.embedded:
        p.copy_(m)
    for _, w in arm.opt.writers:
        w.encode(w.master.bfloat16())
    arm.opt.flags.zero_()
    arm.opt.repaired = list(state["repairs"])
    arm.rng = state["rng"].clone()
    arm.cursor = arm.replay.count = cursor
    arm.history = list(state["history"])
    torch.set_rng_state(state["cpu_rng"])
    torch.cuda.set_rng_state(arm.rng)
