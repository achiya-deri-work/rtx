"""Matched masked TinyStories training with fixed windows or document boundaries.

Use the directory written by train_packed_1b.prepare() as --work. Run each
layout on one device with RTX_ROUTING_HARD_CACHE_ENTRIES=32. The corrupted
IDs, target positions and labels are read unchanged in both arms.
"""

import argparse
import json
import math
import time
from dataclasses import replace
from pathlib import Path
from types import MethodType

import numpy as np
import torch
from torch.nn import functional as F

from rtx.routing import SinkhornKernelConfig
from rtx.routing_workspace import serial_routing_workspace

from . import train_packed_batch as batch
from .profile_packed_batch import full_attention
from .train_packed_batch import ARM, base

SIZE = 4 * base.T
BOUND = 4608
LAYOUTS = ("fixed", "story")


def boundaries(raw, size, layout):
    """Terminate a story after its separator, including at a batch edge."""
    if (
        layout not in LAYOUTS
        or size <= 0
        or size % 512
        or raw.ndim != 1
        or not len(raw)
        or len(raw) % size
    ):
        raise ValueError("Expected complete batches with one slot per 512 tokens")
    offsets = np.full((len(raw) // size, size // 512 + 1), size, dtype=np.int32)
    offsets[:, 0] = 0
    if layout == "fixed":
        offsets[:] = np.arange(0, size + 1, 512)
    else:
        for out, tokens in zip(offsets, raw.reshape(-1, size), strict=True):
            ends = np.flatnonzero(tokens[:-1] == 256) + 1
            if len(ends) >= len(out) - 1:
                raise ValueError("Too many stories for graph slot count")
            out[1 : 1 + len(ends)] = ends
    if np.diff(offsets).max() > BOUND:
        raise ValueError("Increase the common attention bound")
    return offsets


def describe(cu):
    lengths = np.diff(cu).astype(np.int64)
    slots = (lengths > 0).sum(1)
    return {
        "sha256": base.digest(cu),
        "sequences": int(slots.sum()),
        "min_slots": int(slots.min()),
        "max_slots": int(slots.max()),
        "lengths": np.percentile(lengths[lengths > 0], [0, 50, 95, 99, 100]).tolist(),
        "pairs": int((lengths**2).sum()),
    }


class Tables:
    """Update offsets and FP32 RoPE in place without changing graph addresses."""

    def __init__(self, offsets):
        self.indices = torch.arange(int(offsets[-1]), dtype=torch.int32, device="cuda")
        phase = torch.arange(BOUND, device="cuda").float()[:, None] * (
            10000.0 ** (-torch.arange(32, device="cuda").float() / 32)
        )
        self.lut = (phase.sin(), phase.cos())
        self.args = (
            torch.empty_like(offsets),
            *(x.new_empty((len(self.indices), 32)) for x in self.lut),
        )
        self.set(offsets)

    def set(self, offsets):
        cu, sin, cos = self.args
        cu.copy_(offsets)
        row = torch.searchsorted(cu[1:], self.indices, right=True, out_int32=True)
        pos = self.indices - cu.index_select(0, row)
        for lut, dest in zip(self.lut, (sin, cos), strict=True):
            torch.index_select(lut, 0, pos, out=dest)


def score_sums(model, h, idx, labels):
    """Unnormalized metrics for a pool, with and without separator targets."""
    hidden = model.norm(h.index_select(0, idx).float()).bfloat16()
    logits = F.linear(hidden, model.embed.weight[:257]).float()
    loss = F.cross_entropy(logits, labels, reduction="none")
    hit = logits.argmax(1) == labels
    byte = labels != 256
    return torch.stack(
        (loss.sum(), hit.sum(), (loss * byte).sum(), (hit & byte).sum(), byte.sum())
    )


def validation(model, val, layouts, folder):
    tables = Tables(layouts["fixed"][0])
    args = [x[0].long().clone() for x in val]

    def score():
        ids, idx, labels = args
        h = model.embed(ids)
        for layer in model.layers:
            h = layer(h, *tables.args)
        return score_sums(model, h, idx, labels)

    with torch.no_grad(), torch.random.fork_rng(devices=[0]):
        score()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            result = score()
        for layout in ("fixed", "story", "fixed"):
            tables.set(layouts[layout][0])
            expected = score()
            graph.replay()
            torch.testing.assert_close(result, expected, rtol=1e-6, atol=0)

    @torch.no_grad()
    def validate(step):
        with torch.random.fork_rng(devices=[0]):
            for layout, cu in layouts.items():
                metrics = []
                for i in range(len(cu)):
                    tables.set(cu[i])
                    for arg, column in zip(args, val, strict=True):
                        arg.copy_(column[i])
                    graph.replay()
                    metrics.append(result.clone())
                loss, hits, b_loss, b_hits, count = torch.stack(metrics).sum(0).tolist()
                n = val[2].numel()
                base.log(
                    folder,
                    event="validation",
                    step=step,
                    tokens=step * SIZE,
                    layout=layout,
                    val_loss=loss / n,
                    val_accuracy=hits / n,
                    targets=n,
                    byte_targets=int(count),
                    byte_loss=b_loss / count,
                    byte_accuracy=b_hits / count,
                )

    return validate


def configure(model):
    """Use the same calibrated wide schedules in both training arms."""
    plan = tuple(batch.mx.native_plan(64, True, hq=16, hk=16, batch=100, bound=BOUND))
    for layer in model.layers:
        router = layer.ffn.router
        router.sinkhorn_history = "factors"
        router.routing_scope = "sequence_sinkhorn_pooled"
        transport = SinkhornKernelConfig(256, 1, 8)
        router._pooled_plans[(0, SIZE, 100, True)] = replace(
            router.config, forward=transport, backward=transport
        )
        layer.ragged_bound = BOUND
        layer.plan = plan
        layer.attention = MethodType(full_attention, layer)
    return plan, transport


def prepare_training(model, opt, tables, data, folder):
    x = torch.randn(
        SIZE, base.D, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    for layer in model.layers:
        opt.autotune_(lambda layer=layer, x=x: layer(x, *tables.args))
    del x
    base.write(
        folder / "plans.json",
        {
            "training": opt.tuning_results,
            "gram": opt.gram_results,
            "muon": opt.muon_results,
            "storage": opt.packed_weights(),
        },
    )

    def objective(ids, idx, labels):
        h = model.embed(ids)
        for layer in model.layers:
            h = layer(h, *tables.args)
        return base.head(model, h, idx, labels)

    compiled = torch.compile(
        objective, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
    )
    apply = base.capture_training(opt, compiled, data)
    return apply, compiled


def run(a):
    folder = a.root / a.layout
    folder.mkdir(parents=True)
    meta = json.loads((a.work / "common.json").read_text())
    assert tuple(meta["spec"]) == tuple(base.SPEC) and meta["steps"] == base.STEPS
    raw = np.load(base.CORPUS, mmap_mode="r")
    train_raw, val_raw = raw[: base.STEPS * base.T], raw[-base.VAL * base.T :]
    assert base.digest(train_raw) == meta["train"]["raw"]
    assert base.digest(val_raw) == meta["val"]["raw"]
    assert 0 < a.steps <= batch.TOKENS // SIZE
    offsets = boundaries(train_raw[: a.steps * SIZE], SIZE, a.layout)
    heldout = {layout: boundaries(val_raw, base.T, layout) for layout in LAYOUTS}
    data = batch.rebatch(base.inputs(a.work, meta, "train", host=True), 2048)
    val = base.inputs(a.work, meta, "val")
    model = base.build(ARM)
    state = torch.load(
        a.work / "init.pt", map_location="cpu", weights_only=True, mmap=True
    )
    model.load_state_dict(state, strict=True)
    assert base.digest(*model.state_dict().values()) == meta["init"]
    del state
    plan, transport = configure(model)
    manifest = {
        "source": meta,
        "layout": a.layout,
        "arm": ARM,
        "steps": a.steps,
        "tokens": a.steps * SIZE,
        "batch_tokens": SIZE,
        "targets": a.steps * data[2].shape[1],
        "inputs": base.digest(*(x[: a.steps] for x in data)),
        "train": describe(offsets),
        "validation": {k: describe(v) for k, v in heldout.items()},
        "lr": 3e-4,
        "seed": 933,
        "attention": plan,
        "bound": BOUND,
        "transport": repr(transport),
        "revision": a.revision,
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
    }
    base.write(folder / "manifest.json", manifest)
    base.log(folder, event="verified", **manifest)
    cu = torch.from_numpy(offsets).cuda()
    tables = Tables(cu[0])
    opt = base.bind(model, ARM, a.root, saved_input="token")
    apply, _compiled = prepare_training(model, opt, tables, data, folder)
    torch.manual_seed(933)
    validate = validation(
        model, val, {k: torch.from_numpy(v).cuda() for k, v in heldout.items()}, folder
    )
    validate(0)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    window = []
    with (folder / "steps.csv").open("x", buffering=1) as f:
        print("step,tokens,loss,accuracy,norm,clip,seconds,repairs,pairs", file=f)
        for step in range(1, a.steps + 1):
            t0 = time.perf_counter()
            tables.set(cu[step - 1])
            metrics = apply(data, step - 1)
            opt.step(max_grad_norm=1.0)
            values = torch.cat(
                (metrics, opt.last_grad_norm.view(1), opt._clip.view(1))
            ).tolist()
            elapsed = time.perf_counter() - t0
            if not all(map(math.isfinite, values)):
                raise FloatingPointError((step, values))
            if step == 1:
                opt.capture_step_()
            else:
                window.append(elapsed)
            pairs = int((np.diff(offsets[step - 1]).astype(np.int64) ** 2).sum())
            print(
                step,
                step * SIZE,
                *values,
                elapsed,
                opt.expert_repairs,
                pairs,
                sep=",",
                file=f,
            )
            if step == 1 or step % 50 == 0 or step == a.steps:
                base.log(
                    folder,
                    event="train",
                    step=step,
                    tokens=step * SIZE,
                    loss=values[0],
                    accuracy=values[1],
                    norm=values[2],
                    clip=values[3],
                    repairs=opt.expert_repairs,
                    tok_s=SIZE * len(window) / sum(window) if window else None,
                    peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                )
                window.clear()
            if step % 75 == 0 or step == a.steps:
                validate(step)
    if a.save:
        base.save_checkpoint(folder, model, opt, a.steps, ARM, a.work)
    base.write(
        folder / "done.json",
        {
            "steps": a.steps,
            "tokens": a.steps * SIZE,
            "elapsed": time.perf_counter() - start,
            "checkpoint": a.save,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layout", choices=LAYOUTS)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--steps", type=int, default=batch.TOKENS // SIZE)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    torch._dynamo.config.recompile_limit = 128
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), serial_routing_workspace():
        run(args)
