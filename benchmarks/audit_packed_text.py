"""Measure the actual pooled assignments of one restored TinyStories model."""

import argparse
import json
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from rtx.routing import BalancedRouter
from rtx.routing_workspace import serial_routing_workspace

from .train_packed_text import (
    ARM,
    LAYOUTS,
    SIZE,
    Tables,
    base,
    batch,
    boundaries,
    configure,
    prepare_training,
    score_sums,
)


def retained_rows(prob, route):
    """Return selected and greedy mass and assignment overlap for each token."""
    n, e = prob.shape
    k = route.inverse.shape[1]
    capacity = n * k // e
    if route.expert_ids.shape != (e, capacity):
        raise ValueError("Expected an exactly divisible quota")
    ids = route.inverse.long() // capacity
    tokens = torch.arange(n, device=prob.device)[:, None]
    # Verify the real assignments from the FFN, including the inverse map.
    torch._assert_async((ids.sort(1).values.diff(dim=1) > 0).all())
    torch._assert_async(
        (route.expert_ids.flatten()[route.inverse.long()] == tokens).all()
    )
    torch._assert_async((torch.bincount(ids.flatten(), minlength=e) == capacity).all())
    best, greedy = prob.topk(k, dim=1)
    overlap = (ids[:, :, None] == greedy[:, None, :]).any(dim=2).float().mean(1)
    return torch.stack((prob.gather(1, ids).sum(1), best.sum(1), overlap), 1)


def aggregate(values, lengths):
    selected, best, overlap = values.astype(np.float64).T
    if not (
        np.isfinite(values).all()
        and (best > 0).all()
        and (selected <= best + 1e-5).all()
    ):
        raise ValueError("Invalid retained mass")
    ratios = selected / best
    lengths = np.asarray(lengths).reshape(-1)
    lengths = lengths[lengths > 0]
    assert lengths.sum() == len(ratios)
    seq = np.add.reduceat(ratios, lengths.cumsum() - lengths) / lengths
    return {
        "tokens": len(best),
        "sequences": len(seq),
        "mass": float(selected.sum() / best.sum()),
        "mean": float(ratios.mean()),
        "p1": float(np.percentile(ratios, 1)),
        "p5": float(np.percentile(ratios, 5)),
        "under90": float(np.mean(ratios < 0.9)),
        "overlap": float(overlap.mean()),
        "sequence_p1": float(np.percentile(seq, 1)),
        "worst_seq": float(seq.min()),
    }


@torch.no_grad()
def measure(model, data, offsets):
    """Observe the exact pre-selection probabilities and returned token map."""
    original = BalancedRouter._assign_pool
    rows = []

    def observe(router, logp, token, real_tokens, prob=None, **kwargs):
        route = original(router, logp, token, real_tokens, prob, **kwargs)
        assert len(prob) == real_tokens
        rows.append(retained_rows(prob, route))
        return route

    tables = Tables(torch.from_numpy(offsets[0]).cuda())
    metrics = []
    with patch.object(BalancedRouter, "_assign_pool", observe):
        for cu, ids, idx, labels in zip(offsets, *data, strict=True):
            tables.set(torch.from_numpy(cu).cuda())
            h = model.embed(ids.long())
            for layer in model.layers:
                h = layer(h, *tables.args)
            metrics.append(score_sums(model, h, idx.long(), labels.long()))
    pools = torch.stack(metrics).cpu().double().numpy()
    loss, hits, byte_loss, byte_hits, count = pools.sum(0).tolist()
    assert len(rows) == len(offsets) * base.DEPTH
    values = torch.stack(rows).view(len(offsets), base.DEPTH, -1, 3).cpu().numpy()
    lengths = np.diff(offsets)
    return {
        "val_loss": loss / data[-1].numel(),
        "val_accuracy": hits / data[-1].numel(),
        "byte_loss": byte_loss / count,
        "byte_accuracy": byte_hits / count,
        "byte_pools_loss_hits_count": pools[:, 2:].tolist(),
        "overall": aggregate(
            values.reshape(-1, 3), np.repeat(lengths, base.DEPTH, axis=0)
        ),
        "layers": [
            aggregate(v.reshape(-1, 3), lengths) for v in values.transpose(1, 0, 2, 3)
        ],
    }


@torch.enable_grad()
def paired_timing(a, model, opt, meta):
    """Time both layouts on every selected source batch, without an update."""
    root = a.run / "timing"
    root.mkdir(exist_ok=True)
    raw = np.load(base.CORPUS, mmap_mode="r")[: base.STEPS * base.T]
    assert base.digest(raw) == meta["train"]["raw"]
    data = batch.rebatch(base.inputs(a.work, meta, "train", host=True), 2048)
    cu = {
        k: torch.from_numpy(boundaries(raw[: batch.TOKENS], SIZE, k)).cuda()
        for k in LAYOUTS
    }
    tab = Tables(cu["fixed"][0])
    apply, _compiled = prepare_training(model, opt, tab, data, root)
    # Stratify by logical pair count. Randomize the order to decouple it from heat.
    pairs = cu["story"].long().diff(dim=1).square().sum(1).cpu().numpy()
    order = np.argsort(pairs)
    indices = order[((np.arange(64) + 0.5) * len(pairs) / 64).astype(int)]
    np.random.default_rng(742).shuffle(indices)
    rows = []
    for i, idx in enumerate([*indices[:4], *indices]):
        # Four 16-pair blocks. Repeat ABBABAAB in the outer blocks and
        # BAABABBA in the inner two to counterbalance order and drift.
        block = (i - 4) // 16
        if i in (20, 36, 52):
            time.sleep(4)
        forward = (i % 4 in (0, 3)) != (block in (1, 2))
        layouts = LAYOUTS if forward else LAYOUTS[::-1]
        rng = torch.cuda.get_rng_state()
        row = {"index": int(idx), "first": layouts[0], "pairs": int(pairs[idx])}
        for name in layouts:
            torch.cuda.set_rng_state(rng)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            tab.set(cu[name][idx])
            loss, acc = apply(data, int(idx)).tolist()
            row[name + "_ms"] = 1000 * (time.perf_counter() - t0)
            if not np.isfinite(loss + acc):
                raise ValueError("Nonfinite training metric")
        if i >= 4:
            rows.append(row)
    base.write(a.out.with_suffix(".timing.json"), rows)
    print(
        "F+B ms",
        {k: np.mean([r[k + "_ms"] for r in rows]) for k in LAYOUTS},
        flush=True,
    )


@torch.no_grad()
def run(a):
    info = json.loads((a.run / "manifest.json").read_text())
    meta = info["source"]
    assert info["arm"] == ARM and meta["spec"] == list(base.SPEC)
    raw = np.load(base.CORPUS, mmap_mode="r")[-base.VAL * base.T :]
    assert base.digest(raw) == meta["val"]["raw"]
    val = base.inputs(a.work, meta, "val")
    model = base.build(ARM)
    configure(model)
    opt = base.bind(model, ARM, a.run.parent, saved_input="token")
    state = torch.load(
        a.run / "checkpoint.pt", map_location="cpu", mmap=True, weights_only=True
    )
    assert (state["arm"], state["init"], state["step"]) == (
        ARM,
        meta["init"],
        info["steps"],
    )
    for key, p in model.named_parameters():
        if p not in opt._slots:
            p.copy_(state["ordinary"][key])
    opt.load_state_dict(state["optimizer"])
    del state
    report = {"trained": info["layout"], "steps": info["steps"], "results": {}}
    for size, data in ((base.T, val), (SIZE, batch.rebatch(val, 2048, base.VAL))):
        for layout in LAYOUTS:
            cu = boundaries(raw, size, layout)
            result = measure(model, data, cu)
            key = f"{layout}_{size}"
            print(
                key,
                result["val_loss"],
                result["val_accuracy"],
                result["overall"],
                flush=True,
            )
            report["results"][key] = result
    base.write(a.out, report)
    if a.paired:
        paired_timing(a, model, opt, meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--paired", action="store_true")
    args = parser.parse_args()
    torch._dynamo.config.recompile_limit = 128
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), serial_routing_workspace():
        run(args)
