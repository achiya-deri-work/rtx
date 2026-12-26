"""Measure held-out loss and its local directional prediction after matched updates."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from . import tail_loss_products as edges

s = edges.states
h, job, study = s.h, s.job, s.study
DEST = study.ROOT / "step_loss"
BATCHES = 4
DRAWS = 2
PROBES = 4


def source():
    return sha256(
        Path(__file__).read_bytes()
        + Path(edges.__file__).read_bytes()
        + s.source().encode()
    ).hexdigest()


def fresh():
    a = study.CONFIG
    data = np.load(job.TOKENS, mmap_mode="r")
    width = a.batch * (a.seq + 1)
    start = width * (a.steps + 1000)
    end = start + width * len(s.STEPS) * (BATCHES - 1 + PROBES)
    if end > len(data) - width * job.eden_matrix.HOLDOUT:
        raise ValueError("Missing independent byte windows")
    return torch.tensor(data[start:end].astype(np.int64), device="cuda").view(
        len(s.STEPS), -1, a.batch, a.seq + 1
    )


def step(model, masters, opt, t, case):
    model.train()
    study.common(model, False)
    model.zero_grad(set_to_none=True)
    with edges.policy(model, case):
        loss, _ = job.metrics(model, t)
        loss.backward()
    params = list(model.parameters())
    for param, m in zip(params, masters, strict=True):
        m.grad = param.grad.float()
    norm = torch.nn.utils.clip_grad_norm_(masters, 1.0, foreach=True)
    opt.step()
    with torch.no_grad():
        torch._foreach_copy_(params, masters)
    return loss.detach(), norm


def evaluate(model, probes, want_grad):
    study.common(model, True)
    model.eval()
    losses = []
    if want_grad:
        model.zero_grad(set_to_none=True)
        g = [torch.zeros_like(p, dtype=torch.float32) for p in model.parameters()]
    with torch.set_grad_enabled(want_grad):
        for t in probes:
            loss, _ = job.metrics(model, t)
            losses.append(loss.detach())
            if want_grad:
                parts = torch.autograd.grad(loss, list(model.parameters()))
                torch._foreach_add_(g, parts, alpha=1 / len(probes))
    return torch.stack(losses), g if want_grad else None


def flatten(params):
    return torch.cat([x.detach().flatten() for x in params]).float()


def run_snapshot(folder, seed, n, ids, extra, model, masters, opt, ts, checks):
    data = torch.load(folder / f"{n}.pt", map_location="cpu", weights_only=True)
    state = [t.cuda() for t in data["state"]]
    if any(
        (x.shape, x.dtype) != (y.shape, y.dtype) for x, y in zip(ts, state, strict=True)
    ):
        raise ValueError("State layout mismatch")

    def restore(rng):
        with torch.no_grad():
            torch._foreach_copy_(ts, state)
        torch.cuda.set_rng_state(rng)

    restore(data["rng"])
    if s.checksum(ts) != checks["before"]:
        raise ValueError("Bad snapshot")
    pre = flatten(model.parameters())
    pre_master = flatten(masters)
    probes = extra[-PROBES:]
    init, _ = evaluate(model, probes, False)
    rows = []
    for batch, t in enumerate([ids[n], *extra[: BATCHES - 1]]):
        for draw in range(DRAWS):
            if draw == 0 and batch == 0:
                rng = data["rng"]
            else:
                torch.cuda.manual_seed(seed * 100000 + n * 10 + batch * DRAWS + draw)
                rng = torch.cuda.get_rng_state()
            for case in edges.CASES:
                restore(rng)
                loss, norm = step(model, masters, opt, t, case)
                after = torch.cuda.get_rng_state()
                if (
                    case == "nv"
                    and (batch, draw) == (0, 0)
                    and s.checksum(ts) != checks["after"]
                ):
                    raise ValueError(("Different from original next step", seed, n))
                scores, grad = evaluate(model, probes, case == "nv")
                visible = flatten(model.parameters())
                master = flatten(masters)
                if case == "nv":
                    end = after
                    baseline_loss = loss
                    ref = scores
                    direction = flatten(grad)
                    baseline = visible
                    baseline_master = master
                    length = (baseline - pre).norm()
                    master_length = (baseline_master - pre_master).norm()
                if not after.equal(end) or not after.equal(torch.cuda.get_rng_state()):
                    raise ValueError(("Random offsets", case))
                if case.endswith(("_dx", "_dw")) and not loss.equal(baseline_loss):
                    raise ValueError(("Changed forward", case))
                d = visible - baseline
                change = scores - ref
                values = torch.stack(
                    [
                        loss,
                        norm,
                        scores.mean(),
                        (scores - init).mean(),
                        change.mean(),
                        torch.dot(direction, d),
                        d.norm() / length,
                        (master - baseline_master).norm() / master_length,
                        *change,
                    ]
                )
                if not torch.isfinite(values).all():
                    raise ValueError(("Nonfinite", case))
                fields = [
                    "train_loss",
                    "norm",
                    "probe_loss",
                    "step_effect",
                    "actual",
                    "linear",
                    "rel_visible",
                    "rel_master",
                    *(f"probe{i}" for i in range(PROBES)),
                ]
                rows.append(
                    {
                        "batch": batch,
                        "draw": draw,
                        "case": case,
                        **dict(zip(fields, values.tolist(), strict=True)),
                    }
                )
            print("checked", seed, n, batch, draw, flush=True)
    return rows


def run(root, out, seed, ids, new):
    folder = root / str(seed)
    info = json.loads((folder / "manifest.json").read_text())
    ref = s.first.policy.control(study.ROOT, "pre", seed)
    if (
        info["source"],
        info["seed"],
        info["final"],
        job.board(),
        job.digest([ids[: study.CONFIG.steps]]),
    ) != (s.source(), seed, ref["final"], ref["board"], ref["tokens"]):
        raise ValueError("Unmatched snapshot")
    model = study.build("pre", 16, seed)
    masters = [p.detach().float().clone().requires_grad_() for p in model.parameters()]
    opt = h.heads(model, masters)
    # Initialize all lazy state before restoring masters, moments and step counters.
    step(model, masters, opt, ids[0], "nv")
    ts = s.tensors(model, masters, opt)
    for n, extra in zip(s.STEPS, new, strict=True):
        checks = info["checks"][str(n)]
        meta = {
            "source": source(),
            "seed": seed,
            "step": n,
            "checks": checks,
            "fresh": job.digest([extra]),
            "train": job.digest([ids[n]]),
            "board": job.board(),
        }
        dest = out / f"{seed}-{n}.json"
        if dest.exists():
            if json.loads(dest.read_text())["meta"] != meta:
                raise ValueError("Earlier run differs")
            continue
        rows = run_snapshot(
            folder, seed, n, ids, extra, model, masters, opt, ts, checks
        )
        with dest.open("x") as f:
            f.write(
                json.dumps({"meta": meta, "rows": rows}, allow_nan=False, indent=1)
                + "\n"
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("states", type=Path)
    p.add_argument("--out", type=Path, default=DEST)
    p.add_argument("--shard", type=int, choices=(0, 1), required=True)
    a = p.parse_args()
    study.tail_grid.setup()
    a.out.mkdir(parents=True, exist_ok=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        ids = job.eden_matrix.make_ids(study.CONFIG, job.TOKENS, False)
        new = fresh()
        for seed in study.SEEDS[a.shard :: 2]:
            run(a.states, a.out, seed, ids, new)
