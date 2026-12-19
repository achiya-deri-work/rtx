"""Batch scaling of whole-model MXFP8 errors at a fixed trained byte-MLM checkpoint."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from benchmarks.study_bidi_gradients import optimizer
from benchmarks.study_bidi_numerics import assign, restore
from benchmarks.train_byte_attention import IGNORE
from benchmarks.train_decoder import _atomic_json, _sha256


def combine(left, right):
    """Combine per-target mean gradients, weighting by the actual target counts."""
    n, a = left
    m, b = right
    return n + m, {k: torch.lerp(a[k], b[k], m / (n + m)) for k in a}


def stats(x, y):
    return torch.stack(((x - y).norm(), y.norm(), x.norm(), x @ y)).double()


class Replay:
    """Reset FP32 weights, moments and counters before each real fused AdamW step."""

    def __init__(self, model, saved):
        self.params = list(model.parameters())
        self.opt = optimizer(model, saved)
        self.original = [x.detach().clone() for x in self.params]
        self.buffers = [self.opt.state[p][k] for k in ("exp_avg", "exp_avg_sq", "step") for p in self.params]
        self.initial = [x.clone() for x in self.buffers]
        self.grad = torch.empty(
            sum(x.numel() for x in self.params), device=self.params[0].device, dtype=torch.float32
        )
        self.pieces = self.grad.split([x.numel() for x in self.params])

    @torch.no_grad()
    def step(self, grad):
        self.grad.copy_(grad)
        for p, part in zip(self.params, self.pieces, strict=True):
            p.grad = part.view_as(p)
        torch._foreach_copy_(self.buffers, self.initial)
        norm = torch.nn.utils.clip_grad_norm_(self.params, 1.0, foreach=True)
        self.opt.step()
        update = flatten(torch._foreach_sub(self.params, self.original))
        torch._foreach_copy_(self.params, self.original)
        return update, norm


def flatten(values):
    return torch.cat([v.flatten() for v in values])


def measure(args):
    model, state, batches = restore(args.checkpoint, args.corpus)
    batches = batches[:128]
    policies = ["bf16", "panels"] + (["gain_k"] if args.gain else [])
    sizes = [1, 2, 4, 8, 16, 32]
    meta = state["meta"]
    report = {
        "meta": meta,
        "checkpoint": _sha256(args.checkpoint),
        "arm": state["arm"],
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(),
        "policies": policies,
        "groups": {size: [] for size in sizes},
    }
    replay = Replay(model, state["optimizer"])
    sums = {n: torch.zeros_like(replay.grad) for n in sizes}
    pending = {}
    for index, batch in enumerate(batches):
        ids, labels, pos, cu = (t.cuda(non_blocking=True) for t in batch)
        grads = {}
        for name in policies:
            assign(model, name)
            model.zero_grad(set_to_none=True)
            F.cross_entropy(model(ids, pos, cu), labels).backward()
            grads[name] = flatten(p.grad for p in model.parameters())
        targets = int((batch[1] != IGNORE).sum())
        group = targets, grads
        count = 1
        while True:
            targets, grads = group
            du, gn = replay.step(grads["bf16"])
            sums[count].add_(du)
            row = {"start": index + 1 - count, "targets": targets, "grad_norm": gn, "step_norm": du.norm()}
            for name in policies[1:]:
                candidate, _ = replay.step(grads[name])
                row[name] = torch.stack((stats(grads[name], grads["bf16"]), stats(candidate, du)))
            report["groups"][count].append(row)
            if count == sizes[-1]:
                break
            if count not in pending:
                pending[count] = group
                break
            group = combine(pending.pop(count), group)
            count *= 2
        if (index + 1) % 32 == 0:
            torch.cuda.synchronize()
            print(index + 1, "packs", flush=True)
    assert not pending
    report["bf16_step_spread"] = {}
    for size, rows in report["groups"].items():
        for row in rows:
            for key in ("grad_norm", "step_norm"):
                row[key] = float(row[key])
            for name in policies[1:]:
                metrics = {}
                for key, (err, ref, actual, dot) in zip(("grad", "step"), row[name].tolist(), strict=True):
                    metrics[key] = {"l2": err, "relative": err / ref, "cosine": dot / (ref * actual)}
                row[name] = metrics
        n = len(rows)
        ss = sum(r["step_norm"] ** 2 for r in rows) - float(sums[size].norm()) ** 2 / n
        report["bf16_step_spread"][size] = math.sqrt(ss / (n - 1))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gain", action="store_true")
    args = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        report = measure(args)
    _atomic_json(args.output, report)


if __name__ == "__main__":
    main()
