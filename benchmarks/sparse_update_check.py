"""Compare graph-captured expert updates against fused PyTorch AdamW."""

import copy
import json
import sys
from pathlib import Path

import torch

from benchmarks.sparse_update import CompactTrainer, FusedTrainer
from benchmarks.train_moe_convergence import Trainer


def main(output, cls=FusedTrainer, precision="nvfp4"):
    torch.manual_seed(731)
    model = torch.nn.Module()
    block = torch.nn.Module()
    block.precision = precision
    for name, shape in (("gu", (2048, 768)), ("down", (768, 256))):
        setattr(
            block,
            name,
            torch.nn.Parameter((0.02 * torch.randn(*shape, device="cuda")).bfloat16()),
        )
    model.blocks = torch.nn.ModuleList([block])
    model.norm = torch.nn.Parameter(torch.ones(768, device="cuda"))
    a, b = Trainer(model), cls(copy.deepcopy(model))
    for tr in (a, b):
        for p in tr.params:
            p.grad = torch.zeros_like(p)
        tr.publish_gradients()
        tr.prepare_update()
        tr.reset_optimizer()
    summary = []
    for step in range(32):
        for p, q in zip(a.params, b.params, strict=True):
            p.grad.normal_(std=0.01 if step % 2 else 0.0001)
            q.grad.copy_(p.grad)
        for tr in (a, b):
            tr.lr.fill_(0.00035 * (1.0 - step / 40))
            tr.publish_gradients()
            tr.update_graph.replay()
        b.check_peaks()
        # Independent compact reference. The current update consumes FP32
        # moments, then only persisted moments are rounded to BF16.
        if cls is CompactTrainer:
            for p, m in zip(a.params, a.master, strict=True):
                if p.dtype == torch.bfloat16:
                    for key in ("exp_avg", "exp_avg_sq"):
                        t = a.opt.state[m][key]
                        t.copy_(t.bfloat16())
        row = [a.norm.item(), b.norm.item()]
        for key in ("master", "exp_avg", "exp_avg_sq"):
            errors = []
            for x, y in zip(a.master, b.master, strict=True):
                u = x.detach() if key == "master" else a.opt.state[x][key]
                v = y.detach() if key == "master" else b.opt.state[y][key]
                errors.append((v.float() - u).norm() / u.norm())
                assert b.opt.state[y]["step"].item() == step + 1
            row.append(float(torch.stack(errors).max()))
        summary.append(row)
        if step in (0, 1, 31):
            print(step, row)
    Path(output).write_text(json.dumps(summary, allow_nan=False))
    return summary


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        result = main(sys.argv[1])
        assert max(max(t[2:]) for t in result) < 2e-5
