"""Compare the dense Muon scheduling choices on identical FP32 updates."""

import json
import sys
from pathlib import Path
from statistics import median

import torch

from . import profile_tail_fast as perf
from . import tail_fast_muon as fast


def verify(rows, cols, count):
    def bank():
        p = [x.requires_grad_() for x in original.clone().unbind()]
        m = torch.optim.Muon(
            p,
            lr=0.0003,
            momentum=0.95,
            nesterov=True,
            ns_steps=5,
            weight_decay=0.1,
            adjust_lr_fn="match_rms_adamw",
        )
        for x, g in zip(p, grads.unbind(), strict=True):
            x.grad = g
        m.step()
        return m, p

    original = torch.randn(count, rows, cols, device="cuda") * 0.02
    grads = torch.randn_like(original)
    opts = [bank() for _ in range(3)]

    def call(i):
        if i == 0:
            perf.job.grouped.grouped_update(opts[i][0])
        else:
            fast.update(opts[i][0], fast_norm=i == 2)

    graphs = []
    for i in range(3):
        call(i)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            call(i)
        graphs.append(g)
    deltas = []
    times = [[], [], []]
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for step in range(10):
        grads.normal_().mul_(10.0 ** (step - 6))
        if step == 2:
            grads[0].zero_()
        for i in range(3)[:: 1 - 2 * (step % 2)]:
            start.record()
            graphs[i].replay()
            end.record()
            end.synchronize()
            times[i].append(start.elapsed_time(end))
        with torch.no_grad():
            ref = torch.stack(opts[0][1])
            deltas.append(
                [float((torch.stack(p) - ref).abs().max()) for _, p in opts[1:]]
            )
    return {
        "shape": [count, rows, cols],
        "ms": [median(t[2:]) for t in times],
        "deltas": deltas,
    }


if __name__ == "__main__":
    torch.manual_seed(713)
    perf.batch.study.tail_grid.setup()
    with torch.cuda.stream(torch.cuda.Stream()):
        results = []
        for args in [(64, 512, 384), (512, 512, 16), (1280, 512, 32), (512, 1280, 16)]:
            row = verify(*args)
            results.append(row)
            print("CHECK", row["shape"], row["ms"], row["deltas"][-1], flush=True)
        with Path(sys.argv[1]).open("x") as f:
            json.dump(results, f, indent=1)
