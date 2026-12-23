"""Hold fused NVFP4 SiTU forward fixed while varying gradient arithmetic."""

import argparse
import json
import time
from pathlib import Path
from statistics import median

import torch

from rtx._nvfp4_mlp_reference import quant4, situ
from rtx.experimental_ms_eden_mlp import DEFAULT, forward_config, ms_eden_mlp
from rtx.fp4_mlp import nvfp4_mlp

ORDERS = ("ABBABAAB", "BAABABBA", "BAABABBA", "ABBABAAB")


@torch.no_grad()
def reference(x, gu, down, dy):
    # Differentiate at the same quantized forward projection, keeping the
    # STE operands uncompressed. This isolates backward arithmetic.
    c = DEFAULT.gate_up
    p = (
        quant4(x, c, c.x_scale_region_rows)
        @ quant4(gu, c, c.weight_scale_region_rows).T
    )
    h, dg, du = situ(*p.chunk(2, -1), DEFAULT)
    dh = (dy.float() @ down.float()).bfloat16().float()
    dp = torch.cat([dh * dg, dh * du], 1).bfloat16().float()
    return dp @ gu.float(), dp.T @ x.float(), dy.float().T @ h.bfloat16().float()


def metrics(grads, ref):
    def compare(a, b):
        a, b = a.float().flatten(), b.float().flatten()
        return {
            "rel_l2": ((a - b).norm() / b.norm()).item(),
            "cos": torch.nn.functional.cosine_similarity(a, b, dim=0).item(),
        }

    return {
        k: compare(a, b)
        for k, a, b in zip(
            ("dx", "gate", "up", "down"),
            (grads[0], *grads[1].chunk(2), grads[2]),
            (ref[0], *ref[1].chunk(2), ref[2]),
            strict=True,
        )
    }


def capture(fn, args, dy):
    fn = torch.compile(
        fn, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
    )
    for _ in range(3):
        torch.autograd.grad(fn(*args), args, dy)
    f, b = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    stream = torch.cuda.current_stream()
    with torch.cuda.graph(f, stream=stream):
        y = fn(*args)
    with torch.cuda.graph(b, stream=stream):
        g = torch.autograd.grad(y, args, dy)
    return f, b, y, g


def compare(m, k, h):
    torch.manual_seed(1234)

    def rand(*shape, std=1.0):
        return torch.randn(*shape, device="cuda").mul_(std).bfloat16()

    args = [
        z.requires_grad_()
        for z in (rand(m, k), rand(2 * h, k, std=0.02), rand(k, h, std=0.02))
    ]
    dy = rand(m, k, std=0.01)
    config = forward_config(h)
    arms = {
        "A": capture(lambda *a: nvfp4_mlp(*a, config=config), args, dy),
        "B": capture(ms_eden_mlp, args, dy),
    }
    checks = []
    for i in range(4):
        if i:
            with torch.no_grad():
                args[0].normal_()
                dy.normal_(std=0.01)
        ref = reference(*args, dy)
        for f, b, _, _ in arms.values():
            f.replay()
            b.replay()
        assert torch.equal(arms["A"][2], arms["B"][2])
        checks.append({a: metrics(v[3], ref) for a, v in arms.items()})
    old = arms["B"][3][0].clone()
    arms["B"][0].replay()
    arms["B"][1].replay()
    assert not torch.equal(old, arms["B"][3][0]), "RNG frozen on replay"
    groups = []
    for i, order in enumerate(("AB" * 4, *ORDERS)):
        if i > 1:
            time.sleep(4)
        rows = []
        for label in order:
            f, b, _, _ = arms[label]
            events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
            events[0].record()
            f.replay()
            events[1].record()
            b.replay()
            events[2].record()
            events[2].synchronize()
            rows.append(
                (
                    label,
                    *[
                        events[p].elapsed_time(events[q])
                        for p, q in ((0, 1), (1, 2), (0, 2))
                    ],
                )
            )
        if i:
            groups.append(rows)
    summary = {
        a: [
            median(row[j] for g in groups for row in g if row[0] == a)
            for j in (1, 2, 3)
        ]
        for a in arms
    }
    print((m, k, h), summary, checks[-1], flush=True)
    return {"shape": (m, k, h), "ms": summary, "groups": groups, "checks": checks}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    opts = p.parse_args()
    report = {
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "A": "MXFP8",
        "B": "MS-EDEN NVFP4",
        "cases": [],
    }
    with torch.cuda.stream(torch.cuda.Stream()):
        for shape in ((2048, 512, 1024), (8192, 768, 1536), (8192, 1024, 2560)):
            report["cases"].append(compare(*shape))
            opts.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
