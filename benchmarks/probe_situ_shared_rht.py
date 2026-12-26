"""Isolate shared expert RHT16 weight work from the two gradient scale grids."""

import argparse
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import median

import cutlass
import torch
from cutlass import Float32, Int32, cute

from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_partner_tile import DenseJoint

from . import situ_partner_rng as rng
from .score_nvfp4_goal import quantile

SHAPES = ((768, 512), (1024, 768))
TOKENS = 32768
REPLAYS = 64
ARMS = ("fused", "resident", "separate")
ORDERS = ("ABBABAAB", "BAABABBA", "BAABABBA", "ABBABAAB")


def sources():
    paths = [
        Path(__file__),
        Path(rng.__file__),
        Path("benchmarks/situ_axis_rng.py"),
        Path("rtx/kernels/situ_partner_tile.py"),
        Path("rtx/kernels/situ_eden.py"),
        Path("rtx/experimental_situ_eden.py"),
        Path("docs/nvfp4_goal/directional/writeback/banks/shared_rht/protocol.md"),
    ]
    return {
        str(p.resolve().relative_to(Path.cwd())): hashlib.sha256(
            p.read_bytes()
        ).hexdigest()
        for p in paths
    }


@dataclass(frozen=True)
class Resident(DenseJoint):
    """Keep both gradient rounders and the activation path, omit weight CTAs."""

    @cute.jit
    def __call__(self, x, args, m: Int32, k: Int32, stream):
        blocks = (
            self.first.extra + self.second.extra + self.m2 * self.k2 // (64 * self.cols)
        )
        self.kernel(x, args, 0).launch(
            grid=(blocks, 1, 1), block=(self.threads, 1, 1), stream=stream
        )


@dataclass(frozen=True)
class Weight(DenseJoint):
    @cute.jit
    def __call__(self, x, args, m: Int32, k: Int32, stream):
        self.only_weight(x, args).launch(
            grid=(self.m1 * self.k1 // (64 * self.cols), 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def only_weight(self, x, args):
        scratch = cutlass.memory.SmemAllocator().allocate_tensor(
            Float32, cute.make_layout(64 * self.cols)
        )
        self._transpose64(
            x, args[:10], self.m1, self.k1, cute.arch.block_idx()[0], scratch, True
        )


def pair(rows, width, gate):
    def operand(m, n):
        q = torch.randint(256, (m, width // 2), device="cuda", dtype=torch.uint8)
        s = torch.randint(
            48, 80, (m, width // 16), device="cuda", dtype=torch.uint8
        ).view(torch.float8_e4m3fn)
        f = torch.full((1,), 1 / 1024 if m == rows else 1 / 16, device="cuda")
        signs = torch.rand(128, device="cuda")
        t = torch.rand((n, m // 16), device="cuda", dtype=torch.bfloat16)
        return [q, s, f, signs, t, torch.ones(1, device="cuda")]

    a, b = operand(rows, TOKENS), operand(TOKENS, rows)
    key = torch.randint(2**30, (2,), dtype=torch.int32, device="cuda")
    n = TOKENS * 768 // 16
    start, other = (
        (512 + 2 * n, 512 + 2 * n + TOKENS * 1024 // 16) if gate else (512 + n, 512)
    )
    first, m, k, p, u = rng.join(
        a, key, start, 1, "partner_z_gu" if gate else "partner_z"
    )
    second, m2, k2, r, v = rng.join(b, key, other, 1, "partner_z")
    operators = [
        cls(first, second, m, k, m2, k2, 64, 256)
        for cls in (DenseJoint, Resident, Weight)
    ]

    def execute(i):
        launch(operators[i], m, k, *p, *r)

    # Neither the activation pack nor either rounded gradient may go stale.
    outputs = [x.view(torch.uint8) for x in u + v]
    for _ in range(2):
        a[3].uniform_()
        b[3].uniform_()
        key.random_(2**30)
        execute(0)
        expected = [x.clone() for x in outputs]
        for x in outputs:
            x.bitwise_not_()
        execute(2)
        assert all(
            torch.equal(x, y) for x, y in zip(outputs[:2], expected[:2], strict=True)
        )
        execute(1)
        assert all(torch.equal(x, y) for x, y in zip(outputs, expected, strict=True))
    return execute, [m * k // 4096, m2 * k2 // 4096, first.extra + second.extra]


def order(reverse):
    for i, s in enumerate(ORDERS):
        flip = (i + int(reverse)) % 2
        for c in s:
            if (c == "A") != reverse:
                yield i, "fused"
            else:
                yield i, "separate" if flip else "resident"
                yield i, "resident" if flip else "separate"
                flip = 1 - flip


def summarize(rows):
    out = {}
    for k in ARMS:
        samples = [r["us"] for r in rows if r["arm"] == k]
        out[k] = [quantile(samples, p) for p in (0.5, 0.95, 0.99)]
    for key in ARMS[1:]:
        groups = []
        for i in range(4):

            def duration(arm, i=i):
                return median(
                    r["us"] for r in rows if r["group"] == i and r["arm"] == arm
                )

            groups.append(duration("fused") - duration(key))
        out[key + "_saved_us"] = groups
    return out


def run(reverse):
    torch.manual_seed(721)
    layers = [pair(m, k, j == 1) for _ in range(4) for j, (m, k) in enumerate(SHAPES)]
    graphs = {}
    for key in ARMS:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            if key == "separate":
                for execute, _ in layers:
                    execute(2)
            for execute, _ in layers:
                execute(int(key != "fused"))
        graphs[key] = graph
    for _ in range(64):
        for graph in graphs.values():
            graph.replay()
    torch.cuda.synchronize()
    timings = []
    for i, key in order(reverse):
        if timings and i != timings[-1]["group"]:
            time.sleep(4)
        graph = graphs[key]
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        for _ in range(8):
            graph.replay()
        start.record()
        for _ in range(REPLAYS):
            graph.replay()
        end.record()
        end.synchronize()
        timings.append(
            {"group": i, "arm": key, "us": start.elapsed_time(end) * 1000 / REPLAYS}
        )
    return {
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
        "sources": sources(),
        "reverse": reverse,
        "replays": REPLAYS,
        "blocks": [b for _, b in layers],
        "rows": timings,
        "summary": summarize(timings),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--reverse", action="store_true")
    args = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        result = run(args.reverse)
    with args.output.open("x") as f:
        json.dump(result, f, allow_nan=False)
        f.write("\n")
    print(result["summary"])
