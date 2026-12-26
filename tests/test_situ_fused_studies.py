"""On-chip E32 packing studies, outside the default inference and training dispatch."""

import json
from pathlib import Path
from statistics import median

import pytest
import torch
from test_situ_eden import gpu

from benchmarks import situ_e32_gradient as gradient
from benchmarks.compare_situ_stripes import inputs
from benchmarks.situ_e32_overlap import down_pair
from benchmarks.situ_inline_gate import run
from rtx._frozen_situ import FrozenNV
from rtx.experimental_situ_eden import _gradient_peaks

ROOT = Path(__file__).resolve().parents[1] / "docs/nvfp4_goal/quant_prep"


@gpu
@pytest.mark.parametrize("m", [16384, 32768])
def test_replay_maxima(m):
    torch.manual_seed(737)
    c = m // 32

    def pair(r, cols):
        return (
            torch.randint(256, (r, cols // 2), device="cuda", dtype=torch.uint8),
            torch.rand(r, cols // 16, device="cuda").to(torch.float8_e4m3fn),
        )

    def rand(*dims):
        return torch.rand(*dims, device="cuda")

    with torch.cuda.stream(torch.cuda.Stream()):
        a, sa = pair(m, 512)
        b, sb = pair(4096, 512)
        x = [
            a,
            b,
            sa,
            sb,
            rand(2),
            rand(m),
            rand(m, 256).bfloat16(),
            rand(128),
            rand(128),
            *pair(m, 128),
        ]
        u, su = pair(16384, c)
        v, sv = pair(4096, c)
        w = [u, v, su, sv, rand(2)]

        def evaluate():
            before = down_pair(w, x, "adjoint_paired_stream", True)
            peak = _gradient_peaks(before[2], before[4])
            after = gradient.gradient(
                w, x, "adjoint_paired_stream", True, "atomic_32_stream_low"
            )
            return [*before, peak], after

        for _ in range(3):
            evaluate()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            previous, new = evaluate()
        for scale in (10.0, 0.0, 1e-12, 0.025, 0.0, 0.2):
            a.random_(0, 256)
            x[4].fill_(scale)
            x[6].normal_()
            x[8].uniform_()
            new[-1].fill_(float("inf"))
            g.replay()
            assert all(
                torch.equal(p.view(torch.uint8), q.view(torch.uint8))
                for p, q in zip(previous, new, strict=True)
            )
            assert torch.equal(
                new[-1], torch.stack([new[i].abs().amax().float() for i in (2, 4)])
            )


@gpu
@pytest.mark.parametrize(
    "slots,dim,top", [(4, 512, 4), (24, 768, 4), (32, 1024, 8), (128, 512, 4)]
)
@torch.inference_mode()
def test_whole_replay(slots, dim, top):
    with torch.cuda.stream(torch.cuda.Stream()):
        (x, g, w, v), ids, inv, _ = inputs((32, slots, top, dim, 128))
        bank = FrozenNV(g, w)
        args = x, ids, v, inv

        def evaluate():
            return run(bank, *args, 16, 2, whole=True)

        for _ in range(3):
            evaluate()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            actual = evaluate()
        for scale in (1.0, 0.0, 1e-4, 3.0):
            x.normal_(std=scale)
            v.uniform_()
            ids.add_(1).remainder_(len(x))
            inv.copy_(inv.roll(1, 0))
            graph.replay()
            assert torch.equal(actual, bank(*args))


def test_trial_coverage():
    seen = {}
    for f in (ROOT / "inline_gate").glob("*.json"):
        record = json.loads(f.read_text())
        copies = record.get("copies", 1)
        assert copies * record["repeats"] == 256
        for row in record["rows"]:
            assert len(row["groups"]) == 4
            assert row["selected"]["B"] in ("whole2", "whole4")
            for key, choice in row["selected"].items():
                assert len(row["screen_us"][choice]) == 5
                for group in row["groups"]:
                    assert len(group["us"][key]) == group["order"].count(key) == 4
                    assert min(group["us"][key]) > 0
            seen.setdefault(tuple(row["shape"]), {})[copies] = record["device"]
    assert len(seen) == 14
    for pair in seen.values():
        assert set(pair) == {1, 8} and pair[1] != pair[8]


def test_gradient_pairs():
    for tokens in (4096, 8192):
        for gpu_id in range(2):
            name = f"gradq{tokens}gpu{gpu_id}.json"
            record = json.loads((ROOT / "gradient" / name).read_text())
            assert record["tokens"] == tokens and record["matched_updates"] == 3
            assert len(record["groups_us"]) == 4
            for group in record["groups_us"]:

                def time(key, index, group=group):
                    assert len(group[key]) == 4
                    return median(t[index] for t in group[key])

                assert time("atomic_32_stream_low", 1) < time("current", 1)
                assert (time("atomic_32_stream_low", 3) < time("current", 3)) == (
                    tokens == 4096
                )
