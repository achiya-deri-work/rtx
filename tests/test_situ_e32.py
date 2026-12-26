"""E32 sign draws, replay equivalence and archived paired measurements."""

import pytest
import torch
from test_situ_eden import gpu

from benchmarks import report_situ_e32 as summary
from benchmarks import situ_e32_seed
from benchmarks.situ_e32_dy import Mixed
from benchmarks.situ_e32_gemm import problem


@pytest.mark.parametrize("c", [512, 1024])
def test_layout(c):
    for cols in (32, 64):
        for stripe in (128, 256, 512):
            for burst in (1, 128, 512):
                mix = Mixed(c, cols, stripe, burst)
                assert mix.blocks * 512 // stripe * cols * 64 == c * 32 * 512
    assert problem("hidden", c).m == c
    assert problem("down", c).k == c


def test_reject():
    with pytest.raises(ValueError):
        Mixed(128, 32, 256, 128)
    with pytest.raises(ValueError):
        Mixed(512, 64, 128, 513)
    with pytest.raises(ValueError):
        problem("gate", 768)


@pytest.mark.parametrize("reverse", [False, True])
def test_order(reverse):
    for i, pattern in enumerate(("ABBABAAB", "BAABABBA", "BAABABBA", "ABBABAAB")):
        trial = list(summary.task.order(i, reverse))
        if reverse:
            pattern = pattern.translate(str.maketrans("AB", "BA"))
        for k in ("mx", "current"):
            assert (
                "".join(
                    "B" if a == "candidate" else "A"
                    for a in trial
                    if a in (k, "candidate")
                )
                == pattern
            )


def test_rebuild(tmp_path):
    for p in summary.ROOT.glob("*.json"):
        (tmp_path / p.name).write_bytes(p.read_bytes())
    summary.report(tmp_path)
    for name in ("screens", "layers", "timing", "kernels", "overlap"):
        p = summary.ROOT / f"{name}.csv"
        assert p.read_bytes() == (tmp_path / p.name).read_bytes()
    d = summary.load(tmp_path, "pair0gpu0")
    d["groups"][1][0]["key"] = "unknown"
    with pytest.raises(AssertionError):
        list(summary.check(d, 0, 0))
    doc = summary.load(tmp_path, "window0")
    arm = doc["arms"][summary.task.PLAN]
    for event in arm["windows"][0]:
        event[1] = 0
    with pytest.raises(AssertionError):
        list(summary.overlap_rows(doc, 0, doc["device"]))


@gpu
@pytest.mark.skipif(
    not str(torch.__version__).startswith("2.15.0+cu132"),
    reason="Torch 2.15 isolated Inductor mapping only",
)
@pytest.mark.parametrize("n", [16384, 32768])
def test_seed(n):
    situ_e32_seed.prepare()

    @torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    def reference(x, y):
        return torch.rand(512, device=x.device), x * y

    with torch.cuda.stream(torch.cuda.Stream()):
        a = torch.randn(n, device="cuda")
        b = torch.randn_like(a)
        for _ in range(3):
            reference(a, b)
            situ_e32_seed.seed(a, b)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            key, signs, scaled = situ_e32_seed.seed(a, b)
        for root in (5, 1234, 2**49 + 111, 2**63 + 1):
            a.normal_()
            b.normal_()
            torch.manual_seed(root)
            torch.rand(1017, device="cuda")
            state = torch.cuda.get_rng_state()
            ref_key = torch.randint(-(1 << 63), (1 << 63) - 1, (1,), device="cuda")
            torch.cuda.set_rng_state(state)
            ref_signs, ref_out = reference(a, b)
            end = torch.cuda.get_rng_state()
            torch.cuda.set_rng_state(state)
            graph.replay()
            assert torch.equal(key, ref_key)
            assert torch.equal(signs, ref_signs)
            assert torch.equal(scaled, ref_out)
            assert torch.equal(torch.cuda.get_rng_state(), end)
