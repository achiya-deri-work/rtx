"""Direct gradient maxima must agree with both emitted BF16 arrays on replay."""

import pytest
import torch
from test_situ_eden import gpu

from benchmarks import situ_adjoint_peaks as op
from rtx.experimental_situ_eden import _gradient_peaks, _product


@pytest.mark.parametrize(
    "m,mode", [(16384, "adjoint_paired_stream"), (32768, "adjoint_paired_fma")]
)
@gpu
def test_maxima(m, mode):
    torch.manual_seed(437)

    def bits(r, k):
        return torch.randint(256, (r, k // 2), dtype=torch.uint8, device="cuda")

    def rand(*shape):
        return torch.rand(*shape, device="cuda")

    def scales(r, k):
        return rand(r, k // 16).to(torch.float8_e4m3fn)

    with torch.cuda.stream(torch.cuda.Stream()):
        a, b = bits(m, 512), bits(4096, 512)
        f = rand(2)
        x = [
            a,
            b,
            scales(m, 512),
            scales(4096, 512),
            f,
            rand(m),
            rand(m, 256).bfloat16(),
            rand(128),
            rand(128),
            bits(m, 128),
            scales(m, 128),
        ]

        def run():
            ref = _product(*x[:5], x[5:], mode, 16, False, 32, 16, True)
            return [*ref, _gradient_peaks(ref[1], ref[3])], op.primary(
                x, mode, "cta_low"
            )

        for _ in range(3):
            run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            base, new = run()
        for scale in (10.0, 0.0, 1.0e-12, 0.025, 0.0, 0.2):
            a.random_(0, 256)
            f.fill_(scale)
            x[6].normal_()
            x[8].uniform_()
            new[-1].fill_(float("inf"))
            graph.replay()
            for lhs, rhs in zip(base, new, strict=True):
                assert torch.equal(lhs.view(torch.uint8), rhs.view(torch.uint8))
            expected = torch.stack([s.abs().amax().float() for s in (new[1], new[3])])
            assert torch.equal(new[-1], expected)
            assert bool((expected > 0).all()) == bool(scale)
        with pytest.raises(ValueError):
            op.primary(x, mode, "bad")
        with pytest.raises(ValueError):
            op.primary([*x[:6], x[6][:, ::2], *x[7:]], mode, "cta_low")


def test_archive(tmp_path):
    from benchmarks import report_situ_adjoint_peaks as r

    for p in r.ROOT.glob("*.json"):
        (tmp_path / p.name).write_bytes(p.read_bytes())
    r.report(tmp_path)
    for name in ("screens", "timing", "balanced", "windows"):
        p = r.ROOT / f"{name}.csv"
        assert (tmp_path / p.name).read_bytes() == p.read_bytes()


def test_checks():
    from benchmarks import report_situ_adjoint_peaks as r

    d = r.load(r.ROOT, "fsmall0")
    d["adjoint_plan"] = "warp"
    with pytest.raises(AssertionError):
        r.audit(d, 5)
    t = r.load(r.ROOT, "tlarge1")
    arm = t["arms"][r.trial.PLAN]
    w = arm["windows"][0]
    with pytest.raises(AssertionError):
        r.intervals(arm, w + [w[-1]], True)
