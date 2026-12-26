"""Fused gate factors in the isolated 2.15 graph, and recorded evidence."""

import pytest
import torch
from test_situ_eden import gpu

from benchmarks import report_situ_floor as report
from benchmarks import situ_floor_restore as op

ROOT = report.ROOT


def test_archive(tmp_path):
    for name in ("*.json", "initial_profile.py.txt"):
        for p in ROOT.glob(name):
            (tmp_path / p.name).write_bytes(p.read_bytes())
    report.report(tmp_path)
    for name in ("timing", "balanced", "windows", "dy", "screens"):
        p = ROOT / f"{name}.csv"
        assert (tmp_path / p.name).read_bytes() == p.read_bytes()


def test_balance():
    d = report.old.load(ROOT, "fsmall0")
    rows = list(report.timing(d, 5, 0, False))
    with pytest.raises(AssertionError):
        list(report.balanced(rows + rows))
    d["fused_plan"] = "other"
    with pytest.raises(AssertionError):
        list(report.timing(d, 5, 0, False))


def test_removed_launch():
    d = report.old.load(ROOT, "tsmall0")
    key = report.trial.PLANS[5]
    a = d["arms"][key]
    a["windows"][0].append(a["windows"][0][-1])
    with pytest.raises(AssertionError):
        list(report.traces(d, 5, 0, d["device"]))


@pytest.mark.parametrize(
    ("rows", "variant", "tile"),
    [(16384, "n_1", "64x32x128"), (32768, "v_1", "64x64x256")],
)
@gpu
@pytest.mark.skipif(
    str(torch.__version__) != "2.15.0+cu132", reason="Audited Inductor lowering"
)
def test_factors(rows, variant, tile):
    @torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    def reference(f, r):
        return (f[0] * f[1]) / r

    with torch.cuda.stream(torch.cuda.Stream()):
        torch.manual_seed(18)

        def rand(*shape):
            return torch.rand(*shape, device="cuda")

        q = torch.randint(256, (rows, 256), dtype=torch.uint8, device="cuda")
        s = rand(rows, 32).to(torch.float8_e4m3fn)
        key = torch.tensor([124365], dtype=torch.int64, device="cuda")
        tx = rand(rows, 16).bfloat16()
        tw = rand(8192, rows // 512).bfloat16()
        r = rand(rows)
        w = [q, s, rand(1), rand(128), tw, tw.amax().float().view(1), key]
        x = [tx, tx.amax().float().view(1), key, rand(1)]

        def run():
            ref = op.rng.partner_seed(w, x, 0, 918016, 655872, True, tile, 32)
            folded = op.restore(w, x, 0, 918016, 655872, r, variant)
            return [*ref[:5], reference(ref[-1], r)], folded

        for _ in range(3):
            run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            a, b = run()
        for step in range(3):
            key.add_(211)
            w[3].uniform_()
            r.uniform_(2**-6, 64)
            r[::2] = 2**-6
            r[::3] = 64
            for t, peak in ((tx, x[1]), (tw, w[5])):
                t.uniform_()
                t.mul_((0.0, 1.0e-12, 10.0)[step])
                peak.copy_(t.amax().float())
            graph.replay()
            for lhs, rhs in zip(a, b, strict=True):
                assert torch.equal(lhs.view(torch.uint8), rhs.view(torch.uint8))
