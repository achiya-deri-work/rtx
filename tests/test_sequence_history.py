"""E32 column schedules must preserve every normalization derivative."""

import pytest
import torch

from rtx._routing_sequence import _cacheable, _layout, _Transport, reference_transport
from rtx.routing import RoutingKernelConfig

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="SM120 required")
SIZES = (8192, 16384, 32768)
GEOMETRY = (32, 4, 512, 5, 128, 4)


def test_select_only_measured_shapes():
    from rtx.kernels.routing_sequence import compile_fixed, gradient_plan
    from rtx.kernels.routing_sequence_grad import ColumnGradient

    for n in SIZES:
        assert gradient_plan(n, *GEOMETRY, True) == (8, 0, True)
        assert gradient_plan(n, *GEOMETRY, False) is None
    for i, other in enumerate((4096, 64, 2, 256, 4, 256, 8)):
        case = [8192, *GEOMETRY]
        case[i] = other
        assert gradient_plan(*case, True) is None
    with pytest.raises(ValueError, match="128/4"):
        compile_fixed(8192, *GEOMETRY, False, gradient=(8, 0, True))
    with pytest.raises(ValueError, match="128/4"):
        compile_fixed(8192, 32, 4, 512, 5, 256, 8, True, gradient=(8, 0, True))
    for plan in ((8, 0, False), (8, 3, True), (16, 0, True), (4, 32, True)):
        with pytest.raises(ValueError):
            ColumnGradient(8192, 32, 512, *plan)


@cuda
@pytest.mark.parametrize("n", SIZES)
def test_every_saved_column(n):
    from rtx.kernels.routing_sequence import compile_fixed

    torch.manual_seed(512 + n)
    with torch.cuda.stream(torch.cuda.Stream()):
        x = torch.randn(n * 32, device="cuda")
        h = x.new_empty(10 * x.numel())
        row = x.new_empty(n)
        col = x.new_zeros(n // 512 * 32)
        out, prob = torch.empty_like(x), torch.empty_like(x)
        unused = x.new_empty(1)
        f, g = compile_fixed(n, *GEOMETRY, False)
        rows, old = compile_fixed(n, *GEOMETRY, True, gradient=None)
        _, new = compile_fixed(n, *GEOMETRY, True)
        assert old is not new
        a, b, z = (torch.empty_like(x) for _ in range(3))
        for scale in (1.0, 0.0, 10.0):
            x.normal_(std=scale)
            col.zero_()
            h.fill_(torch.nan)
            for i in range(5):
                f(x, col, row, h, out, i)
                g(x, row, col, h, out, prob, i)
            assert h.isfinite().all()
            u = torch.randn_like(x)
            if scale == 0:
                u[32 * 512 :].zero_()
            for i in reversed(range(5)):
                b.fill_(torch.nan)
                old(u, unused, unused, h, a, u, i)
                new(u, unused, unused, h, b, u, i)
                assert b.isfinite().all()
                assert torch.equal(a.view(torch.int32), b.view(torch.int32))
                rows(b, unused, unused, h, z, i)
                u = z
            if scale == 0:
                assert z[32 * 512 :].count_nonzero() == 0


@cuda
def test_transport_graph_and_reference():
    token = tuple(RoutingKernelConfig(packed_row_backend="warp").to_token())
    key = _layout(8192, 512, 32, 4, 5, token)
    assert _cacheable(key, 512) and key[8][::2] == (128, 4)

    def run(x):
        return _Transport.apply(x, 512, 4, 5, token)

    torch.manual_seed(173)
    with torch.cuda.stream(torch.cuda.Stream()):
        x = torch.randn((8192, 32), device="cuda", requires_grad=True)
        g = torch.randn((32, 8192), device="cuda").T
        compiled = torch.compile(
            run, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
        )

        def execute():
            y, p = compiled(x)
            return y, p, torch.autograd.grad(y, x, g)[0]

        for _ in range(3):
            execute()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            y, p, d = execute()
        for seed in (0, 1):
            with torch.no_grad():
                x.normal_()
                g.normal_()
                if seed:
                    g[512:].zero_()
            graph.replay()
            oracle = x.detach().double().requires_grad_()
            expected = reference_transport(oracle, 512, 4, 5)
            (dx,) = torch.autograd.grad(expected, oracle, g.double())
            torch.testing.assert_close(y, expected.float(), atol=6e-6, rtol=2e-6)
            torch.testing.assert_close(p, y.exp())
            torch.testing.assert_close(d, dx.float(), atol=1e-5, rtol=1e-5)
            if seed:
                assert not d[512:].count_nonzero()


def test_training_archive(tmp_path):
    from benchmarks.report_sequence_history import DEST, report

    report(DEST, tmp_path)
    for file in ("schedules.csv", "updates.csv"):
        assert (tmp_path / file).read_bytes() == (DEST / file).read_bytes()


def test_screen_rejects_missing_control(tmp_path):
    import json

    from benchmarks.report_sequence_history import DEST, screen

    path = DEST / "seqhist0.json"
    data = json.loads(path.read_bytes())
    del data["8192"]["us"]["base"]
    (tmp_path / path.name).write_text(json.dumps(data))
    with pytest.raises(AssertionError):
        list(screen(tmp_path, 0))
