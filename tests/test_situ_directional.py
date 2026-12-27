"""Independent 1x16 oracle for both orientations of routed expert weights."""

import pytest
import torch
from test_situ_eden import gpu

from benchmarks.prefill_e128_row import decode
from benchmarks.reference_ms_eden import fp4_rne
from benchmarks.situ_directional import Directional as ReferenceDirectional
from rtx.experimental_situ_eden import _alloc
from rtx.kernels.expert_publication import Directional
from rtx.kernels.mxfp8_saved import launch


def verify(src, pair, outer):
    rows = src.float().reshape(-1, 16)
    peak = rows.abs().amax(-1, True)

    def fit(div):
        scale = (peak / (div * outer)).clamp(2**-6, 448).to(
            torch.float8_e4m3fn
        ).float() * outer
        y = fp4_rne(rows * scale.reciprocal()) * scale
        return y, (y - rows).square().sum(-1)

    a, e = fit(6)
    b, f = fit(4)
    got = decode(*pair, outer).reshape_as(rows)
    assert ((got == a).all(-1) | (got == b).all(-1)).all()
    torch.testing.assert_close(
        (got - rows).square().sum(-1), torch.minimum(e, f), rtol=3e-6, atol=1e-18
    )


@gpu
@pytest.mark.parametrize(
    "gate,panel", [(True, 0), (False, 384), (True, 256), (False, 0)]
)
@pytest.mark.parametrize(
    "hidden,writer",
    [(128, ReferenceDirectional), (128, Directional), (256, Directional)],
)
def test_both_axes(gate, panel, hidden, writer):
    e = 3
    m, k = (2 * hidden, 768) if gate else (768, hidden)
    x = torch.empty(e, m, k, dtype=torch.bfloat16, device="cuda")
    outer = torch.empty(1, device="cuda")
    op = writer(m, k, gate, True, panel)
    a, b = _alloc(x, e * m, k), _alloc(x, e * k, m)

    def invoke():
        launch(op, e * m, k, x, outer, *a, *b)

    with torch.cuda.stream(torch.cuda.Stream()):
        x.zero_()
        outer.fill_(1)
        invoke()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            invoke()
        for std in (0.02, 0, 1e-12, 2.0):
            x.normal_(std=std)
            x[0, ::17] = 0
            x[1, :, ::3] *= 6
            outer.copy_(x.abs().amax().float().clamp_min(1e-20) * (1 / 1536))
            for t in (*a, *b):
                t.view(torch.uint8).fill_(255)
            graph.replay()

            def perm(t):
                return (
                    t.reshape(e, -1, panel, t.shape[-1]).transpose(0, 1) if panel else t
                )

            verify(
                x.view(e, 2, hidden, k).transpose(1, 2) if gate else perm(x), a, outer
            )
            verify(perm(x.mT) if gate else x.mT, b, outer)
