"""Scale precision, stream joins and paired measurements for routed E32."""

import pytest
import torch
from test_situ_eden import gpu

from benchmarks import report_situ_scale_rz as report
from benchmarks import situ_incoming_peaks as split
from benchmarks import situ_scale_rz as scale
from rtx.experimental_situ_moe import _down_peaks


@gpu
def test_scale_bits():
    assert scale.audit()["checked"] == 0x7F800001


@gpu
@pytest.mark.parametrize("n", [4096, 8192])
def test_scan_join(n):
    torch.manual_seed(725)
    with torch.cuda.stream(torch.cuda.Stream()):
        g = torch.randn(n, 512, device="cuda")
        inv = torch.randperm(n * 4, device="cuda").reshape(n, 4)
        index = (inv.flatten().argsort() // 4).int()
        signs = torch.rand(128, device="cuda")
        z = torch.rand(n * 4, 8, device="cuda").to(torch.float8_e4m3fn)
        w = torch.rand(n * 4, device="cuda")
        args = g, inv, index, signs
        graphs = []
        for strategy in ("tail", "early", "side"):
            for first in ("tile", "row"):
                key = strategy + "_" + first
                split.incoming(*args, z, w, key)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    result = split.incoming(*args, z, w, key)
                graphs.append((graph, result))
        for std in (1.0, 1e-24, 0.0):
            g.normal_(std=std)
            signs.uniform_()
            w.uniform_()
            z.copy_(torch.rand(z.shape, device="cuda") * std)
            ref = split.slot.direct_dy(*args, "tile")
            ref.append(_down_peaks(ref[1], ref[3], z, w))
            for graph, result in graphs:
                for t in result:
                    t.view(torch.uint8).fill_(165)
                graph.replay()
                for a, b in zip(result, ref, strict=True):
                    assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def test_rebuild(tmp_path):
    root = report.trial.ROOT
    for path in root.glob("*.json"):
        (tmp_path / path.name).symlink_to(path.resolve())
    rows = report.report(tmp_path)
    assert len(rows) == 2 * 2 * 2 * 5
    for name in ("timing.csv", "balanced.csv", "screens.csv"):
        assert (tmp_path / name).read_bytes() == (root / name).read_bytes()
