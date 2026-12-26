"""Control phases, changed replay, and both weight orientations."""

import pytest
import torch

from benchmarks.probe_situ_scale_cycle import fit
from benchmarks.train_situ_scale_cycle import OFFSETS, select, table


def test_schedule_parameters():
    grid = table("cpu")
    assert torch.equal(grid[-1], torch.ones(4))
    assert torch.equal(grid[:-1].mean(0), torch.ones(4))
    assert (grid[:, ::2] == 1).all()
    assert (grid[:, 1] + grid[:, 3] == 2).all()
    assert (1536 / (4 * grid.min())) < 448
    phase = torch.empty(1, 4)
    for i in (0, 99, 100, 101, 107, 108, 199, 2999):
        select(torch.tensor(float(i)), grid, phase)
        expected = 0 if i < 100 else OFFSETS[(i - 100) % 8]
        assert phase.tolist() == [[1, 1 + expected / 64, 1, 1 - expected / 64]]


def test_zero_block():
    assert not fit(torch.zeros(1, 256), torch.tensor(1e-20 / 1536)).any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("gate", [True, False])
def test_replay_matches_decoded_tile_error(gate):
    from benchmarks.prefill_e128_row import decode
    from rtx.experimental_situ_moe import _square_weights

    torch.manual_seed(722)
    m, k = (256, 512) if gate else (512, 128)
    with torch.cuda.stream(torch.cuda.Stream()):
        w = torch.randn(2 * m, k, device="cuda", dtype=torch.bfloat16)
        base = w.abs().max().float().reshape(1) / 1536
        grid = table(w.device)
        phase = grid.new_empty(1, 4)
        count = base.new_zeros(())

        def kernel():
            select(count, grid, phase)
            outer = base * phase[0, 1 if gate else 3]
            return outer, _square_weights(w, outer, 2, gate, True, 0)

        kernel()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            scale, (q, s, qt, st) = kernel()
        tiles = w.view(-1, 16, k // 16, 16).transpose(1, 2).reshape(-1, 256).float()
        for i in range(99, 110):
            count.fill_(i)
            graph.replay()
            assert torch.equal(
                scale, base * grid[-1 if i < 100 else (i - 100) % 8, 1 if gate else 3]
            )
            fwd = decode(q, s, scale)
            if gate:
                fwd = fwd.view(2, 128, 2, k).transpose(1, 2)
            fwd = fwd.reshape(2, m, k)
            assert torch.equal(fwd.mT, decode(qt, st, scale).view(2, k, m))
            errors = (
                fwd.reshape(-1, 16, k // 16, 16).transpose(1, 2).reshape(-1, 256)
                - tiles
            )
            expected = fit(tiles, scale)
            torch.testing.assert_close(
                errors.square().sum(1), expected.square().sum(1), rtol=1e-5, atol=1e-6
            )
