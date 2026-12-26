"""Check D512 pack lane ownership and byte equivalence to the current TMA path."""

import numpy as np
import pytest
import torch

from benchmarks import probe_projection_compact as compact


@pytest.mark.parametrize("rows", [512, 4096])
def test_exact_addresses(rows):
    warp, lane = np.indices((rows * 2, 32))
    row = ((warp >> 8) << 7) | ((warp >> 1) & 31) | ((lane & 12) << 3)
    col = (
        ((warp & 192) << 1) | ((warp & 1) << 6) | ((lane & 3) << 4) | ((lane & 16) >> 1)
    )
    group = ((warp >> 6) << 10) | ((warp & 1) << 9) | ((warp & 62) << 3) | (lane & 15)
    # Independent logical scale layout from the GEMM's 128 row tiles.
    sf = (
        np.arange(rows * 32)
        .reshape(rows // 128, 4, 2, 32, 4, 4)
        .transpose(0, 4, 3, 1, 2, 5)
        .reshape(rows, 32)
    )
    np.testing.assert_array_equal(
        np.sort((row * 64 + col // 8).ravel()), np.arange(rows * 64)
    )
    np.testing.assert_array_equal(group, sf[row, col // 16])
    for n in (4, 6, 8, 12, 16):
        assert (4096 + 512) * 2 % n == 0


def test_bounds():
    for width, fixed, n in ((1024, True, 8), (512, False, 8), (512, True, 7)):
        with pytest.raises(ValueError):
            compact.bits.Bits(width, fixed, n)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="Requires SM120",
)
def test_byte_equivalence():
    from benchmarks.probe_projection_handoff import _pack_pair_fake, launch

    # Exercise every nonnegative finite BF16 peak with signs, mixed mantissas,
    # alternating zeros, ties, values at the subnormal floor and saturation.
    peaks = (
        torch.arange(0x7F80, device="cuda", dtype=torch.int32)
        .short()
        .view(torch.bfloat16)
    )
    factors = torch.tensor(
        [
            1,
            -1,
            0.125,
            -0.125,
            0.25,
            -0.25,
            0.375,
            -0.375,
            0.5,
            -0.5,
            0.625,
            -0.625,
            0.875,
            -0.875,
            0.0,
            -0.0,
        ],
        device="cuda",
    )
    table = (peaks.float()[:, None] * factors[None, :]).bfloat16().view(-1, 512)
    assert table.shape == (1020, 512)

    def setup():
        x = torch.empty(4096, 512, device="cuda", dtype=torch.bfloat16)
        w = torch.empty(512, 512, device="cuda", dtype=torch.bfloat16)
        storage = []
        for op in (
            compact.pack(8, "ref"),
            compact.pack(6, "clamp"),
            compact.pack(12, "bits"),
        ):
            q, s, t, u, f = _pack_pair_fake(
                x, w, x.new_empty(0, dtype=torch.float32), True
            )
            storage.append((op, (f, q, s, t, u)))
            launch(op, 4096, 512, x, w, f, q, s, t, u)
        return x, w, storage

    def issue(x, w, items, i):
        x.normal_()
        x[0:1020].copy_(table)
        x[1020:2040].copy_(table.flip(1))
        w.copy_(table.roll(510 * i, 0)[:512])
        for j, (op, out) in enumerate(items):
            for dst in out:
                dst.view(torch.uint8).fill_(51 + j)
            launch(op, 4096, 512, x, w, *out)

    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    work = [setup() for s in streams]
    for stream in streams:
        stream.wait_stream(torch.cuda.current_stream())
    for i in range(2):
        for stream, job in zip(streams, work, strict=True):
            with torch.cuda.stream(stream):
                issue(*job, i)
        for stream, (_, _, items) in zip(streams, work, strict=True):
            stream.synchronize()
            for _, candidate in items[1:]:
                for orig, got in zip(items[0][1], candidate, strict=True):
                    assert torch.equal(orig.view(torch.uint8), got.view(torch.uint8))


def test_rebuild_compact_tables(tmp_path):
    from benchmarks.report_projection_compact import ROOT, collect

    collect(ROOT, tmp_path)
    for name in ("paired.csv", "nodes.csv", "screens.csv"):
        assert (tmp_path / name).read_bytes() == (ROOT / name).read_bytes()
