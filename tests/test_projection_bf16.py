"""Check both operands, registers and scale layout for D512 4/6 fitting."""

import pytest
import torch

from benchmarks import probe_projection_bf16 as candidate
from benchmarks.probe_projection_handoff import _pack_pair_fake, launch


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)
def test_native_pack():
    # Exercise every finite positive BF16 magnitude. For each scale, also
    # sample the neighbors of the zero/half boundary and of the saturation.
    torch.manual_seed(843)
    mag = (
        torch.arange(0x7F80, device="cuda", dtype=torch.int32)
        .short()
        .view(torch.bfloat16)
        .float()
    )
    codes = (
        torch.arange(8, 127, device="cuda", dtype=torch.uint8)
        .view(torch.float8_e4m3fn)
        .float()
    )
    factors = torch.tensor(
        [
            1,
            -1,
            0.25,
            -0.25,
            0.5,
            -0.5,
            0.03125,
            -0.03125,
            0.625,
            -0.625,
            0.75,
            -0.75,
            0.875,
            -0.875,
            0,
            -0.0,
        ],
        device="cuda",
    )
    table = (mag[:, None] * factors).bfloat16().view(-1, 512)
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    data = []
    for stream in streams:
        x = torch.empty((4096, 512), device="cuda", dtype=torch.bfloat16)
        w = torch.empty_like(x[:512])
        buffers = []
        from benchmarks import probe_projection_fold as fold
        from benchmarks import probe_projection_preset as preset
        from benchmarks.probe_projection_split_fit import Concurrent, plans
        from rtx.kernels.projection_warp import FrontPack, NativePack

        ops = [
            candidate.pack(6, name)
            for name in ("clamp", "expand", "error", "expand2", "error2")
        ]
        split = [
            Concurrent(512, True, warps, jobs, bool(broadcast))
            for warps, jobs, broadcast in list(plans())[1:]
        ]
        folded = [
            study.pack(s)
            for study in (fold, preset)
            for s in study.plans()
            if s != study.BASE
        ]
        for op in (*ops, NativePack(512, True), FrontPack(512, True), *split, *folded):
            q, s, t, u, f = _pack_pair_fake(
                x, w, x.new_empty(0, dtype=torch.float32), True
            )
            buffers.append((op, (f, q, s, t, u)))
        data.append((x, w, buffers))
    for stream in streams:
        stream.wait_stream(torch.cuda.current_stream())
    for turn in range(2):
        for stream, (x, w, buffers) in zip(streams, data, strict=True):
            with torch.cuda.stream(stream):
                for mat, outer in ((x, 1 / 128), (w, 1 / 1024)):
                    mat.copy_(
                        table.roll(turn * 510, 0)[: mat.shape[0]]
                        if mat is w
                        else torch.randn_like(mat)
                    )
                    if mat is x:
                        mat[:1020].copy_(table)
                        # Random signed mantissas at the full exponent range.
                        raw = torch.randint(
                            0,
                            0x7F80,
                            (mag.numel(), 16),
                            device="cuda",
                            dtype=torch.int32,
                        )
                        raw[:, 0] = torch.arange(mag.numel(), device="cuda")
                        mat[1020:2040].copy_(
                            raw.short().view(torch.bfloat16).view(-1, 512)
                        )
                        for j in (4, 6):
                            bound = (
                                codes[:, None]
                                * outer
                                * torch.tensor(
                                    [j, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5],
                                    device="cuda",
                                )
                            )
                            neighbors = bound.bfloat16().view(torch.int16)
                            tiles = torch.cat(
                                [neighbors, neighbors + (1 if turn else -1)], dim=1
                            ).view(torch.bfloat16)
                            mat[2040 + j * 4 : 2044 + j * 4].view(-1, 16)[
                                : len(codes)
                            ].copy_(tiles)
                for idx, (op, out) in enumerate(buffers):
                    for t in out:
                        t.view(torch.uint8).fill_(71 + idx)
                    launch(op, 4096, 512, x, w, *out)
        for stream, (_, _, buffers) in zip(streams, data, strict=True):
            stream.synchronize()
            for op, out in buffers[1:]:
                for a, b in zip(buffers[0][1], out, strict=True):
                    assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), op


def test_rebuild_native_tables(tmp_path):
    from benchmarks.report_projection_bf16 import ROOT, rebuild

    rebuild(ROOT, tmp_path)
    for name in ("paired.csv", "screens.csv", "nodes.csv", "boundary.csv", "joint.csv"):
        assert (tmp_path / name).read_bytes() == (ROOT / name).read_bytes()
