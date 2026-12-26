"""Check K512 lane ownership, bitwise payloads and timing archives."""

import pytest
import torch

from benchmarks import probe_projection_reciprocal as study
from benchmarks.probe_projection_handoff import _pack_pair_fake, launch


def test_lane_ownership():
    configs = list(study.plans())
    assert len(configs) == len(set(configs)) == 36
    assert configs[0] == study.BASE
    for warps, jobs, partner, mode in configs:
        assert jobs % warps == 0 and 4608 <= jobs < 9216
        assert mode in range(4)
        low = partner - 1
        lanes = [
            (i & low) | ((i >> 1) & (15 - low)) | ((i & partner) * (16 // partner))
            for i in range(32)
        ]
        assert sorted(lanes) == list(range(32))
        for tid, lane in enumerate(lanes):
            assert lanes[tid ^ partner] == lane ^ 16


def fill(mat, outer, direction):
    mat.normal_(std=outer * 64)
    groups = mat.view(-1, 16)
    # Eight consecutive magnitudes and both signs per K16 fit in both matrices.
    mag = (
        torch.arange(0x7F80, device="cuda", dtype=torch.int32)
        .short()
        .view(torch.bfloat16)
        .reshape(-1, 8)
    )
    groups[: len(mag), :8] = mag
    groups[: len(mag), 8:] = -mag
    # Place each E4M3 boundary and its immediate neighbors in the input.
    scales = (
        torch.arange(8, 127, dtype=torch.uint8).view(torch.float8_e4m3fn).float().cuda()
    )
    edges = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5], device="cuda")
    boundary = (outer * scales[:, None] * edges).bfloat16()
    neighbors = (boundary.view(torch.int16) + direction).view(torch.bfloat16)
    for i, peak in enumerate((4, 6)):
        rows = groups[-(i + 1) * 119 : len(groups) - i * 119]
        rows[:, 0] = outer * scales * peak
        rows[:, 1:8] = boundary
        rows[:, 8:15] = -neighbors
        rows[:, 15] = -0.0


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)
def test_payloads():
    torch.manual_seed(1727)
    assert len(study.check_domain()) == 238
    ops = [study.pack(p) for p in study.plans()]
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    for stream in streams:
        stream.wait_stream(torch.cuda.current_stream())
    for direction in (-1, 1):
        retained = []
        for stream in streams:
            with torch.cuda.stream(stream):
                x = torch.empty(4096, 512, device="cuda", dtype=torch.bfloat16)
                w = torch.empty_like(x[:512])
                fill(x, 1 / 128, direction)
                fill(w, 1 / 1024, direction)
                # Check all bytes with different prior buffer contents.
                outputs = []
                for i, op in enumerate(ops):
                    q, s, t, u, f = _pack_pair_fake(
                        x, w, x.new_empty(0, dtype=torch.float32), True
                    )
                    out = f, q, s, t, u
                    for tensor in out:
                        tensor.view(torch.uint8).fill_(25 + i)
                    launch(op, 4096, 512, x, w, *out)
                    outputs.append(out)
                retained.append(outputs)
        for stream, outputs in zip(streams, retained, strict=True):
            with torch.cuda.stream(stream):
                for op, out in zip(ops[1:], outputs[1:], strict=True):
                    for t, ref in zip(out, outputs[0], strict=True):
                        assert torch.equal(
                            t.view(torch.uint8), ref.view(torch.uint8)
                        ), op


def test_archive(tmp_path):
    from benchmarks.report_projection_reciprocal import ROOT, rebuild

    rebuild(ROOT, tmp_path)
    for filename in ("paired.csv", "screens.csv", "ablation.csv"):
        assert (tmp_path / filename).read_bytes() == (ROOT / filename).read_bytes()
