"""Validate source selection, layout and isolation of the SiTU backward study."""

import json

import pytest
import torch

gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)


@gpu
def test_native_scale_layout_and_signed_rotation():
    from benchmarks import dense_partner_source as src

    torch.manual_seed(743)

    def inputs(m, k, weight):
        # Tag each group with one nonzero at a different row. The normalized
        # Hadamard produces equal absolute values and a known sign pattern.
        cols = torch.arange(k, device="cuda")
        groups = torch.arange(m // 16, device="cuda")[:, None]
        row = (cols + 3 * groups) % 16
        x = torch.zeros((m, k), device="cuda", dtype=torch.bfloat16)
        x[16 * groups + row, cols] = (2.0 ** ((groups + cols) % 4)).bfloat16()
        f = torch.full((1,), 1 / 1024, device="cuda")
        r = f if weight else 2.0 ** (torch.arange(m, device="cuda") % 3)
        signs = torch.rand(128, device="cuda")
        tmp = torch.ones(128, m // 16, device="cuda", dtype=torch.bfloat16)
        return [x, r, f, signs, tmp, f, torch.rand_like(tmp, dtype=torch.float32)]

    a, b = inputs(256, 128, True), inputs(384, 256, False)
    q = src._pair(a, b)
    h = torch.ones(1, 1, device="cuda")
    for _ in range(4):
        h = torch.kron(h, torch.tensor([[1.0, 1.0], [1.0, -1.0]], device="cuda"))
    for args, offset in ((a, 0), (b, 4)):
        x, r, f, signs = args[:4]
        m, k = x.shape
        raw = x.float() if not offset else x.float() / r[:, None]
        raw *= torch.where(signs.repeat(m // 128)[:, None] < 0.5, -1.0, 1.0)
        ref = (raw.T.reshape(k, m // 16, 16) @ h) * 0.25
        data, s, _, factors = q[offset : offset + 4]
        codes = torch.stack((data & 15, data >> 4), -1).view_as(ref).long()
        table = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device="cuda")
        values = table[codes % 8] * torch.where(codes < 8, 1.0, -1.0)
        scales = (
            s.float()
            .view(k // 128, m // 128, 2, 32, 4, 4)
            .permute(0, 4, 3, 1, 2, 5)
            .reshape(k, m // 16, 1)
        )
        assert factors[1] == 32 * f[0]
        torch.testing.assert_close(values * scales * factors[1], ref, rtol=0, atol=0)


@gpu
@pytest.mark.parametrize("compiled", [False, True])
def test_control_and_fresh_sources(compiled):
    from benchmarks import dense_partner_source as src
    from benchmarks import masked_partner_source as study

    plan = src.eden.SiTUSchedule(
        **json.loads((study.split.phase.ROOT / "d512" / "plans.json").read_bytes())[
            "situ"
        ]["nv"]
    )
    fn = (
        torch.compile(
            src.situ,
            fullgraph=True,
            dynamic=False,
            options={"triton.cudagraphs": False},
        )
        if compiled
        else src.situ
    )
    torch.manual_seed(741)
    with src.study():
        for _ in range(2):
            data = [
                (
                    torch.randn(m, n, dtype=torch.bfloat16, device="cuda") * s
                ).requires_grad_()
                for m, n, s in [(8192, 512, 1), (2560, 512, 0.02), (512, 1280, 0.006)]
            ]
            dy = torch.randn_like(data[0])
            result = {}
            for key in study.MODES:
                torch.cuda.manual_seed(100)
                out = fn(*data, plan, key)
                dx, dg, dd = torch.autograd.grad(out, data, dy)
                assert all(t.isfinite().all() for t in (out, dx, dg, dd))
                result[key] = dx, dg
                if key == "nn":
                    ref = out, dd, torch.cuda.get_rng_state()
                assert (
                    torch.equal(ref[0], out)
                    and torch.equal(ref[1], dd)
                    and torch.equal(ref[2], torch.cuda.get_rng_state())
                )
            assert torch.equal(result["nn"][0], result["x"][0])
            assert torch.equal(result["w"][0], result["wx"][0])
            assert not torch.equal(result["w"][0], result["nn"][0])
            for a, b in (("nn", "x"), ("nn", "w"), ("w", "wx")):
                assert not torch.equal(result[a][1], result[b][1])


def test_source_report_rebuild(tmp_path):
    from benchmarks import report_partner_source as data

    for ext in ("json", "npz"):
        for path in data.DEFAULT.glob(f"*.{ext}"):
            (tmp_path / path.name).symlink_to(path.resolve())
    data.report(tmp_path)
    for name in ("scores.csv", "replay.csv"):
        assert (tmp_path / name).read_bytes() == (data.DEFAULT / name).read_bytes()


def test_decompose_norm_change_before_pooling():
    import numpy as np

    from benchmarks.report_partner_source import magnitude_share

    # Two matrices exchange length without rotating. A third rotates by 90 degrees.
    a = np.array([[1.0, 4.0, 1.0]])
    b = np.array([[4.0, 1.0, 1.0]])
    e = np.array([[1.0, 1.0, 2.0]])
    assert magnitude_share(a, b, e) == pytest.approx(0.5)
