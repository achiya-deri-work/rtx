"""Independent token-axis checks for the D512 dW experiment."""

import json

import numpy as np
import pytest
import torch

from benchmarks import report_masked_precision_directions as archive
from benchmarks import situ_token_rotation as rot
from rtx import experimental_situ_eden as eden

cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="Needs SM12x",
)


def test_keys_and_scope():
    p = rot.Prepare("partner_z", 128, 32, 16, vpl=16, rotation_size=16)
    assert len({rot.Partner(p, n) for n in rot.SPANS}) == 5
    original = rot.dual.DualGradient
    with rot.use(4):
        assert type(rot.dual.DualGradient(rotated=False)) is original
        assert rot.dual.DualGradient().span == 4
    assert rot.dual.DualGradient is original
    with pytest.raises(ValueError), rot.use(3):
        pass


def hadamard(span):
    h = torch.ones(1, 1, device="cuda")
    while h.shape[0] < span:
        h = torch.kron(h, h.new_tensor([[1, 1], [1, -1]]))
    return h * (span**-0.5)


@cuda
@pytest.mark.parametrize("span", rot.SPANS)
def test_both_axes(span):
    gen = torch.Generator(device="cuda").manual_seed(976)
    y = torch.randn(256, 128, device="cuda", generator=gen).bfloat16()
    y[:16] = 0
    sx, sw = torch.rand(2, 128, device="cuda", generator=gen)
    ref = eden._dual_peaks(y, sx, sw)
    with rot.use(span):
        out = eden._dual_peaks(y, sx, sw)
    assert all(torch.equal(a, b) for a, b in zip(out[:2], ref[:2], strict=True))
    signs = torch.where(sw.repeat(2)[:, None] < 0.5, -1.0, 1.0)
    v = (y.float() * signs).T.reshape(-1, span)
    x = (v @ hadamard(span)).reshape(-1, 16)
    w, s = out[2:4]
    codes = torch.stack([w & 15, w >> 4], -1).view(-1, 16).long()
    q = x.new_tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])[codes % 8] * torch.where(
        codes < 8, 1.0, -1.0
    )
    dot = (x * q).sum(-1)
    scale = torch.where(dot > 0, x.square().sum(-1) / dot, 0)
    torch.testing.assert_close(s.flatten().float(), scale, atol=0, rtol=0.004)
    assert (q[x.abs().amax(-1) == 0] == 0).all()
    if span == 16:
        assert all(torch.equal(a, b) for a, b in zip(out, ref, strict=True))


@cuda
def test_d512_backward():
    plan = json.loads((archive.ROOT / "d512/plans.json").read_text())["situ"]["nv"]
    gen = torch.Generator(device="cuda").manual_seed(1029)
    x, g, w = [
        torch.randn(*s, device="cuda", generator=gen)
        .mul_(scale)
        .bfloat16()
        .requires_grad_()
        for s, scale in [((1024, 512), 1), ((2560, 512), 0.02), ((512, 1280), 0.02)]
    ]
    dy = torch.randn(x.shape, device=x.device, generator=gen).bfloat16()

    def call():
        torch.cuda.manual_seed(1727)
        y = eden.situ_eden(
            x, g, w, schedule=eden.SiTUSchedule(**plan), rotation_size=16
        )
        dx, dg, dw = torch.autograd.grad(y, (x, g, w), dy)
        return y, dx, dg, dw, torch.cuda.get_rng_state()

    orig = call()
    for span in rot.SPANS:
        with rot.use(span) as counts:
            out = call()
        assert counts == {"dy": 1, "gate": 1, "x": 1, "z": 1}
        for i in (0, 1, 4):
            assert torch.equal(out[i], orig[i])
        for i in (2, 3):
            assert torch.equal(out[i], orig[i]) == (span == 16)
            assert (
                torch.nn.functional.cosine_similarity(
                    orig[i].flatten().float(), out[i].flatten().float(), dim=0
                )
                > 0.92
            )


@cuda
def test_partner_constant_per_token():
    # The Hadamard transform of a constant has only the first coefficient.
    from benchmarks.measure_down_operands import decode

    def operand():
        return [
            torch.full((256, 128), 0x22, dtype=torch.uint8, device="cuda"),
            torch.full((256, 16), 128.0, device="cuda").to(torch.float8_e4m3fn),
            torch.full((1,), 1 / 32, device="cuda"),
            torch.ones(128, device="cuda"),
            torch.ones(256, 16, device="cuda", dtype=torch.bfloat16),
            torch.ones(1, device="cuda"),
            torch.full((256, 16), 0.5, device="cuda"),
        ]

    a, b = operand(), operand()

    def call():
        return eden._join_pair(
            a, b, 1, "projection", "16x16", "16x16", joint_tile="64x32x128"
        )

    control = call()
    for span in rot.SPANS:
        with rot.use(span):
            out = call()
        for i in (0, 1, 2, 3, 6, 7):
            assert torch.equal(out[i].view(torch.uint8), control[i].view(torch.uint8))
        z = decode(out[4], out[5], out[7][1])
        ref = torch.zeros_like(z)
        ref[:, ::span] = 4 * span**0.5
        torch.testing.assert_close(z, ref, rtol=0.065, atol=0)


def test_rebuild(tmp_path):
    from benchmarks import report_situ_tokens as report

    for f in (*report.DEFAULT.glob("tokens_*"), *report.DEFAULT.glob("clock_*.json")):
        (tmp_path / f.name).symlink_to(f.resolve())
    report.report(tmp_path)
    for name in report.TABLES:
        assert (tmp_path / (name + ".csv")).read_bytes() == (
            report.DEFAULT / (name + ".csv")
        ).read_bytes()


def test_clock_uses_pair_and_rounds_up(monkeypatch):
    from benchmarks import report_situ_tokens as report

    monkeypatch.setattr(
        report,
        "groups",
        lambda _: [
            {"span": k, "vs_mx": 1.31} for k in report.KEYS[1:] for _ in range(4)
        ],
    )
    budgets = report.budgets({})
    assert set(budgets) == set(report.KEYS[1:])
    for step in budgets.values():
        assert (step - 13) * 1.31 < 1488 <= (step - 12) * 1.31


def test_weak_directions_are_relative_to_the_same_control():

    from benchmarks import report_situ_tokens as report

    m = {
        "keys": report.KEYS[1:],
        "fields": ["update"],
        "cuts": [0, 1, 8, 32, 64, 128, 256, 384, 512],
    }
    arr = np.ones((16, 5, 1, 4, 18, 8))
    arr[:, 1, 0, 2, :, 5:] = 0.25
    arr[:, 2, 0, 2, :, :5] = 0.25
    arr[:, 3, 0, 3] = 4.0
    out = list(report.replay("muon", [(m, arr)] * 3))
    assert out[1]["tail_vs_16"] == 0.5
    assert out[2]["tail_vs_16"] == 1.0
    assert out[3]["local_vs_16"] == 2.0
    assert out[1]["wins"] == out[2]["wins"] == 33
