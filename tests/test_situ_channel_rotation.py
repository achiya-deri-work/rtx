"""Independent input-gradient axis and partner checks for the D512 graph."""

import json

import pytest
import torch

from benchmarks import report_situ_joint as joint
from benchmarks import situ_channel_rotation as rot
from rtx import experimental_situ_eden as eden

cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="Requires SM120",
)


def test_keys():
    original = rot.tok.dual.DualGradient
    for k, (d, g, t) in rot.PLANS.items():
        with rot.use(k):
            op = rot.tok.dual.DualGradient()
            assert (op.channels, op.tokens) == (d, t)
            assert type(rot.tok.dual.DualGradient(rotated=False)) is original
    assert rot.tok.dual.DualGradient is original
    with pytest.raises(ValueError), rot.use("bad"):
        pass


@cuda
def test_orthogonal_inputs():
    from benchmarks.measure_down_operands import decode

    gen = torch.Generator(device="cuda").manual_seed(92)
    y = torch.randn(256, 256, device="cuda", generator=gen).bfloat16()
    y[:5] = 0
    sx, sw = torch.rand(2, 128, device="cuda", generator=gen)

    def source():
        return [
            torch.full((256, 128), 0x22, dtype=torch.uint8, device="cuda"),
            torch.full((256, 16), 128.0, device="cuda").to(torch.float8_e4m3fn),
            torch.full((1,), 1 / 32, device="cuda"),
            torch.ones(128, device="cuda"),
            torch.ones(256, 16, device="cuda", dtype=torch.bfloat16),
            torch.ones(1, device="cuda"),
            torch.full((256, 16), 0.5, device="cuda"),
        ]

    for k, (d, _, t) in rot.PLANS.items():
        with rot.use(k):
            out = eden._dual_peaks(y, sx, sw)
            partner = eden._join_pair(
                source(),
                source(),
                1,
                "projection",
                "16x16",
                "16x16",
                joint_tile="64x32x128",
            )
        for i, (n, sign, data) in enumerate(((d, sx, y), (t, sw, y.T))):
            h = torch.ones(1, 1, device="cuda")
            while h.shape[0] < n:
                h = torch.kron(h, h.new_tensor([[1, 1], [1, -1]]))
            signed = data.float() * torch.where(sign.repeat(2) < 0.5, -1.0, 1.0)
            x = (signed.reshape(-1, n) @ (h * n**-0.5)).reshape(-1, 16)
            w, s = out[2 * i : 2 * i + 2]
            idx = torch.stack([w & 15, w >> 4], -1).reshape(-1, 16).long()
            q = x.new_tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])[idx % 8] * torch.where(
                idx < 8, 1.0, -1.0
            )
            dot = (x * q).sum(-1)
            scale = torch.where(dot > 0, x.square().sum(-1) / dot, 0.0)
            torch.testing.assert_close(s.flatten().float(), scale, atol=0, rtol=0.004)
            assert (q[x.abs().amax(-1) == 0] == 0).all()
            j = 4 * i
            got = decode(partner[j], partner[j + 1], partner[j + 3][1])
            ref = torch.zeros_like(got)
            ref[:, ::n] = 4 * n**0.5
            torch.testing.assert_close(got, ref, rtol=0.065, atol=0)


@cuda
def test_derivative_isolation():
    plan = json.loads((joint.wide.ROOT / "d512/plans.json").read_bytes())["situ"]["nv"]
    gen = torch.Generator(device="cuda").manual_seed(995)
    args = [
        torch.randn(*s, device="cuda", generator=gen)
        .mul_(f)
        .bfloat16()
        .requires_grad_()
        for s, f in [((1024, 512), 1), ((2560, 512), 0.02), ((512, 1280), 0.02)]
    ]
    dy = torch.randn(args[0].shape, device="cuda", generator=gen).bfloat16()

    def call():
        torch.cuda.manual_seed(557)
        y = eden.situ_eden(*args, schedule=eden.SiTUSchedule(**plan), rotation_size=16)
        return y, *torch.autograd.grad(y, args, dy), torch.cuda.get_rng_state()

    ref = call()
    for k, (d, g, t) in rot.PLANS.items():
        with rot.use(k) as counts:
            out = call()
        assert counts == {"dy": 1, "x": 1, "gate": 1, "z": 1}
        for a, b, same in zip(
            ref, out, [True, d == g == 16, d == t == 16, t == 16, True], strict=True
        ):
            assert torch.isfinite(b).all() and torch.equal(a, b) == same
            if not same:
                assert (
                    torch.nn.functional.cosine_similarity(
                        a.float().flatten(), b.float().flatten(), dim=0
                    )
                    > 0.91
                )


def test_interaction():
    from benchmarks import report_situ_channels as audit

    # A positive interaction means two separate loss reductions overlap.
    loss = {
        "16": 0.50,
        "down": 0.48,
        "gate": 0.47,
        "both": 0.46,
        "1": 0.49,
        "all": 0.44,
    }
    e = audit.effects(loss)
    assert e["dx_interaction"] == pytest.approx(0.01)
    assert e["axes_interaction"] == pytest.approx(-0.01)
    assert audit.PLANS == {k: list(v) for k, v in rot.PLANS.items()}


@pytest.mark.parametrize("damage", ["first_grad", "order", "axis", "timing"])
def test_control_mismatch(tmp_path, damage):
    from benchmarks import report_situ_channels as audit

    name = "tokens_adamw741.json"
    r = json.loads((audit.DEFAULT / name).read_bytes())
    if damage == "first_grad":
        r["history"]["1"][0][2] += 0.1
    elif damage == "order":
        r["rows"].reverse()
    elif damage == "axis":
        r["plans"]["down"][1] = 1
    else:
        r["rows"][0]["phase_ms"][1] = 0
    (tmp_path / name).write_text(json.dumps(r))
    with pytest.raises(AssertionError):
        audit.training(tmp_path, "adamw", 741)


def test_regenerate(tmp_path):
    from benchmarks import report_situ_channels as audit

    for f in audit.DEFAULT.iterdir():
        if f.suffix in (".json", ".npz"):
            (tmp_path / f.name).symlink_to(f.resolve())
    audit.report(tmp_path)
    for t in audit.TABLES:
        path = t + ".csv"
        assert (tmp_path / path).read_bytes() == (audit.DEFAULT / path).read_bytes()
