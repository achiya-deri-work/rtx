"""Paired SiTU backward packs preserve the unjoined estimator and partial VJPs."""

from dataclasses import replace

import pytest
import torch

from rtx.autotune.situ_eden import _search_space
from rtx.experimental_situ_eden import SiTUSchedule, situ_eden


@pytest.mark.parametrize(
    "bundle,path",
    [
        ("joined", "paired_join"),
        ("wide", "paired_wide"),
        ("wide64", "paired_wide"),
        ("evict64", "paired_evict"),
        ("corrected", "paired_corrected"),
    ],
)
def test_joined_mutations(bundle, path):
    with pytest.raises(ValueError, match=path):
        SiTUSchedule(adjoint_path=path)
    for d in (512, 1024, 3072):
        initial, axes, update = _search_space(
            4096, d, 1280, d, 170, True, rotation_size=16
        )
        joined = update(initial, "bundle", bundle)
        assert joined.adjoint_path == path
        if bundle in ("wide64", "evict64"):
            assert joined.down_k128 == (d <= 768)
            assert joined.joint_tile == ("64x32x128" if d <= 512 else "64x64x256")
            assert not update(joined, "joint_dy", False).joint_tile
            assert not update(joined, "adjoint_path", "paired").joint_tile
        parent = update(update(initial, "gate_path", "standard"), "pack_scales", False)
        rebuilt = update(parent, "adjoint_path", path)
        assert rebuilt.pack_scales and rebuilt.gate_path != "standard"
        for key, choices in axes.items():
            for value in choices:
                plan = update(joined, key, value)
                assert plan.batch_draws and plan.joint_round
                if plan.adjoint_path == path:
                    assert plan.joint_dy and plan.joint_peaks and plan.row_restore
                assert update(plan, "adjoint_path", path).adjoint_path == path
    for rotation, alpha in ((128, 0.5), (16, 0.75)):
        _, axes, _ = _search_space(4096, 512, 1280, 512, 170, True, alpha, rotation)
        assert path not in axes["adjoint_path"]
        assert bundle not in axes["bundle"]


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)
@pytest.mark.parametrize("mask", [7, 6, 5, 3, 4, 2, 1])
def test_joined_vjp(mask):
    torch.manual_seed(714)
    initial, _, update = _search_space(512, 512, 768, 384, 170, True, rotation_size=16)
    schedule = update(initial, "bundle", "joined")
    args = [
        torch.randn(shape, device="cuda", dtype=torch.bfloat16) * std
        for shape, std in [((512, 512), 1.0), ((1536, 512), 0.02), ((384, 768), 0.02)]
    ]
    args[0][0:32].zero_()
    args[0][40::32] *= 8
    dy = torch.randn(512, 384, device="cuda", dtype=torch.bfloat16) * 0.01
    dy[7::16].zero_()
    inputs = [x.requires_grad_() for i, x in enumerate(args) if (1 << i) & mask]
    records = []
    for path, tile in (
        ("paired", ""),
        ("paired_join", ""),
        ("paired_wide", ""),
        ("paired_wide", "64x64x256"),
        ("paired_evict", "64x64x256"),
        ("paired_corrected", "64x64x256"),
        ("paired_half", "64x64x256"),
        ("paired_join", "64x32x128"),
        ("paired_wide", "64x64x128"),
    ):
        torch.manual_seed(737)
        outputs = [
            situ_eden(
                *args,
                schedule=replace(schedule, adjoint_path=path, joint_tile=tile),
                rotation_size=16,
            )
            for _ in range(2)
        ]
        grads = [
            g for y in reversed(outputs) for g in torch.autograd.grad(y, inputs, dy)
        ]
        records.append([*outputs, *grads, torch.cuda.get_rng_state()])
    for expected, *others in zip(*records, strict=True):
        assert all(torch.equal(expected, value) for value in others)
        assert torch.isfinite(expected).all()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)
@pytest.mark.parametrize("bundle", ["wide", "evict64"])
def test_joined_saved_alignment(monkeypatch, bundle):
    from rtx.kernels import mxfp8_saved
    from rtx.kernels.situ_eden_adjoint import Derivative

    initial, _, update = _search_space(512, 512, 768, 384, 170, True, rotation_size=16)
    schedule = update(initial, "bundle", bundle)
    torch.manual_seed(417)
    args = [
        torch.randn(shape, device="cuda", dtype=torch.bfloat16)
        .mul_(std)
        .requires_grad_()
        for shape, std in [((512, 512), 1.0), ((1536, 512), 0.02), ((384, 768), 0.02)]
    ]
    dy = torch.randn(512, 384, device="cuda", dtype=torch.bfloat16) * 0.01
    launch = mxfp8_saved.launch
    calls = []

    def observe(op, *a, **kw):
        if isinstance(op, Derivative):
            calls.append((op.direction, op.wide_loads, op.stream_reads))
        return launch(op, *a, **kw)

    monkeypatch.setattr(mxfp8_saved, "launch", observe)

    def offset_pre(t):
        if t.dtype != torch.bfloat16 or t.shape != (512, 1536):
            return t
        shifted = t.new_empty(t.numel() + 8)[8:].view_as(t)
        assert shifted.data_ptr() % 32 == 16
        return shifted.copy_(t)

    def run(pack):
        torch.manual_seed(725)
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            y = situ_eden(*args, schedule=schedule, rotation_size=16)
        return torch.autograd.grad(y, args, dy)

    for a, b in zip(run(lambda t: t), run(offset_pre), strict=True):
        assert torch.equal(a, b)
    assert calls == [("paired", wide, bundle == "evict64") for wide in (True, False)]


def test_tile_qualification():
    with pytest.raises(ValueError, match="joint_tile"):
        SiTUSchedule(joint_tile="64x32x128")
    for width in (512, 768):
        base, axes, update = _search_space(
            4096, width, 1280, width, 170, True, rotation_size=16
        )
        assert update(base, "bundle", "wide64").joint_tile == (
            "64x32x128" if width == 512 else "64x64x256"
        )
        for choice in axes["joint_tile"]:
            plan = update(base, "joint_tile", choice)
            assert plan.joint_tile == choice
            if choice:
                assert plan.adjoint_path == "paired_wide"
                assert not update(plan, "adjoint_path", "paired").joint_tile
        assert "joint_tile" not in _search_space(4096, width, 1280, width, 170, True)[1]


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)
@pytest.mark.parametrize("kind", ["projection", "gate_up"])
def test_dense_packing_bytes(kind, monkeypatch):
    from rtx.experimental_situ_eden import _join_pair
    from rtx.kernels import mxfp8_saved
    from rtx.kernels.situ_partner_tile import DenseJoint

    torch.manual_seed(3341)

    def inputs(m, k):
        def rand(*shape):
            return torch.rand(*shape, device="cuda")

        x = torch.randint(256, (m, k // 2), device="cuda", dtype=torch.uint8)
        s = torch.randint(127, (m, k // 16), device="cuda", dtype=torch.uint8).view(
            torch.float8_e4m3fn
        )
        tmp = rand(k, m // 16).bfloat16()
        x[::7] = 0
        s.view(torch.uint8)[::9] = 0
        return [
            x,
            s,
            rand(1) * 0.01,
            rand(128),
            tmp,
            tmp.max().float().reshape(1),
            rand(k, m // 16),
        ]

    a, b = inputs(768, 384), inputs(512, 384)
    ops = []
    launch = mxfp8_saved.launch

    def check(op, *args):
        ops.append(isinstance(op, DenseJoint))
        return launch(op, *args)

    monkeypatch.setattr(mxfp8_saved, "launch", check)
    for offset in (0, 4):
        x = a[0]
        a[0] = x.new_empty(x.numel() + offset)[offset:].view_as(x).copy_(x)
        args = (a, b, 1, kind, "32x16", "16x16")
        ref = _join_pair(*args)
        for tile in ("64x32x128", "64x64x256", "64x64x128"):
            actual = _join_pair(*args, joint_tile=tile)
            assert ops[-1] == (offset == 0)
            for u, v in zip(actual, ref, strict=True):
                assert torch.equal(u.view(torch.uint8), v.view(torch.uint8))


def test_dense_half_choices():
    for m in (4096, 8192, 8320, 16384):
        initial, axes, update = _search_space(
            m, 1024, 2560, 1024, 170, True, rotation_size=16
        )
        eligible = m in (8192, 16384)
        assert ("paired_half" in axes["adjoint_path"]) == eligible
        assert ("half_grid" in axes["bundle"]) == eligible
        if eligible:
            parent = update(initial, "bundle", "one_grid")
            half = update(initial, "bundle", "half_grid")
            assert half == replace(parent, adjoint_path="paired_half")
            assert update(parent, "adjoint_path", "paired_half") == half
            assert update(half, "adjoint_path", "paired_evict") == parent
    for rotation, alpha in ((128, 0.5), (16, 0.75)):
        _, axes, _ = _search_space(8192, 512, 1280, 512, 170, True, alpha, rotation)
        assert "paired_half" not in axes["adjoint_path"]


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)
@pytest.mark.parametrize("m,shift", [(8192, 0), (8192, 8), (8320, 0)])
def test_hidden_half_packs(monkeypatch, m, shift):
    from rtx import experimental_situ_eden as eden

    torch.manual_seed(721)
    k, h = 384, 512

    def packed(n):
        return (
            torch.randint(256, (n, k // 2), device="cuda", dtype=torch.uint8),
            torch.rand(n, k // 16, device="cuda").to(torch.float8_e4m3fn),
        )

    a, sa = packed(m)
    b, sb = packed(h)
    pre = torch.randn(m * 2 * h + shift, device="cuda", dtype=torch.bfloat16)[
        shift:
    ].view(m, 2 * h)
    pre[::5].zero_()
    a[::7].zero_()
    aux = [
        torch.rand(m, device="cuda"),
        pre,
        torch.rand(128, device="cuda"),
        torch.rand(128, device="cuda"),
    ]
    factors = torch.tensor([0.05, 0.175], device="cuda")
    calls = []
    panels = eden._launch_hidden_panels

    def observe(*args, **kwargs):
        calls.append((args[8], kwargs["corrected"], kwargs["stream"]))
        return panels(*args, **kwargs)

    monkeypatch.setattr(eden, "_launch_hidden_panels", observe)

    def run(path):
        return eden._product(a, b, sa, sb, factors, aux, path, 16, rotation_size=16)

    expected = run("adjoint_paired_evict")
    corrected = run("adjoint_paired_corrected")
    for x, y in zip(expected, corrected, strict=True):
        assert torch.equal(x.view(torch.uint8), y.view(torch.uint8))
    actual = run("adjoint_paired_half")
    assert calls == ([(4096, False, True)] if m == 8192 and not shift else [])
    for x, y in zip(expected, actual, strict=True):
        assert torch.equal(x.view(torch.uint8), y.view(torch.uint8))


def test_save_pairs_mutation():
    initial, axes, update = _search_space(
        8192, 512, 1280, 512, 170, True, rotation_size=16
    )
    assert "pairs" in axes["gate_path"]
    parent = update(initial, "bundle", "one_grid")
    saved = update(initial, "bundle", "save_pairs")
    assert saved == replace(parent, gate_path="pairs", gate_warps=16)
    eight = update(saved, "gate_warps", 8)
    assert eight == replace(saved, gate_path="tma", gate_warps=8)
    assert update(eight, "gate_path", "pairs") == saved
    with pytest.raises(ValueError, match="schedule"):
        replace(saved, gate_warps=8)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)
@pytest.mark.parametrize("save", [False, True])
@pytest.mark.parametrize("e,k,h", [(1, 512, 1280), (1, 1024, 2560), (3, 384, 128)])
def test_gate_pairs_payload(e, k, h, save):
    from rtx.experimental_situ_eden import _product

    torch.manual_seed(912)

    def packed(n):
        return (
            torch.randint(256, (n, k // 2), device="cuda", dtype=torch.uint8),
            torch.rand(n, k // 16, device="cuda").to(torch.float8_e4m3fn),
        )

    a, sa = packed(256 * e)
    b, sb = packed(2 * h * e)
    eq = torch.rand(256 * e, device="cuda")
    eq[::5] = 0
    factors = torch.tensor([0.25, 0.01], device="cuda")

    def run(mode):
        return _product(a, b, sa, sb, factors, [eq], mode, 16, experts=e, save_pre=save)

    start = 0 if save else 1
    expected = run("gate_tma_row")
    got = run("gate_pairs_row")
    for x, y in zip(expected[start:], got[start:], strict=True):
        assert torch.equal(x.view(torch.uint8), y.view(torch.uint8))
