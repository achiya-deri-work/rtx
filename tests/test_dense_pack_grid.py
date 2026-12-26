"""The single-grid SiTU pack must agree with all three separate kernels."""

from dataclasses import replace

import pytest
import torch

from benchmarks.probe_dense_pack import separate
from rtx import experimental_situ_eden as eden
from rtx.autotune.situ_eden import _search_space

gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="Requires SM120",
)


def test_pack_grid_mutations():
    init, axes, update = _search_space(
        8192, 512, 1280, 512, 170, True, rotation_size=16
    )
    parent = update(init, "bundle", "evict64")
    combined = update(init, "bundle", "one_grid")
    assert combined == replace(parent, joint_pack="x4")
    for grid in axes["joint_pack"]:
        plan = update(parent, "joint_pack", grid)
        assert plan == replace(parent, joint_pack=grid)
        for key in ("joint_peaks", "gate_staged", "linear_pack", "gate_stripe"):
            simple = update(plan, key, False)
            assert not simple.joint_pack
            if grid:
                assert update(simple, "joint_pack", grid).joint_pack == grid
        assert not update(plan, "gate_path", "standard").joint_pack
    for bad in ("x3", "w0", False, 4):
        with pytest.raises(ValueError):
            replace(parent, joint_pack=bad)
    for options in ({"alpha": 0.33, "rotation_size": 16}, {"rotation_size": 128}):
        _, axes, _ = _search_space(8192, 512, 1280, 512, 170, True, **options)
        assert "joint_pack" not in axes


@gpu
@pytest.mark.parametrize("offset", [0, 1])
def test_situ_three_packs(offset):
    torch.manual_seed(541)

    def tensor(m, n):
        return torch.randn(m * n + offset, device="cuda", dtype=torch.bfloat16)[
            offset:
        ].view(m, n)

    with torch.cuda.stream(torch.cuda.Stream()):
        x, gu, down = tensor(512, 384), tensor(1280, 384), tensor(256, 640)
        for a in (x, gu, down):
            a[1::11].zero_()
            a[2::5].mul_(37)
        r, ones, f = eden._peaks(x, gu, down, 0.5, True)
        args = (x, gu, down, r, ones, f)
        expected = separate(*args)
        for key in eden._PACK_GRIDS:
            got = eden._pack_grid(*args, key)
            for a, b in zip(expected, got, strict=True):
                assert a.stride() == b.stride()
                assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
        with pytest.raises(ValueError, match="Unknown"):
            eden._pack_grid(*args, "x3")
        if not offset:
            torch.library.opcheck(eden._pack_grid, (*args, "x4"))


@gpu
def test_changed_inputs_saved_state():
    torch.manual_seed(71)
    p, _, update = _search_space(512, 512, 768, 384, 170, True, rotation_size=16)
    control = update(p, "bundle", "evict64")

    def sample(m, k):
        return torch.randn(
            m, k, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )

    args = sample(512, 512), sample(1536, 512), sample(384, 768)
    dy = torch.randn((512, 384), device="cuda", dtype=torch.bfloat16)

    def run(plan):
        torch.cuda.manual_seed(709)
        y = eden.situ_eden(*args, schedule=plan, rotation_size=16)
        return y, *torch.autograd.grad(y, args, dy), torch.cuda.get_rng_state()

    for grid in ("x4", "w4"):
        with torch.no_grad():
            args[0].normal_()
        ref = run(control)
        actual = run(replace(control, joint_pack=grid))
        for a, b in zip(ref, actual, strict=True):
            assert torch.isfinite(b).all()
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def test_qualified_grid_archive(tmp_path):
    from benchmarks.report_dense_pack import ROOT, report

    report(ROOT, tmp_path)
    for name in ("packs.csv", "updates.csv"):
        assert (tmp_path / name).read_bytes() == (ROOT / name).read_bytes()


@pytest.mark.parametrize("bad", ["grid", "history", "order"])
def test_archive_rejects_wrong_arm(tmp_path, bad):
    import json

    from benchmarks.report_dense_pack import ROOT, checked

    record = json.loads((ROOT / "packrun0.json").read_bytes())
    if bad == "grid":
        record["packs"] = ["w4"]
    elif bad == "history":
        record["history"]["x4"][501][0] += 0.1
    else:
        record["rows"][0], record["rows"][1] = record["rows"][1], record["rows"][0]
    (tmp_path / "packrun0.json").write_text(json.dumps(record))
    with pytest.raises(AssertionError):
        checked(tmp_path, "packrun0")
