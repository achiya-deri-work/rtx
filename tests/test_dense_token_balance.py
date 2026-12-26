"""Token balancing must affect only SiTU down dW at fixed state."""

import json

import pytest
import torch

gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)


@gpu
def test_gradient_isolation():
    from benchmarks import masked_token_balance as study

    src = study.src
    plan = study.train.SiTUSchedule(
        **json.loads((study.split.phase.ROOT / "d512" / "plans.json").read_bytes())[
            "situ"
        ]["nv"]
    )
    torch.manual_seed(218)

    def make(m, k, scale):
        return (
            torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * scale
        ).requires_grad_()

    x, g, w = make(8192, 512, 1), make(2560, 512, 0.02), make(512, 1280, 0.02)
    dy = torch.randn_like(x)
    state = torch.cuda.get_rng_state()

    def run(mode):
        torch.cuda.set_rng_state(state)
        out = src.situ(x, g, w, plan, mode)
        grads = torch.autograd.grad(out, (x, g, w), dy)
        return out, torch.cuda.get_rng_state(), *grads

    ref = run("nn")
    alt = run("balanced")
    for a, b in zip(ref[:-1], alt[:-1], strict=True):
        assert torch.equal(a, b)
    assert torch.isfinite(alt[-1]).all() and not torch.equal(ref[-1], alt[-1])


def test_invariance():
    from benchmarks.screen_down_balance import balance

    rng = torch.Generator().manual_seed(218)
    y = torch.randn(64, 32, dtype=torch.float64, generator=rng)
    z = torch.randn(64, 96, dtype=torch.float64, generator=rng)
    y[:16] = 0
    z[16:32] = 0
    y[32] *= 1e-6
    z[33] *= 1e-6
    f = balance(z.abs().amax(1), y.abs().amax(1))
    assert f.min() == 1 / 16 and f.max() == 16
    torch.testing.assert_close(
        (y * f[:, None]).T @ (z / f[:, None]), y.T @ z, rtol=1e-12, atol=1e-12
    )


@gpu
def test_signed_factors():
    from benchmarks import dense_token_balance as src
    from benchmarks.screen_down_balance import balance

    torch.manual_seed(884)
    m = 384
    dy = torch.randn(m, 512, device="cuda", dtype=torch.bfloat16)
    dy[0:16] = 0
    dy[32::16] *= 1e-5
    scale = (
        torch.rand(m, 80, device="cuda")
        * (torch.arange(m, device="cuda")[:, None] % 16) ** 2
    )
    scale[16:32] = 0
    scale = scale.to(torch.float8_e4m3fn)
    packed = (
        scale.view(m // 128, 4, 32, 10, 2, 4)
        .permute(0, 3, 4, 2, 1, 5)
        .contiguous()
        .view(m, 80)
    )
    sx, sw = torch.rand(2, 128, device="cuda").unbind()
    a = src.dual(dy, sx, sw, packed)
    factor = balance(scale.float().amax(1), dy.float().abs().amax(1))
    signs = torch.where(sw.repeat(m // 128) < 0.5, -1.0, 1.0)
    torch.testing.assert_close(a[-1], signs / factor, atol=1e-7, rtol=1e-6)
    b = src.eden._dual_peaks(dy, sx, sw)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) and a[4][0] == b[4][0]
    assert a[3].isfinite().all() and a[4][1] == a[3].float().amax()
    with pytest.raises(ValueError):
        src.dual(dy, sx, sw, packed[:128])


def test_archive(tmp_path):
    from benchmarks import report_token_balance as audit

    for ext in ("json", "npz"):
        for path in audit.DEFAULT.glob(f"*.{ext}"):
            (tmp_path / path.name).symlink_to(path.resolve())
    audit.report(tmp_path)
    for name in ("operands.csv", "scores.csv", "replay.csv", "blocks.csv", "norms.csv"):
        assert (tmp_path / name).read_bytes() == (audit.DEFAULT / name).read_bytes()


def test_times():
    from hashlib import sha256

    from benchmarks import report_token_balance as audit
    from benchmarks import verify_token_balance as verify

    for opt in audit.base.audit.phase.OPTS:
        phase = audit.base.audit.phase
        records = phase.load_pair(phase.DEFAULT, opt, 741)
        ref = records["nn"][1]
        raw = json.loads((audit.DEFAULT / f"direct_{opt}.json").read_bytes())
        data = json.loads((audit.DEFAULT / f"updates_{opt}.json").read_bytes())
        for r in (raw, data):
            assert r["device"] == ref["device"] and r["torch"] == ref["torch"]
        audit.base.check_sources(
            raw["source"],
            (
                *audit.VERIFY,
                "compare_down_source.py",
                "compare_fused_situ_eden.py",
                "compare_situ_backward.py",
            ),
        )
        audit.base.check_sources(
            data["source"],
            (*audit.VERIFY, "compare_down_updates.py", "compare_masked_updates.py"),
        )
        plan = verify.exp.split.phase.ROOT / "d512" / "plans.json"
        assert raw["plan"] == sha256(plan.read_bytes()).hexdigest()
        assert len({n for _, n in raw["checks"]}) == 3
        assert all(0 < v < 5 for group in verify.ratios(raw).values() for v in group)
        assert data["init"] == ref["init"] and data["data"] == ref["data"]
        assert [r["step"] for r in data["checks"]] == [12, 140, 268, 396, 524]
        for key in ("balanced", "early"):
            arm = json.loads((audit.DEFAULT / f"{opt}741_{key}.json").read_bytes())
            assert data["history"][key] == arm["history"][:524]
        assert data["history"]["nn"] == ref["history"]["B"][:524]
        assert data["history"]["mx"] == records["mm"][1]["history"]["A"][:524]
        assert len(data["rows"]) == 64
        for k, v in data["pairs"].items():
            left, right = k.split("_to_")
            assert v == verify.timing.timing.paired(data["rows"], left, right)
