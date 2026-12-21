"""Shape, precision and replay gates for the two Arm D Gram implementations."""

import pytest
import torch

from benchmarks.sparse_muon import (
    MuonPolicy,
    direct,
    matrices,
    prepare,
    selected_rows,
    solve,
    update_bank,
    update_experts,
)

sm120 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120",
)


def test_physical_banks_have_independent_short_axis_views():
    gu = torch.arange(1024 * 768).view(1024, 768)
    down = torch.arange(1536 * 256).view(1536, 256)
    for j, x in enumerate(matrices(gu, False)):
        assert x.data_ptr() == gu[256 * j].data_ptr()
    d = matrices(down, True)
    assert d.shape == (2, 256, 768)
    assert d[1].data_ptr() == down[768].data_ptr()
    assert torch.equal(d[1, 4], down[768:, 4])
    with pytest.raises(ValueError):
        matrices(gu[:256], False)
    with pytest.raises(ValueError):
        solve(torch.empty(1, 256, 768, dtype=torch.float16), "cluster")
    with pytest.raises(TypeError):
        solve(torch.empty(1, 64, 768), "cta")


def test_selection_is_per_matrix_and_stable_on_ties():
    m = torch.zeros(2, 256, 768)
    m[1, -1].fill_(1)
    ix = selected_rows(m, 64)
    assert ix[0].tolist() == list(range(64))
    assert ix[1].tolist() == [255, *range(63)]
    x = prepare(m, ix)
    assert x[0].count_nonzero() == 0
    assert x[1, 1:].count_nonzero() == 0
    assert x[1].float().norm().item() == pytest.approx(1.0, abs=1e-3)


@sm120
@pytest.mark.parametrize("mode", ["cta", "cluster"])
def test_gram_replay(mode):
    torch.manual_seed(841)
    with torch.cuda.stream(torch.cuda.Stream()):
        x = torch.randn(7, 64, 768, device="cuda")
        x[0].zero_()
        x[1] = x[1, 0].clone()
        x[2, :, :384] = 0
        x = prepare(x, None)
        solve(x, mode)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            y = solve(x, mode)
        for _ in range(3):
            graph.replay()
            ref = direct(x)
            assert torch.isfinite(y).all()
            assert (ref - y).abs().max() < 0.01
            assert (
                (ref - y).norm(dim=(1, 2)) / ref.norm(dim=(1, 2)).clamp_min(1e-6)
            ).max() < 0.02
            same = y.clone()
            graph.replay()
            assert torch.equal(same, y)
            x.copy_(x.roll(1, 0))


@sm120
@pytest.mark.parametrize(
    "rows,backend,policy",
    [
        (64, "cta", MuonPolicy()),
        (64, "cluster", MuonPolicy()),
        (256, "torch", MuonPolicy()),
        (64, "cta", MuonPolicy(select_by="direction")),
        (64, "cluster", MuonPolicy(select_by="direction")),
        (64, "cta", MuonPolicy(nesterov=False, fraction_scale=True)),
        (256, "torch", MuonPolicy(nesterov=False)),
    ],
)
@torch.no_grad()
def test_expert_update(rows, backend, policy):
    torch.manual_seed(842)
    with torch.cuda.stream(torch.cuda.Stream()):
        lr = torch.tensor(0.00035, device="cuda")
        clip = torch.tensor(1.0, device="cuda")
        banks = []
        refs = []
        for j in range(2):
            w = torch.randn((1536, 256) if j else (1024, 768), device="cuda") * 0.02
            p = w.bfloat16()
            p.grad = torch.zeros_like(p)
            m = torch.zeros_like(matrices(w, j).contiguous())
            pk = p.new_empty(p.numel() // 128)
            banks.append((p, w, m, pk))
            refs.append((w.clone(), torch.zeros_like(w)))

        def run():
            update_experts(banks, lr, clip, rows=rows, backend=backend, policy=policy)

        lr.zero_()
        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            run()
        lr.fill_(0.00035)
        for t in range(4):
            clip.fill_(0.5 if t % 2 else 1.0)
            old = []
            for j, ((p, w, m, pk), (z, mw)) in enumerate(zip(banks, refs, strict=True)):
                if t:
                    p.grad.normal_(std=1e-5 if t == 1 else 0.001)
                old.append(z.clone())
                update_bank(
                    z,
                    p.grad,
                    mw,
                    torch.empty_like(p),
                    torch.empty_like(pk),
                    lr,
                    clip,
                    down=j,
                    rows=rows,
                    backend="torch",
                    eye=None,
                    policy=policy,
                )
            graph.replay()
            for j, ((p, w, m, pk), (z, mw)) in enumerate(zip(banks, refs, strict=True)):
                assert torch.equal(p, w.bfloat16())
                assert torch.equal(pk, p.view(-1, 128).abs().amax(dim=1))
                torch.testing.assert_close(m, matrices(mw, j), atol=1e-9, rtol=1e-5)
                assert (w - z).norm() < 0.02 * (z - old[j]).norm() + 1e-7


@pytest.mark.parametrize("down", [False, True])
@torch.no_grad()
def test_torch_nesterov_and_lr(monkeypatch, down):
    """Isolate the recurrence and LR from the BF16 vs FP16 solver difference."""
    from torch.optim import _muon

    from benchmarks import sparse_muon

    torch.manual_seed(137)
    lr = 0.00035
    w = torch.randn((768, 256) if down else (512, 768)) * 0.02
    m = torch.zeros_like(w)
    params = [p.clone() for p in w.split(768 if down else 256)]
    opt = torch.optim.Muon(
        params,
        lr=lr,
        weight_decay=0.1,
        momentum=0.95,
        nesterov=True,
        adjust_lr_fn="match_rms_adamw",
    )
    torch_inputs = []

    def intercept(direction, *_):
        torch_inputs.append(direction.clone())
        return torch.ones_like(direction)

    def check(x, *_):
        expected = torch.stack(torch_inputs)
        if down:
            expected = expected.mT
        torch.testing.assert_close(x, prepare(expected, None), rtol=0.002, atol=1.0e-7)
        return torch.ones_like(x)

    monkeypatch.setattr(_muon, "_zeropower_via_newtonschulz", intercept)
    monkeypatch.setattr(sparse_muon, "solve", check)
    for clip in (1.0, 0.375, 1.0):
        torch_inputs.clear()
        grad = torch.randn_like(w, dtype=torch.bfloat16) * 0.001
        for p, g in zip(params, grad.split(768 if down else 256), strict=True):
            p.grad = g.float() * clip
        opt.step()
        update_bank(
            w,
            grad,
            m,
            torch.empty_like(grad),
            grad.new_empty(w.numel() // 128),
            torch.tensor(lr),
            torch.tensor(clip),
            down=down,
            rows=256,
            backend="torch",
            eye=None,
        )
        torch.testing.assert_close(w, torch.cat(params), rtol=1e-6, atol=2e-8)
        ema = torch.cat([opt.state[p]["momentum_buffer"] for p in params])
        torch.testing.assert_close(m * (0.05 / 0.95), ema, rtol=1e-5, atol=1e-9)


def test_selected_lr_and_control():
    from torch.optim._muon import _adjust_lr

    scale = _adjust_lr(1.0, "match_rms_adamw", torch.Size((64, 768)))
    assert MuonPolicy().lr_scale(64) == scale == MuonPolicy().lr_scale(256)
    assert MuonPolicy(fraction_scale=True).lr_scale(64) == 2 * scale
    with pytest.raises(ValueError):
        MuonPolicy(nesterov=False, select_by="direction")
