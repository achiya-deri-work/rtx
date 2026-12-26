"""Exact current-weight factors across replayed H128 optimizer updates."""

import pytest
import torch
from test_situ_eden import gpu

from benchmarks.compare_situ_publish import Update, factors, summaries
from rtx.experimental_situ_step import _update_factors, _weight_factors


@gpu
@pytest.mark.parametrize("optimizer", ["adamw", "muon"])
@pytest.mark.parametrize("compact", [False, True])
@torch.no_grad()
def test_exact_replayed_update(optimizer, compact):
    torch.manual_seed(325)
    with torch.cuda.stream(torch.cuda.Stream()):
        original = [
            torch.randn(shape, device="cuda").mul_(0.02).bfloat16()
            for shape in [(4, 256, 256), (4, 256, 128)]
        ]
        grads = [torch.zeros_like(p) for p in original]
        runs = []
        for collect in (False, True):
            update = Update([p.clone() for p in original], optimizer, collect, compact)
            update(grads)
            update.restore(original)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                norm = update(grads)
                if collect:
                    result = factors(update.peaks)
            runs.append((update, graph, norm))
        for std in [0.0, 0.001, 1.0, 1e-8]:
            for g in grads:
                g.normal_(std=std)
                g[0].zero_()
            for opt, graph, _ in runs:
                for buf in opt.banks:
                    buf.fill_(float("nan"))
                graph.replay()
            (base, _, norm0), (test, _, norm1) = runs
            assert torch.equal(norm0, norm1)
            for a, b in zip(
                (*base.params, *base.state), (*test.params, *test.state), strict=True
            ):
                assert torch.equal(a, b)
            for p, master in zip(test.params, test.masters, strict=True):
                assert torch.equal(p, master.bfloat16())
            torch.testing.assert_close(
                test.peaks, summaries(test.params, compact), rtol=0, atol=0
            )
            assert torch.equal(result, _weight_factors(*test.params))


@gpu
def test_update_factors_boundaries():
    for n in (4, 1024, 12288):
        data = torch.zeros(3 * n, device="cuda")
        for a, b in [(0, 1e-30), (0.0625, 0.25), (float("inf"), float("nan"))]:
            data[2 * n - 1] = a
            data[-1] = b
            expected = data[[2 * n - 1, -1]].clamp_min(1e-20) * (1 / 1536)
            torch.testing.assert_close(
                _update_factors(data), expected, rtol=0, atol=0, equal_nan=True
            )
    for bad in [
        data[:0],
        data[:11],
        data[:12].bfloat16(),
        data[:12].view(3, 4),
        data[::2],
        data[1:13],
    ]:
        with pytest.raises(ValueError):
            _update_factors(bad)


@gpu
@pytest.mark.parametrize("compiled", [True, False])
def test_joint_input_and_peak_reduction(compiled):
    from rtx.experimental_situ_eden import _peaks
    from rtx.experimental_situ_step import _published_peaks

    for e, d in [(4, 256), (36, 768)]:
        x = torch.randn(256, d, device="cuda", dtype=torch.bfloat16)
        x[0].zero_()
        g = x.new_empty(256 * e, d).normal_()
        w = x.new_empty(e * d, 128).normal_()
        for scale in (1, 1e-27, 0):
            g.mul_(scale)
            w.mul_(scale)
            r, _, f = _peaks(x, g, w, 0.5, compiled, e)
            result = _published_peaks(x, *summaries((g, w)), e, compiled)
            torch.testing.assert_close(result, (r, f), rtol=0, atol=0)
        with pytest.raises(ValueError):
            _published_peaks(x, *summaries((g, w)), e + 1, compiled)


@gpu
@torch.no_grad()
def test_clipped_master_adamw():
    torch.manual_seed(830)
    weights = [
        torch.randn(shape, device="cuda").mul_(0.02).bfloat16()
        for shape in [(4, 256, 256), (4, 256, 128)]
    ]
    update = Update(weights, "adamw", True)
    refs = [torch.nn.Parameter(p.float()) for p in weights]
    reference = torch.optim.AdamW(
        refs, lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1, foreach=False
    )
    for std in (1e-10, 0.1, 0.001, 0.0):
        grads = [torch.randn_like(w).mul_(std) for w in weights]
        for param, g in zip(refs, grads, strict=True):
            param.grad = g.float()
        norm = torch.nn.utils.clip_grad_norm_(refs, 1.0)
        reference.step()
        torch.testing.assert_close(update(grads), norm)
        for i, param in enumerate(refs):
            torch.testing.assert_close(update.masters[i], param, atol=1e-7, rtol=1e-6)
            for state, key in (
                (update.first, "exp_avg"),
                (update.second, "exp_avg_sq"),
            ):
                torch.testing.assert_close(
                    state[i], reference.state[param][key], rtol=2e-5, atol=1e-10
                )
