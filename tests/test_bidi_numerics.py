"""The checkpoint diagnostic must not silently change softmax or packing."""

import pytest
import torch

from benchmarks.study_bidi_gradients import gradient_variants, relative, sums
from benchmarks.study_bidi_numerics import decoded, policies, quantize


def test_quantize_power_boundary_and_tail():
    x = torch.zeros(33, 64)
    x[:2, 0] = torch.tensor([448.0, 2.0**-9])
    x[-1, 0] = 2.0**-9
    x[0, 32] = 449.0
    x[1, 32] = 2.0**-9
    got = quantize(x)
    assert got[1, 0] == got[-1, 0] == 2.0**-9
    assert got[1, 32] == 0.0
    assert quantize(x, square=False)[1, 32] == 2.0**-9
    assert torch.isfinite(got).all()


def test_tail_policy():
    assert policies(18)["tail_3"] == ["panels"] * 15 + ["bf16"] * 3
    assert policies(18)["wide_15"] == policies(18)["tail_3"]


def test_local_oracle_matches_autograd():
    rng = torch.Generator().manual_seed(63)
    q, k, v, dy = (torch.randn(2, 35, 64, generator=rng) for _ in range(4))
    ref, variants, metrics = gradient_variants(q, k, v, torch.zeros_like(v), dy)
    for x in (q, k, v):
        x.requires_grad_()
    out = ((q @ k.mT) / 8).softmax(-1) @ v
    for a, b in zip(torch.autograd.grad(out, (q, k, v), dy), ref, strict=True):
        torch.testing.assert_close(a, b)
    for i in (0, 1):
        torch.testing.assert_close(variants["wide_p_dv"][i], variants["current"][i])
    torch.testing.assert_close(variants["wide_ds"][2], variants["current"][2])
    assert torch.isfinite(torch.stack(list(metrics.values()))).all()
    torch.testing.assert_close(relative(sums(dy, dy)), torch.tensor([0.0, 1.0], dtype=torch.double))


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12, reason="requires RTX SM12x"
)
def test_square_decode_resets_at_sequence_boundaries():
    x = torch.randn(101, 8, 64, dtype=torch.bfloat16, device="cuda")
    x[:27] *= 2.0**10
    cu = torch.tensor([0, 27, 27, 101], device="cuda", dtype=torch.int32)
    expected = torch.cat([quantize(t.transpose(0, 1)).transpose(0, 1) for t in (x[:27], x[27:])])
    torch.testing.assert_close(decoded(x, cu, 128).float(), expected, rtol=0, atol=0)
