import pytest
import torch

from benchmarks import muon_selective_correction as selective
from benchmarks.direct_scale_probe import projection as reference
from benchmarks.muon_forward_correction import projection as full


def test_role_coverage():
    assert set(selective.MODES) == {"v", "vo", "qkv", "o", "qk", "qko"}
    for mode in selective.MODES:
        rows = selective.span(mode, 1536)
        assert (list(range(*rows)) if rows else []) == [
            i for i in range(1536) if "qkv"[i // 512] in mode
        ]
        assert selective.span(mode, 512) == ((0, 512) if "o" in mode else None)
    with pytest.raises(ValueError):
        selective.span("q", 1536)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("n", [1536, 512])
def test_slices_and_draws(compiled, n):
    torch.manual_seed(912)
    x = torch.randn(
        8, 512, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    w = (torch.randn(n, 512, device="cuda", dtype=x.dtype) * 0.02).requires_grad_()
    dy = torch.randn(8, 512, n, device="cuda", dtype=x.dtype)
    with torch.no_grad():
        a = reference(x, w, mode="base", reserve=False)
        b = full(x, w, "both")

    def layer(x, w, mode):
        if mode == "base":
            return reference(x, w, mode="base", reserve=False)
        return selective.projection(x, w, mode)

    if compiled:
        torch.compiler.reset()
        layer = torch.compile(
            layer, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
        )
    state = torch.cuda.get_rng_state()
    for mode in ("base", *selective.MODES):
        torch.cuda.set_rng_state(state)
        y = layer(x, w, mode)
        for label, z, control, corrected in zip(
            "qkv" if n == 1536 else "o",
            y.split(512, -1),
            a.split(512, -1),
            b.split(512, -1),
            strict=True,
        ):
            assert torch.equal(
                z, corrected if mode != "base" and label in mode else control
            )
        grads = torch.autograd.grad(y, (x, w), dy)
        if mode == "base":
            expected = grads
            end = torch.cuda.get_rng_state()
        else:
            assert all(torch.equal(u, v) for u, v in zip(grads, expected, strict=True))
            assert torch.equal(end, torch.cuda.get_rng_state())


def test_effects_include_interactions():
    from benchmarks.report_selective_correction import effects

    # QK alone reduces loss by 3. V alone by 2. O contributes 1 only
    # when V is already enabled, split equally in order-averaged attribution.
    scores = {
        "base": 10,
        "qk": 7,
        "v": 8,
        "o": 10,
        "vo": 7,
        "qkv": 5,
        "qko": 7,
        "both": 4,
    }
    result = effects(scores)
    assert result["interaction", "v+o"] == -1
    assert result["interaction", "qk+o"] == 0
    assert result["attribution", "qk"] == -3
    assert result["attribution", "v"] == -2.5
    assert result["attribution", "o"] == -0.5
    with pytest.raises(ValueError):
        effects({k: v for k, v in scores.items() if k != "both"})


def test_three_way_interaction():
    from benchmarks.report_selective_correction import CELLS, ROLES, effects

    result = effects({k: 3.0 if k == "both" else 0.0 for k in CELLS})
    for role in ROLES:
        assert result["attribution", role] == 1.0
        assert result["marginal", role] == 0.75
