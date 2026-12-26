"""Dense SiTU product stream order must preserve the serial reduction and RNG."""

from dataclasses import replace

import pytest
import torch

from rtx import experimental_situ_eden as eden
from rtx.autotune.situ_eden import _search_space


def test_parallel_search_space():
    init, axes, update = _search_space(
        8192, 512, 1280, 512, 170, True, rotation_size=16
    )
    base = update(init, "bundle", "corrected")
    overlap = update(init, "bundle", "overlap")
    assert overlap == replace(base, down_parallel="dw_first")
    both = update(init, "bundle", "overlap_both")
    assert both == replace(overlap, gu_parallel="dw_first", gu_dw_tile="", dw_k128=True)
    for axis in ("down_parallel", "gu_parallel"):
        for value in axes[axis]:
            plan = update(init, axis, value)
            assert getattr(plan, axis) == value
            for key, choices in axes.items():
                for choice in choices:
                    child = update(plan, key, choice)
                    assert (
                        not getattr(child, axis) or child.adjoint_path in eden._JOINED
                    )
        for bad in (1, True, None, "x"):
            with pytest.raises(ValueError, match=axis):
                replace(base, **{axis: bad})
        with pytest.raises(ValueError, match=axis):
            replace(init, **{axis: "dw_first"})
        assert axis not in _search_space(8192, 512, 1280, 512, 170, True)[1]
    for axis in (
        "gate_staged",
        "row_restore",
        "joint_peaks",
        "pack_scales",
        "joint_dy",
    ):
        child = update(both, axis, False)
        assert not child.down_parallel and not child.gu_parallel


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)
@pytest.mark.parametrize(
    ("tile", "rows"),
    [("64x128", 512), ("64x64", 512), ("", 384), ("", 512), ("128x128_split2", 512)],
)
def test_parallel_products(tile, rows):
    torch.manual_seed(83)
    init, _, update = _search_space(rows, 512, 768, 384, 170, True, rotation_size=16)
    base = replace(
        update(init, "bundle", "corrected"), down_dw_tile=tile, gu_dw_tile=tile
    )

    def sample(m, k):
        return torch.randn(
            m, k, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )

    with torch.cuda.stream(torch.cuda.Stream()):
        args = sample(rows, 512), sample(1536, 512), sample(384, 768)
        dy = torch.randn(rows, 384, device="cuda", dtype=torch.bfloat16)

        def run(plan, partial):
            torch.cuda.manual_seed(17)
            y = eden.situ_eden(*args, schedule=plan, rotation_size=16)
            weights = args if not partial else args[1:]
            return y, *torch.autograd.grad(y, weights, dy), torch.cuda.get_rng_state()

        for name in ("dw_first", "hidden_first"):
            partial = name == "hidden_first" and tile == "64x128"
            args[0].requires_grad_(not partial)
            with torch.no_grad():
                args[0].normal_()
                dy[::5].zero_()
            ref = run(base, partial)
            got = run(
                replace(
                    base,
                    down_parallel=name,
                    gu_parallel="dw_first" if name == "dw_first" else "dx_first",
                ),
                partial,
            )
            for a, b in zip(ref, got, strict=True):
                assert torch.isfinite(a).all() and torch.equal(
                    a.view(torch.uint8), b.view(torch.uint8)
                )


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)
@pytest.mark.parametrize("gate", [False, True])
def test_product_contract(gate):
    def operand(rows, cols):
        return [
            torch.zeros(rows, cols // 2, dtype=torch.uint8, device="cuda"),
            torch.ones(rows, cols // 16, dtype=torch.float8_e4m3fn, device="cuda"),
        ]

    def product(m, n, k):
        a, sa = operand(m, k)
        b, sb = operand(n, k)
        return [a, b, sa, sb, torch.ones(2, device="cuda")]

    primary = product(512, 256, 384)
    if gate:
        primary[4] = torch.ones(512, device="cuda")
    else:
        primary.extend(
            [
                torch.ones(512, device="cuda"),
                torch.randn(512, 512, dtype=torch.bfloat16, device="cuda"),
                torch.rand(128, device="cuda"),
                torch.rand(128, device="cuda"),
            ]
        )
    weight = product(384, 256, 512)
    args = (
        primary,
        weight,
        "row_restore" if gate else "paired_corrected",
        "64x128",
        False,
        True,
    )
    # Torch 2.15 schema checking uses allclose on the FP8 inputs, whose
    # multiply is unsupported. Check for mutation and aliases bytewise.
    inputs = primary + weight
    before = [t.clone() for t in inputs]
    results = eden._paired_products(*args)
    storage = [t.untyped_storage().data_ptr() for t in inputs + results]
    assert len(set(storage)) == len(storage)
    for a, b in zip(inputs, before, strict=True):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
    torch.library.opcheck(
        eden._paired_products,
        args,
        test_utils=(
            "test_autograd_registration",
            "test_faketensor",
            "test_aot_dispatch_dynamic",
        ),
    )
    with pytest.raises(ValueError, match="dense SiTU"):
        eden._paired_products(primary, weight[:-1], *args[2:])
