"""On-chip H128 expert schedules, including opt-in tuning and compiled reuse."""

from types import SimpleNamespace

import pytest
import torch

import rtx
from benchmarks.compare_situ_mx import inputs
from rtx._frozen_situ import ForwardPlan, FrozenNV, _plans, _with_inline
from rtx._inline_situ import schedules

gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)


def test_search_space():
    with rtx.inference() as session:
        assert not session.tune_inline_situ
    with (
        pytest.raises(TypeError, match="tune_inline_situ"),
        rtx.inference(tune_inline_situ=1),
    ):
        pass
    for d in (512, 768, 1024):
        for c in (4, 16, 17, 64):
            space = schedules(d, c)
            fast = schedules(d, c, shortlist=True)
            assert set(fast) < set(space)
            assert len(set(space)) == len(space)
            assert {p.rows for p in space} == ({16} if c <= 16 else {16, 32})
            assert {p.stages for p in fast} == {1, 2, 3}
            assert {p.warps for p in fast} == {8, 16}
            assert all(d % p.tile_k == 0 and p.tile_k * p.stages <= d for p in space)
    assert not schedules(768, 65) and not schedules(384, 32)


@pytest.mark.parametrize(
    "n,c,k,h,square,enabled",
    [
        (512, 64, 4, 128, True, True),
        (640, 40, 2, 128, True, True),
        (513, 40, 2, 128, True, False),
        (1024, 128, 4, 128, True, False),
        (256, 32, 4, 128, False, False),
        (256, 32, 4, 256, False, False),
        (64, 32, 16, 128, True, False),
    ],
)
def test_scope(n, c, k, h, square, enabled):
    x, ids, inv = (torch.empty(s, device="meta") for s in ((n, 512), (32, c), (n, k)))
    bank = SimpleNamespace(e=32, h=h, square_weights=square, panel=0)
    original = _plans(x, ids, inv, h)
    plans = _with_inline(original, bank, x, ids, inv)
    assert plans[0] == original[0]
    assert tuple(p for p in plans if not p.gate.startswith("inline_")) == original
    assert (plans != original) == enabled


@gpu
@torch.no_grad()
@pytest.mark.parametrize(
    "d,c,name",
    [
        (512, 4, "16_512_16_1"),
        (768, 24, "32_256_16_3"),
        (512, 48, "32_64_8_2"),
        (1024, 64, "16_128_8_3"),
    ],
)
def test_reuse(d, c, name):
    (x, g, w, v), ids, inv, _ = inputs((8, c, 2, d, 128))
    bank = FrozenNV(g, w, fixed_weight_scale=True)
    plan = ForwardPlan("inline_" + name)
    misaligned = x.new_empty(x.numel() + 1)[1:].view_as(x)
    for val in (x, misaligned):
        val.normal_()
        val[0].zero_()
        ids.add_(1).remainder_(len(val))
        inv.copy_(inv.roll(1, 0))
        torch.testing.assert_close(
            bank(val, ids, v, inv, plan), bank(val, ids, v, inv), atol=0, rtol=0
        )
    with pytest.raises(ValueError, match="Inline gates"):
        bank(x, ids, v, inv, ForwardPlan(plan.gate, scatter=True))


@gpu
def test_live_snapshot(tmp_path):
    from rtx.moe import BalancedMoE

    layer = BalancedMoE(
        512,
        32,
        128,
        top_k=4,
        shared_hidden_features=128,
        backend="nvfp4_situ_eden",
        autotune="off",
        device="cuda",
        situ_route_gradient="hidden",
        situ_rotation_size=16,
        situ_square_weights=True,
    ).eval()
    with torch.no_grad():
        layer.router.projection_weight.normal_(0, 0.02)
    x = torch.randn(256, 512, device="cuda", dtype=torch.bfloat16)
    with rtx.inference(
        layer, cache_dir=tmp_path, tune_inline_situ=True, tune_shared_input=True
    ) as model:
        model(x)
        (key,) = model._plans
        assert key in model._reuse_plans
        assert (
            "inline_16_256_16_2"
            in (tmp_path / "frozen_situ/observations.jsonl").read_text()
        )
        # Force both branches independently of noisy measurements.
        import copy

        control = copy.copy(model)
        control._plans = {key: ForwardPlan()}
        control._reuse_plans = {key: False}

        def compile_layer(m):
            return torch.compile(
                m, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
            )

        ref = compile_layer(control)
        for reuse in (False, True, "scan1", "pack1", "pack2"):
            model._plans[key] = ForwardPlan("inline_32_128_16_3")
            model._reuse_plans[key] = reuse
            compiled = compile_layer(model)
            for _ in range(2):
                x.normal_()
                assert torch.equal(model(x), control(x))
                assert torch.equal(compiled(x), ref(x))
        torch.compiler.reset()


def test_archived_sweeps_and_restarts():
    import json
    from pathlib import Path
    from statistics import median

    from benchmarks.compare_situ_inline_gate import ORDERS

    root = (
        Path(__file__).resolve().parents[1]
        / "docs/nvfp4_goal/quant_prep/inline_gate/tuning"
    )
    screened = {}
    for gpu_id in (0, 1):

        def load(stem, gpu_id=gpu_id):
            return json.loads((root / f"{stem}{gpu_id}.json").read_text())

        for row in load("sweep")["rows"]:
            _, c, _, d, _ = row["shape"]
            space = {p.name for p in schedules(d, c)}
            assert set(row["us"]) == space | {"prior"}
            assert set(row["compile_s"]) == space
            assert all(len(t) == 8 and min(t) > 0 for t in row["us"].values())
            screened[row["index"]] = len(space)
        cold = load("cold")
        held = load("heldout")
        assert len(held["rows"]) == len(cold) == 6
        for row in held["rows"]:
            original = cold[str(row["index"])]
            assert row["trials"] == original["trials"]
            assert all(
                row["selected"][k] == original["selected"][k] for k in ("A", "B")
            )
            _, c, _, d, _ = row["shape"]
            regular, expanded = row["trials"].values()
            assert not any(k.startswith("inline_") for k in regular)
            assert set(expanded) - set(regular) == {
                p.name for p in schedules(d, c, shortlist=True)
            }
            assert row["selected"]["B"].startswith("inline_16_")
            for order, group in zip(ORDERS, row["groups"], strict=True):
                if held["reverse"]:
                    order = order.translate(str.maketrans("AB", "BA"))
                assert group["order"][4:-4] == order
                assert all(len(t) == 4 and min(t) > 0 for t in group["us"].values())
                assert median(group["us"]["A"]) > median(group["us"]["B"])
    assert sum(screened.values()) == 188


@gpu
@torch.no_grad()
@pytest.mark.parametrize(
    "e,c,k,d", [(32, 24, 6, 512), (64, 64, 4, 768), (64, 16, 8, 1024)]
)
def test_inline_shared_operands(e, c, k, d):
    from unittest.mock import patch

    from rtx._frozen_banks import _bank_peaks
    from rtx._frozen_situ import _prepare
    from rtx._inline_situ import SHARING, inline_shared

    # Torch 2.15 schema_check_mode calls unsupported allclose on FP8.
    # Check for mutations of the encoded scales byte for byte.
    allclose = torch.allclose

    def compare(a, b, *opts, **kw):
        if a.dtype == b.dtype == torch.float8_e4m3fn:
            return torch.equal(a.view(torch.uint8), b.view(torch.uint8))
        return allclose(a, b, *opts, **kw)

    (x, g, w, v), ids, inv, _ = inputs((e, c, k, d, 128))
    bank = FrozenNV(g, w, fixed_weight_scale=d == 512)
    banks = [bank.outer * 0.5, bank.outer * 2]
    offset = x.new_empty(x.numel() + 1)[1:].view_as(x)
    for val in (x, offset):
        val.normal_()
        val[0].zero_()
        ids.add_(1).remainder_(len(x))
        inv.copy_(inv.roll(1, 0))
        args = (val, ids, v, inv, bank.g, bank.sg, bank.b, bank.sb, bank.outer, banks)
        ref = bank(val, ids, v, inv)
        rows, factors = _bank_peaks(val, [bank.outer, *banks], False)
        data, scales = _prepare(val, [factors[0, :1], rows], "linear_native_row")
        for mode in SHARING:
            out, q, s, r, f = inline_shared(*args, mode, False)
            for actual, expected in (
                (out, ref),
                (q, data),
                (s, scales),
                (r, rows),
                (f, factors),
            ):
                assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
        if d == 512 and val is x:
            check = (x.detach(), ids, v.detach(), *args[3:], "pack2", False)
            with patch.object(torch, "allclose", compare):
                torch.library.opcheck(inline_shared, check, test_utils=("test_schema",))
            torch.library.opcheck(
                inline_shared,
                check,
                test_utils=("test_faketensor", "test_autograd_registration"),
            )

        with pytest.raises(ValueError, match="Expected shared inline"):
            inline_shared(*args, "pack3", False)
