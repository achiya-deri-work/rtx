"""Guarded NVFP4 packing inside the sparse study AdamW update."""

import copy

import pytest
import torch

from benchmarks.sparse_outer import prepare_evaluation
from benchmarks.sparse_update import CompactTrainer, FusedTrainer, configure_study
from tests.test_sparse_outer import small

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="SM120 required")


def test_reject_incompatible_writeback():
    model = small("cpu")
    with pytest.raises(ValueError, match="hybrid"):
        configure_study(model, "compact", weight_pack="writeback")
    model.blocks[0].swiglu_pack = "power2"
    with pytest.raises(ValueError, match="separate"):
        configure_study(
            model, "compact", weight_pack="writeback", outer_scales="hybrid"
        )


def assert_packed(p, bank, scale):
    from rtx.configs.nvfp4 import NVFP4QuantConfig
    from rtx.kernels.nvfp4_quant import compile_nvfp4_quant

    data, scales, _ = bank
    q = torch.empty_like(data)
    s = torch.empty_like(scales)
    cfg = NVFP4QuantConfig(
        scale_layout="mma128", values_per_lane=8, load_bits=128, packed_store_bits=32
    )
    compile_nvfp4_quant(*p.shape, cfg)(p, q, s, scale)
    assert torch.equal(q, data)
    assert torch.equal(s.view(torch.uint8), scales.view(torch.uint8))


@cuda
@pytest.mark.parametrize("cls", [CompactTrainer, FusedTrainer])
def test_writeback_replay_and_reload(cls):
    torch.manual_seed(735)
    with torch.cuda.stream(torch.cuda.Stream()), torch.no_grad():
        model = small("cuda")
        for b in model.blocks:
            b.gu.normal_(std=0.02)
            b.down.normal_(std=0.005)
        model.hybrid_outer = True
        ref = cls(copy.deepcopy(model))
        model.weight_pack = "writeback"
        trial = cls(model)
        for t in (ref, trial):
            for p in t.params:
                p.grad = torch.zeros_like(p)
            t.publish_gradients()
            t.prepare_update()
            t.reset_optimizer()
            t.lr.fill_(0.00035)
        for step in range(8):
            for p, q in zip(ref.params, trial.params, strict=True):
                p.grad.normal_(std=0.01 if step % 2 else 0.0001)
                q.grad.copy_(p.grad)
            for t in (ref, trial):
                t.publish_gradients()
                t.update_graph.replay()
                t.outer.check()
            for x, y in zip(ref.master, trial.master, strict=True):
                assert torch.equal(x, y)
                for key in ("step", "exp_avg", "exp_avg_sq"):
                    assert torch.equal(ref.opt.state[x][key], trial.opt.state[y][key])
            for b in model.blocks:
                for j, p in enumerate((b.gu, b.down), start=1):
                    assert_packed(p, trial.banks[id(p)], b.nvfp4_outer[j : j + 1])
        other = small("cuda")
        other.load_state_dict(model.state_dict(), strict=True)
        state = prepare_evaluation(other, weight_pack="writeback")
        assert torch.equal(state.scales, trial.outer.scales)
        with pytest.raises(ValueError, match="fresh model"):
            prepare_evaluation(other)
        for b, c in zip(model.blocks, other.blocks, strict=True):
            for name in ("gu_packed", "gu_scales", "down_packed", "down_scales"):
                assert torch.equal(
                    getattr(b, name).view(torch.uint8),
                    getattr(c, name).view(torch.uint8),
                )


@cuda
@pytest.mark.parametrize("bad", [2.64, 1e-5, float("inf"), float("nan")])
def test_invalid_block_is_sticky(bad):
    with torch.cuda.stream(torch.cuda.Stream()), torch.no_grad():
        model = small("cuda")
        state = prepare_evaluation(model, weight_pack="writeback")
        model.blocks[1].gu[1, :16] = bad
        with pytest.raises(FloatingPointError):
            state.rebuild(model.blocks)
        model.blocks[1].gu.zero_()
        with pytest.raises(FloatingPointError):
            state.rebuild(model.blocks)


@cuda
def test_packed_expert_forward_and_vjp():
    from rtx._nvfp4_moe import prepared
    from tests.test_mxfp8_moe import make_route

    torch.manual_seed(731)
    with torch.cuda.stream(torch.cuda.Stream()):
        model = small("cuda")
        b = model.blocks[0]
        b.gu = torch.nn.Parameter(
            torch.randn(8 * 256, 128, device="cuda", dtype=torch.bfloat16) * 0.02
        )
        b.down = torch.nn.Parameter(
            torch.randn(8 * 128, 128, device="cuda", dtype=torch.bfloat16) * 0.005
        )
        prepare_evaluation(model, weight_pack="writeback")
        route = make_route(257, 8, 3, "cuda")
        route.route_weights.requires_grad_()
        x = torch.randn(
            257, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        dy = torch.randn_like(x, dtype=torch.float32)
        bank = (b.gu_packed, b.gu_scales, b.down_packed, b.down_scales)

        def run(packed):
            y = prepared(
                x,
                b.gu.view(8, 256, 128),
                b.down.view(8, 128, 128),
                route,
                outer=b.nvfp4_outer,
                packed_weights=packed,
            )
            return (
                y,
                *torch.autograd.grad(y, (x, b.gu, b.down, route.route_weights), dy),
            )

        torch.testing.assert_close(run(bank), run(None), rtol=0, atol=0)
        with pytest.raises(ValueError, match="MMA128"):
            run((*bank[:3], bank[3][:-1]))
