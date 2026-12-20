"""BF16 experts use native balancing without quantized projections."""

import pytest
import torch

import rtx

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="RTX CUDA required")


def test_bf16_backend_preserves_reference_and_router_policy():
    kw = {
        "d_model": 16,
        "num_experts": 8,
        "expert_hidden_features": 16,
        "top_k": 2,
        "shared_hidden_features": 16,
        "router_dim": 4,
        "autotune": "quick",
    }
    model = rtx.BalancedMoE(**kw, backend="bf16")
    ref = rtx.BalancedMoE(**kw, backend="torch")
    assert model.router.backend == "auto" and ref.router.backend == "torch"
    assert model.router.autotune == "balanced"
    ref.load_state_dict(model.state_dict())
    x = torch.randn(2, 5, 16, dtype=torch.bfloat16)
    torch.testing.assert_close(model(x), ref(x), rtol=0, atol=0)
    with pytest.raises(ValueError):
        rtx.BalancedMoE(**kw, backend="bf16", backward_state="gate_up_bf16")


def test_bf16_constrained_experts_keep_variable_degree_router():
    kw = {
        "d_model": 32,
        "num_experts": 8,
        "expert_hidden_features": 16,
        "min_routes": 2,
        "max_routes": 6,
        "mean_routes": 3,
        "shared_hidden_features": 16,
    }
    model = rtx.ConstrainedMoE(**kw, backend="bf16")
    ref = rtx.ConstrainedMoE(**kw, backend="torch")
    ref.load_state_dict(model.state_dict())
    x = torch.randn(32, 32, dtype=torch.bfloat16)
    torch.testing.assert_close(model(x), ref(x), atol=0, rtol=0)


@cuda
@pytest.mark.parametrize("packed", [False, True])
def test_bf16_router_compiled(packed):
    from rtx.routing import RoutingKernelConfig

    torch.manual_seed(914)
    cfg = RoutingKernelConfig(
        flat_row_backend="warp_cached",
        qb_backend="native_warp_wide",
        flat_column_shards_forward=8,
        flat_column_shards_backward=8,
        metadata_backend="cute",
    )
    model = rtx.BalancedMoE(
        128,
        8,
        64,
        top_k=2,
        shared_hidden_features=64,
        backend="bf16",
        router_options={"config": cfg},
        autotune="off",
        device="cuda",
    )
    with torch.no_grad():
        model.router.projection_weight.normal_(std=0.01)
    cu = (
        torch.tensor([0, 231, 1024], device="cuda", dtype=torch.int32)
        if packed
        else None
    )
    x = torch.randn(1024, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn_like(x)
    leaves = x, *model.parameters()

    def run(fn):
        y = fn(x, cu_seqlens=cu)
        return (y, *torch.autograd.grad(y, leaves, dy))

    fn = torch.compile(model, fullgraph=True, dynamic=False)
    for _ in range(2):
        with torch.no_grad():
            x.normal_()
        ref = run(model)
        out = run(fn)
        for t, expected in zip(out, ref, strict=True):
            assert torch.isfinite(t).all()
            assert (
                t.float() - expected.float()
            ).norm() <= 0.025 * expected.float().norm() + 1e-5


@cuda
@pytest.mark.parametrize("backend", ["bf16", "mxfp8"])
def test_fused_update_keeps_virtual_parameters(backend):
    from benchmarks.sparse_update import FusedTrainer
    from benchmarks.train_moe_convergence import Trainer

    kw = {
        "d_model": 128,
        "num_experts": 4,
        "expert_hidden_features": 128,
        "top_k": 2,
        "shared_hidden_features": 128,
        "backend": backend,
        "autotune": "off",
        "device": "cuda",
    }
    x = rtx.BalancedMoE(**kw)
    y = rtx.BalancedMoE(**kw)
    y.load_state_dict(x.state_dict())
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        train, ref = FusedTrainer(x), Trainer(y)
        assert len(train.large) == 12
        assert all(peak is None for _, _, peak in train.large)
        for p, q in zip(train.params, ref.params, strict=True):
            p.grad = torch.randn_like(p)
            q.grad = p.grad.clone()
        for tr in (train, ref):
            tr.publish_gradients()
            tr.prepare_update()
            tr.reset_optimizer()
            tr.publish_gradients()
            tr.lr.fill_(0.00035)
            tr.update_graph.replay()
        for p, q in zip(train.master, ref.master, strict=True):
            torch.testing.assert_close(p, q, atol=1e-7, rtol=1e-6)
        torch.testing.assert_close(x.gate_up.weight, y.gate_up.weight)
        torch.testing.assert_close(x.down.weight, y.down.weight)
    torch.cuda.current_stream().wait_stream(stream)
