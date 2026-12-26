"""Check grouping against real eager Muon, including BF16 normalization and resume."""

from copy import deepcopy

import pytest
import torch

from benchmarks.grouped_projection_muon import grouped_update


def optimizer(params, nesterov):
    return torch.optim.Muon(
        params,
        lr=3e-4,
        nesterov=nesterov,
        momentum=0.95,
        weight_decay=0.1,
        ns_steps=5,
        adjust_lr_fn="match_rms_adamw",
    )


def check(device, shapes, nesterov):
    gen = torch.Generator(device=device).manual_seed(911)

    def rand(shape):
        return torch.randn(*shape, device=device, generator=gen)

    original = [rand(shape).mul_(0.02) for shape in shapes]
    candidate = [t.clone() for t in original]
    stock = optimizer(original, nesterov)
    grouped = optimizer(candidate, nesterov)
    for i in range(6):
        if i == 3:
            state = deepcopy(grouped.state_dict())
            grouped = optimizer(candidate, nesterov)
            grouped.load_state_dict(state)
        for j, (x, y) in enumerate(zip(original, candidate, strict=True)):
            grad = rand(x.shape).mul_(1e-4)
            if j == 0 and i < 2:
                grad.zero_()
            if i == 4:
                grad.flatten()[::17] = 0
            x.grad = grad
            y.grad = grad.clone()
        stock.step()
        grouped_update(grouped)
        for x, y in zip(original, candidate, strict=True):
            assert torch.equal(x, y)
            assert torch.equal(x.grad, y.grad)
            assert torch.equal(
                stock.state[x]["momentum_buffer"], grouped.state[y]["momentum_buffer"]
            )


@pytest.mark.parametrize("nesterov", [True, False])
def test_grouped_state(nesterov):
    check("cpu", [(16, 16), (32, 16), (16, 32)] * 3, nesterov)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)
@pytest.mark.parametrize(("width", "hidden"), [(512, 1280), (768, 1280), (1024, 2560)])
def test_logical_matrices(width, hidden):
    original = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    try:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        check(
            "cuda",
            [(width, width)] * 24 + [(hidden, width)] * 12 + [(width, hidden)] * 6,
            True,
        )
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = original
