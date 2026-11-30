"""Training-loop regressions for RTX FlashAttention on SM120."""

import copy

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from rtx import flash_attention
from test_fa4_attention import _compare, _reference, fp32_oracle, pytestmark


@pytest.fixture
def device():
    return torch.device("cuda")


def _dense_oracle(q, k, v, *, causal, sink_logit):
    batch, nq, heads, _ = q.shape
    nk = k.shape[1]
    # Projections and their boundary gradients have the same autocast policy in
    # both models. Only the reference attention materializes FP32 score matrices.
    with torch.autocast(q.device.type, enabled=False):
        sink = sink_logit.reshape(-1, heads).float() if torch.is_tensor(sink_logit) else sink_logit
        packed = [t.float().flatten(0, 1) for t in (q, k, v)]
        out = _reference(*packed, [nq] * batch, [nk] * batch, causal, q.shape[-1] ** -0.5, sink)
        return out.reshape_as(q).to(q.dtype)


class _ProjectedAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(48, (4 + 2 + 2) * 64, bias=False)
        self.sink = nn.Linear(48, 4, bias=False)
        self.output = nn.Linear(4 * 64, 24, bias=False)

    def forward(self, x, attend):
        projected = self.qkv(x).unflatten(-1, (8, 64))
        q, k, v = projected.split((4, 2, 2), dim=-2)
        sink = self.sink(x).float()
        assert projected.dtype == torch.bfloat16
        hidden = attend(q, k, v, causal=True, sink_logit=sink)
        assert hidden.dtype == torch.bfloat16
        return self.output(hidden.flatten(-2))


@pytest.mark.parametrize("use_reentrant", [False, True])
def test_checkpoint_amp_accumulation_and_optimizer_updates(device, use_reentrant):
    torch.manual_seed(42176)
    model = _ProjectedAttention().to(device)
    oracle = copy.deepcopy(model)
    initial = {name: p.detach().clone() for name, p in model.named_parameters()}
    opts = [torch.optim.SGD(net.parameters(), lr=0.2, momentum=0.7) for net in (model, oracle)]

    for _ in range(3):
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        for _ in range(2):
            x = torch.randn(2, 19, 48, device=device, requires_grad=True)
            rx = x.detach().requires_grad_()
            target = torch.randn(2, 19, 24, device=device)
            with torch.autocast(device.type, dtype=torch.bfloat16):
                output = checkpoint(model, x, flash_attention, use_reentrant=use_reentrant)
                expected = oracle(rx, _dense_oracle)
            _compare((output,), (expected.float(),))
            for pred in (output, expected):
                ((pred.float() - target).square().mean() / 2).backward()
            _compare((x.grad,), (rx.grad,))

            # Inspect accumulated grads after each microbatch. A combined QKV
            # norm would let value gradients dominate an error in Q or K.
            for (name, p), rp in zip(model.named_parameters(), oracle.parameters(), strict=True):
                assert p.grad.dtype == rp.grad.dtype == torch.float32
                if name == "qkv.weight":
                    _compare(p.grad.split((256, 128, 128)), rp.grad.split((256, 128, 128)))
                else:
                    _compare((p.grad,), (rp.grad,))

        for opt in opts:
            opt.step()
        for (name, p), rp in zip(model.named_parameters(), oracle.parameters(), strict=True):
            actual_update = p.detach() - initial[name]
            expected_update = rp.detach() - initial[name]
            assert expected_update.norm() > 0
            _compare((actual_update,), (expected_update,))


@pytest.mark.parametrize(("trainable", "with_sink"), [
    ((False, False, False, True), True),   # train only the sink
    ((True, False, False, False), True),   # train Q with frozen KV and sink
    ((False, True, True, False), False),   # train KV with frozen Q, ordinary attention
    ((False, False, True, True), True),    # train V and the sink together
])
def test_partial_gradients_and_frozen_inputs(device, trainable, with_sink):
    torch.manual_seed(5171)
    q, k, v = [torch.randn(2, n, h, 64, device=device, dtype=torch.bfloat16)
               for n, h in ((17, 4), (23, 2), (23, 2))]
    sink = torch.randn(q.shape[:-1], device=device)
    inputs = [t.requires_grad_(grad) for t, grad in zip((q, k, v, sink), trainable, strict=True)]
    refs = [t.detach().clone().requires_grad_(t.requires_grad) for t in inputs]
    output = flash_attention(q, k, v, causal=False, sink_logit=sink if with_sink else None)
    expected = _dense_oracle(*refs[:3], causal=False, sink_logit=refs[3] if with_sink else None)
    do = torch.randn_like(output)
    output.backward(do)
    expected.backward(do)
    _compare((output,), (expected.float(),))
    for actual, ref in zip(inputs, refs, strict=True):
        if actual.requires_grad:
            assert actual.grad is not None and actual.grad.dtype == actual.dtype
            assert ref.grad.norm() > 0
            _compare((actual.grad,), (ref.grad.float(),))
        else:
            assert actual.grad is None and ref.grad is None


@pytest.mark.parametrize(("nk", "joint_loss"), [(3, False), (3, True), (0, False)])
def test_registered_sink_lse_gradients(device, nk, joint_loss):
    # The public loss sees O. The registered forward also promises gradients
    # for its FP32 LSE, including a loss that never consumes O.
    torch.manual_seed(614)
    nq, heads, d = 5, 2, 64
    q, k, v = [torch.randn(1, n, heads, d, dtype=torch.bfloat16, device=device).requires_grad_()
               for n in (nq, nk, nk)]
    sink = torch.randn(1, nq, heads, device=device)
    sink[0, 0, 0] = -torch.inf  # fully masked real keys and a disabled sink
    sink.requires_grad_()
    inputs = (q, k, v, sink)
    out, lse = torch.ops.rtx.flash_attention_sink_forward.default(
        q, k, v, None, None, nq, nk, True, 0.125, sink,
    )
    ref_inputs = tuple(t.detach().float().requires_grad_() for t in inputs)
    rq, rk, rv, rs = ref_inputs
    logits = (rq.transpose(1, 2) @ rk.transpose(1, 2).transpose(2, 3)) * 0.125
    mask = torch.ones(nq, nk, dtype=torch.bool, device=device).tril(nk - nq)
    scores = torch.cat((logits.masked_fill(~mask, -torch.inf), rs.transpose(1, 2).unsqueeze(-1)), -1)
    valid = torch.isfinite(scores).any(dim=-1)
    safe_scores = torch.where(valid.unsqueeze(-1), scores, 0.0)
    ref_lse = torch.where(valid, safe_scores.logsumexp(-1), -torch.inf)
    weights = safe_scores.softmax(-1)[..., :nk] * valid.unsqueeze(-1)
    ref_out = (weights @ rv.transpose(1, 2)).transpose(1, 2)

    dlse = torch.randn_like(lse)
    do = torch.randn_like(out)
    actual = torch.autograd.grad((out, lse) if joint_loss else lse, inputs,
                                 (do, dlse) if joint_loss else dlse)
    expected = torch.autograd.grad((ref_out, ref_lse) if joint_loss else ref_lse, ref_inputs,
                                   (do.float(), dlse) if joint_loss else dlse,
                                   materialize_grads=True)
    torch.testing.assert_close(lse, ref_lse, rtol=2e-4, atol=2e-4)
    _compare(actual, expected)
