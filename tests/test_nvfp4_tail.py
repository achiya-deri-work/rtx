"""The precision intervention is restricted to forward. Test gradients at fixed dY."""

import math

import pytest
import torch

from benchmarks import nvfp4_tail as op
from benchmarks.train_dense_situ import digest

gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)


def test_tail_selection():
    for depth in (6, 12, 32, 48):
        for n in range(1, 5):
            p = op.Policy("vod", "mx", n)
            for role in "qkvogud":
                assert sum(p.at(i, depth, role) == "mx" for i in range(depth)) == (
                    n if role in "vod" else 0
                )
    for role in ("q", "k", "g", "u", "voo"):
        with pytest.raises(ValueError):
            op.Policy(role, "bf16", 1)
    with pytest.raises(ValueError):
        op.Policy("vod", "mx", 5)


def test_all_policies_keep_prenorm_and_qk_norm():
    from benchmarks.match_tail_scale import ARMS
    from benchmarks.tail_bf_pairs import PAIRS as bf_pairs
    from benchmarks.tail_grid import PAIRS as mx_pairs
    from benchmarks.train_nvfp4_tail import POLICIES

    # Check all selection policies without allocating a decoder per policy.
    for name, policy in (POLICIES | ARMS | bf_pairs | mx_pairs).items():
        model = op.build(policy, 5, 711, device="meta")
        assert isinstance(model.final_norm, op.decoder.FP32RMSNorm), name
        for layer in model.layers:
            assert isinstance(layer.input_layernorm, op.decoder.FP32RMSNorm), name
            assert isinstance(
                layer.pre_feedforward_layernorm, op.decoder.FP32RMSNorm
            ), name
            assert isinstance(layer.self_attn.qk_norm, op.decoder.QKRMSNorm), name
            for post in (
                layer.post_attention_layernorm,
                layer.post_feedforward_layernorm,
            ):
                assert post.normalize == (policy.branch in ("unit", "sandwich")), name
                assert (post.weight is None) == (policy.branch == "pre"), name


@pytest.mark.parametrize("branch", ["scale", "sandwich", "unit", "pre"])
def test_branch_order(branch, monkeypatch):
    model = op.build(op.Policy(branch=branch), 1, 711, device="cpu")
    op.common(model, True)
    events = []
    block = model.layers[0]
    modules = {
        "pre_attn": block.input_layernorm,
        "qkv": block.self_attn.qkv_proj,
        "qk_norm": block.self_attn.qk_norm,
        "out": block.self_attn.out_proj,
        "attn_branch": block.post_attention_layernorm,
        "pre_ffn": block.pre_feedforward_layernorm,
        "ffn": block.mlp,
        "ffn_branch": block.post_feedforward_layernorm,
        "final": model.final_norm,
    }
    for name, module in modules.items():
        module.register_forward_hook(lambda m, args, y, name=name: events.append(name))
    original = op.decoder._apply_rope

    def rope(*args):
        x, cos, sin = args
        assert x.dtype == torch.bfloat16
        assert cos.dtype == sin.dtype == torch.float32
        events.append("rope")
        return original(*args)

    monkeypatch.setattr(op.decoder, "_apply_rope", rope)
    model(torch.tensor([[1, 2, 3]]))
    assert events == [
        "pre_attn",
        "qkv",
        "qk_norm",
        "rope",
        "rope",
        "out",
        "attn_branch",
        "pre_ffn",
        "ffn",
        "ffn_branch",
        "final",
    ]


def test_tail_rope_precision():
    # Check values as well as dtype. A BF16 round-trip restores only the dtype.
    model = op.build(op.Policy(), 1, 711, device="cpu")
    rope = model.layers[0].self_attn.rope
    cos, sin = rope.values(512)
    theta = model.config.rope_theta
    phase = torch.outer(
        torch.arange(512).float(), theta ** (-torch.arange(0, 64, 2).float() / 64)
    )
    assert cos.equal(phase.cos()) and sin.equal(phase.sin())
    x = torch.randn(1, 2, 512, 64).bfloat16()
    z = torch.view_as_complex(x.float().reshape(1, 2, 512, 32, 2))
    expected = torch.view_as_real(z * torch.complex(cos, sin)).flatten(-2)
    torch.testing.assert_close(op.decoder._apply_rope(x, cos, sin), expected.bfloat16())


def test_sigmas():
    torch.manual_seed(9292)
    for sigma in (0.02, 0.005, 0.02 / math.sqrt(24), 0.0005):
        y = op.truncated(torch.empty(200000, dtype=torch.bfloat16), 0.0, sigma).float()
        assert y.abs().max().item() <= 2 * sigma
        assert abs(y.std().item() / sigma - 0.87963) < 0.008
        assert abs(y.mean().item()) < sigma * 0.01


def test_residual():
    x = torch.randn(2, 8, 512).bfloat16()
    for mode in ("pre", "scale", "unit", "sandwich"):
        p = op.Policy(branch=mode, fp32=True)
        branch = op.Branch(p, 8, "cpu")
        z = x.float()
        if mode in ("unit", "sandwich"):
            z = z * torch.rsqrt(z.square().mean(-1, keepdim=True) + 1e-6)
        if mode in ("scale", "sandwich"):
            z = z * 0.005
        assert branch(x).equal(z)
        assert branch(x).dtype == torch.float32


@gpu
def test_init():
    m = op.build(op.Policy(), 8, 711)
    p = op.Policy("vod", "mx", 4, "sandwich", True)
    n = op.build(p, 8, 711)

    def mats(model):
        return [w for w in model.parameters() if w.ndim == 2]

    assert digest(mats(n)) == digest(mats(m))
    assert len(mats(n)) == 33
    assert n.lm_head.weight is n.embed_tokens.weight
    for key, w in n.named_parameters():
        if w.ndim == 2:
            assert w.float().abs().max().item() <= 2 * (
                p.sigma(8)
                if key.endswith(("out_proj.weight", "down_proj.weight"))
                else 0.02
            )


def vjp(fn, inputs, dy):
    torch.cuda.manual_seed(7138)
    y = fn(*inputs)
    grads = torch.autograd.grad(y, inputs, dy)
    assert all(t.isfinite().all() for t in (y, *grads))
    return y.detach(), digest(grads), torch.cuda.get_rng_state()


@gpu
@pytest.mark.parametrize("precision", ["mx", "bf16"])
def test_vjp(precision):
    m = op.build(op.Policy("vod", precision, 4), 4, 711)
    layer = m.layers[-1]
    x = torch.randn(4096, 512, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    for proj in (layer.self_attn.qkv_proj, layer.self_attn.out_proj):
        w = proj.weight
        dy = torch.randn(4096, len(w), device="cuda", dtype=x.dtype)
        a, g, r = vjp(
            lambda t, v: op.base.projection(t, v, mode="base", reserve=False),
            (x, w),
            dy,
        )
        b, h, s = vjp(lambda t, v: op.TailAttention.apply(t, v, precision), (x, w), dy)
        assert a[:, :-512].equal(b[:, :-512])
        assert b[:, -512:].equal(op.higher(x, w[-512:], precision))
        assert not a.equal(b) and g == h and r.equal(s)
    mlp = layer.mlp
    gu, down = mlp.source.gate_up_proj.weight, mlp.source.down_proj.weight
    dy = torch.randn_like(x)
    ts = (x, gu, down)
    a, g, r = vjp(
        lambda *t: op.eden.situ_eden(*t, schedule=mlp.schedule, rotation_size=16),
        ts,
        dy,
    )
    for fmt in ("nv", precision):
        b, h, s = vjp(lambda *t, fmt=fmt: op.TailDown.apply(*t, mlp.plan, fmt), ts, dy)
        assert g == h and r.equal(s)
        assert a.equal(b) == (fmt == "nv")
    assert (b.float() - a).norm() / a.float().norm() < 0.19


@gpu
def test_captured_training(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from benchmarks import train_nvfp4_tail as job

    a = SimpleNamespace(depth=4, steps=50, interval=25, out=tmp_path)
    ids = torch.randint(0, 256, (54, 8, 513), device="cuda")

    class Eager:
        def __init__(self, step, example, warmup):
            self.step = step

        def __call__(self, t):
            return self.step(t)

    with torch.cuda.stream(torch.cuda.Stream()):
        torch.cuda.current_stream().wait_stream(torch.cuda.default_stream())
        with torch.backends.cudnn.flags(deterministic=True):
            old = torch.are_deterministic_algorithms_enabled()
            try:
                torch.use_deterministic_algorithms(True)
                first = job.train(a, "mx_sandwich32", 711, ids)
                monkeypatch.setattr(job.replay, "Replay", Eager)
                second = job.train(a, "mx_sandwich32", 711, ids)
            finally:
                torch.use_deterministic_algorithms(old)
    for k in ("init", "final", "rng"):
        assert first[k] == second[k]
    for x, y in zip(first["records"], second["records"], strict=True):
        for key in ("native", "common", "rms_max", "gains"):
            assert x[key] == y[key]
