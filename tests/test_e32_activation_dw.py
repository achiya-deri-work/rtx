"""Exercise operand selection independently of the E32 optimizer and model."""

import pytest
import torch

from benchmarks import train_e32_activation_dw as train


@pytest.mark.parametrize("n", [512, 1536])
def test_activation_input(n):
    gen = torch.Generator().manual_seed(23)
    steps = 128

    def draw(m):
        q = torch.randint(256, (m, steps // 2), dtype=torch.uint8, generator=gen)
        s = torch.rand((m, steps // 16), generator=gen).to(torch.float8_e4m3fn)
        return q, s

    x = torch.randn(steps, 512, generator=gen).bfloat16()
    y = torch.randn(steps, n, generator=gen).bfloat16()
    p, t = draw(512)
    q, s = draw(n)
    f = torch.tensor([0.0000793, 1 / 128])
    vals = (None, None, q, s, None, f, p, t, None, None)
    act = train.probe.decode(p, t, f[1])
    grad = train.probe.decode(q, s, f[0])
    lut = train.lookup("cpu")
    assert torch.equal(train.unpack(q[-512:], s[-512:], f[0], lut), grad[-512:])
    for xx in [False, True]:
        for yy in [False, True]:
            left = y.T.float() if yy else grad
            right = x.T.float() if xx else act
            expected = (left[-512:] @ right.T).bfloat16()
            got = train.choose(vals, x, y, torch.tensor(xx), torch.tensor(yy), lut)
            assert torch.equal(got, expected)


def test_mixed_selection():
    from benchmarks import replay_e32_activation_dw as replay
    from benchmarks import report_e32_activation_dw as checks

    assert set(train.KEYS) == set(checks.KEYS)
    values = {}
    for name, flags in train.FLAGS.items():
        assert list(flags) == checks.flags(name)
        if name == "nv":
            continue
        # Distinct values for each layer, site, operand and combination.
        x, y = flags[1:3], flags[3]
        values[name] = {
            "raw": torch.tensor([[100 * i + 10 * x[i % 2] + int(y)] for i in range(4)])
        }
    replay.check_composition(values)
    values["v"]["raw"][3] += 1
    with pytest.raises(AssertionError):
        replay.check_composition(values)


def test_unselected_gradients():
    from types import SimpleNamespace

    from benchmarks import replay_e32_activation_dw as replay

    layers = []
    params = []
    for _ in range(6):
        qkv = torch.nn.Linear(1, 1536, bias=False)
        out = torch.nn.Linear(1, 512, bias=False)
        for w in (qkv.weight, out.weight):
            w.grad = torch.arange(w.numel(), dtype=torch.float32).reshape_as(w)
            params.append(w)
        layers.append(
            SimpleNamespace(self_attn=SimpleNamespace(qkv_proj=qkv, out_proj=out))
        )
    arm = SimpleNamespace(
        model=SimpleNamespace(layers=layers), opt=SimpleNamespace(params=params)
    )
    assert list(replay.selected(arm)) == params[:4]
    held = list(replay.untouched(arm))
    assert len(held) == 10
    for i in range(2):
        assert torch.equal(held[i], params[2 * i].grad[:1024])
    for p, g in zip(params[4:], held[2:], strict=True):
        assert p.grad is g
