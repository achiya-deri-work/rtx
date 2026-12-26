"""All 64 subsets of O input gradients, starting from the same update 12."""

import json
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

from . import train_output_window as src

screen = src.screen
DEPTH = 6
FULL = (1 << DEPTH) - 1


def blocks(mask):
    if not 0 <= mask <= FULL:
        raise ValueError(mask)
    return tuple(i for i in range(DEPTH) if (1 << i) & mask)


class Select(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, key, switch):
        ctx.save_for_backward(x, w, switch)
        ctx.key = key
        return src.direct._direct_forward(x, w, "projection_wide")

    @staticmethod
    def backward(ctx, grad):
        x, w, switch = ctx.saved_tensors
        y = grad.contiguous()
        draws = torch.rand(y.numel() // 8 + 256, device=y.device, dtype=torch.float32)
        qx, ax, qw, aw, fx, fw, xt, xa, wt, wa = src.direct._direct_axes(
            y, draws[256:], [x, w]
        )
        nv, dw = src.direct._direct_products(
            [qx, wt, ax, wa, fx], [qw, xt, aw, xa, fw], "plain", "64x64", False
        )
        mx = src._mxfp8_dx_compiler_visible(y, x, w, ctx.key)
        return torch.where(switch, mx, nv), dw, None, None


class Layer(src.Layer):
    def forward(self, x):
        return Select.apply(
            x.contiguous().view(-1, 512), self.weight, self.key, self.switch
        ).view_as(x)


def build(a, key):
    with patch.object(src, "Layer", Layer):
        model = src.build(a, key)
    assert len(model.layers) == DEPTH
    for i, layer in enumerate(model.layers):
        layer.self_attn.out_proj.switch = a.bits[i]
    return model


def run(opt, seed):
    with patch.object(screen, "build", build):
        a, arm, ref, archive = screen.prepare(opt, seed)
    old = (src.ROOT / f"{opt}{seed}.json").read_bytes()
    study = json.loads(old)
    assert study["archive"] == archive
    original = screen.save(arm)
    held = arm.ids[a.steps :]
    readings = {}
    for mask in (0, FULL, *sorted(range(1, FULL), key=int.bit_count)):
        screen.restore(arm, original)
        a.bits[:DEPTH].copy_(
            torch.tensor(
                [bool(mask & (1 << i)) for i in range(DEPTH)], device=a.bits.device
            )
        )
        scores = []
        for target in screen.STEPS:
            arm.advance(target - arm.cursor)
            scores.append(arm.check(held))
        src.train.verify(arm, opt)
        assert arm.history[12][:2] == ref["history"]["s16"][12][:2]
        assert torch.isfinite(torch.tensor(arm.history)).all()
        assert torch.stack([v.isfinite().all() for v in arm.opt.state()]).all()
        result = {
            "history": arm.history[12:],
            "scores": scores,
            "rng": sha256(arm.rng.numpy()).hexdigest(),
        }
        if mask in (0, FULL):
            assert result == study["results"]["out_dx" if mask else "native"], mask
        readings[mask] = result
        print(opt, seed, mask, [round(s[0], 5) for s in scores], flush=True)
    assert len({r["rng"] for r in readings.values()}) == 1
    screen.restore(arm, original)
    a.bits.zero_()
    arm.advance(148)
    assert arm.history == ref["history"]["s16"][:160]
    return {
        "opt": opt,
        "seed": seed,
        "device": ref["device"],
        "torch": ref["torch"],
        "study": sha256(old).hexdigest(),
        "steps": screen.STEPS,
        "results": readings,
        "source": {
            Path(f).name: sha256(Path(f).read_bytes()).hexdigest()
            for f in (__file__, src.__file__, screen.__file__, src.direct.__file__)
        },
    }


if __name__ == "__main__":
    screen.main(run)
