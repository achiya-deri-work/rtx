"""Preserve the sequence-constant component of O dX after native NVFP4 GEMMs."""

import torch

from . import trace_out_operands as source

direct = source.direct
MODES = ("nn", "batch", "seq", "chunk", "target")
GROUP = {"batch": 8192, "seq": 512, "chunk": 64, "target": 512}


def correct(dx, dy, w, qx, ax, fx, mode):
    """Project one FP32 vector per group, broadcasting its correction in dX."""
    group = GROUP[mode]
    width = w.shape[1]
    original = dx.float().view(-1, group, width)
    if mode == "target":
        mean = dy.float().view(-1, group, w.shape[0]).mean(1)
        delta = (mean @ w.float()) - original.mean(1)
    else:
        err = dy.float() - source.decode(qx, ax, fx[0])
        delta = err.view(-1, group, w.shape[0]).mean(1) @ w.float()
    return (original + delta[:, None, :]).view_as(dx).bfloat16()


class _Mean(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, mode):
        ctx.mode = mode
        ctx.save_for_backward(x, w)
        return direct._direct_forward(x, w, "projection_wide")

    @staticmethod
    def backward(ctx, grad):
        x, w = ctx.saved_tensors
        y = grad.contiguous()
        draws = torch.rand(y.numel() // 8 + 256, device=y.device, dtype=torch.float32)
        qx, ax, qw, aw, fx, fw, xt, xa, wt, wa = direct._direct_axes(
            y, draws[256:], [x, w]
        )
        dx, dw = direct._direct_products(
            [qx, wt, ax, wa, fx], [qw, xt, aw, xa, fw], "plain", "64x64", False
        )
        return correct(dx, y, w, qx, ax, fx, ctx.mode), dw, None


class Out(torch.nn.Module):
    def __init__(self, module, mode):
        super().__init__()
        if (
            module.plan
            != {
                "prepack": False,
                "fwd": "projection_wide",
                "dx": "plain",
                "dw": "64x64",
                "parallel": "dw_first",
            }
            or mode not in GROUP
        ):
            raise ValueError("Expected a D512 O projection and a known grouping")
        self.weight = module.weight
        self.mode = mode

    def forward(self, x):
        if x.shape[-1] != 512 or x.numel() != 8192 * 512:
            raise ValueError("Expected 16 sequences of length 512")
        return _Mean.apply(
            x.contiguous().view(-1, 512), self.weight, self.mode
        ).view_as(x)


def build(a, key):
    assert a.batch == 16 and a.seq == 512
    model = source.train.build(a, key)
    for layer in model.layers:
        att = layer.self_attn
        att.out_proj = Out(att.out_proj, a.mode)
    return model


if __name__ == "__main__":
    source.main(MODES, build, "mean")
