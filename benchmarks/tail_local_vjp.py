"""Compare projection gradients on identical BF16 inputs and identical upstream gradients."""

import torch
from torch.nn import functional as F

from . import tail_precision as study
from .direct_scale_probe import projection
from .muon_mixed_forward import mx


def observe(model, t):
    """Obtain each projection's x and dY from one common BF16 loss."""
    captures = []
    handles = []

    def record(i, part):
        def save(module, args, output):
            captures.append((i, part, module.weight, args[0].detach(), output))

        return save

    try:
        for i, layer in enumerate(model.layers):
            a = layer.self_attn
            for name, p in (("QKV", a.qkv_proj), ("O", a.out_proj)):
                handles.append(p.register_forward_hook(record(i, name)))
        loss, _ = study.job.metrics(model, t)
    finally:
        for h in handles:
            h.remove()
    if len(captures) != 2 * len(model.layers):
        raise ValueError("Missing projection")
    dys = torch.autograd.grad(loss, [c[-1] for c in captures])
    return [
        (i, part, w, x, dy)
        for (i, part, w, x, _), dy in zip(captures, dys, strict=True)
    ]


def vjp(mode, x, w, dy):
    x = x.detach().contiguous().view(-1, 512).requires_grad_()
    if mode == "mx":
        y = mx(x, w)
    elif mode == "nv":
        y = projection(x, w, mode="base", reserve=False)
    elif mode == "bf16":
        y = F.linear(x, w)
    else:
        raise ValueError(mode)
    return torch.autograd.grad(y, (x, w), dy.contiguous().view_as(y))


def sums(r, y):
    r, y = r.float(), y.float()
    return torch.stack(
        [r.square().sum(), y.square().sum(), (r * y).sum(), (r - y).square().sum()]
    )


@torch.enable_grad()
def evaluate(model, held):
    model.eval()
    study.common(model, True)
    rows = {}
    aggregate = {}

    def add(i, part, mode, signal, ref, cand):
        k = i, part, mode, signal
        rows[k] = rows.get(k, 0) + sums(ref, cand)

    rng = torch.cuda.get_rng_state()
    # Do not perturb the trajectory. Use the same diagnostic rounding stream
    # across the two models, separate from training.
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.cuda.manual_seed(8261)
        for t in held[:4]:
            for i, part, w, x, dy in observe(model, t):
                ref_x, ref_w = vjp("bf16", x, w, dy)
                for mode in ("mx", "nv"):
                    dx, dw = vjp(mode, x, w, dy)
                    add(i, part, mode, "dx", ref_x, dx)
                    for name, a, b in zip(
                        part, ref_w.split(512), dw.split(512), strict=True
                    ):
                        add(i, name, mode, "dw", a, b)
                        key = i, name, mode
                        if key not in aggregate:
                            aggregate[key] = [a.float(), b.float()]
                        else:
                            aggregate[key][0].add_(a)
                            aggregate[key][1].add_(b)
    if not rng.equal(torch.cuda.get_rng_state()):
        raise ValueError("Random stream changed by VJP comparison")
    for (i, part, mode), (ref, cand) in aggregate.items():
        add(i, part, mode, "dw_sum4", ref, cand)
    values = torch.stack(list(rows.values()))
    if not values.isfinite().all() or (values[:, :2] <= 0).any():
        raise ValueError("Invalid reference or gradient")
    return [
        {"layer": i, "part": part, "mode": mode, "signal": signal, "sums": v}
        for (i, part, mode, signal), v in zip(rows, values.tolist(), strict=True)
    ]
