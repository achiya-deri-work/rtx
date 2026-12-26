"""Exact E128 dHidden panels. Slice whole experts, or token rows for the shared bank."""

from collections import Counter
from contextlib import contextmanager
from unittest.mock import patch

import torch

from rtx import experimental_situ_eden as nv


def geometry(m, experts, rows):
    if (experts, m) not in ((128, 131072), (128, 262144), (1, 32768), (1, 65536)):
        raise ValueError("Expected one of the E128 pretraining pools")
    cap = m // experts
    if not 0 < rows <= m or m % rows or rows % 128 or (experts > 1 and rows % cap):
        raise ValueError("Expected complete panels with unsplit experts")
    return cap, (128 if experts > 1 else 512), (rows // cap if experts > 1 else 1)


@torch.library.custom_op(
    "rtx_experimental::situ_hidden_panels", mutates_args=(), device_types="cuda"
)
def panel(
    a: torch.Tensor,
    b: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    f: torch.Tensor,
    aux: list[torch.Tensor],
    experts: int,
    rows: int,
    corrected: bool,
    stream: bool,
) -> list[torch.Tensor]:
    m, k = a.shape[0], 768
    _, h, _ = geometry(m, experts, rows)
    routed = experts > 1
    if routed and not corrected:
        raise ValueError("Require the corrected routed adjoint")
    u8, bf, fp, sf = torch.uint8, torch.bfloat16, torch.float32, torch.float8_e4m3fn
    spec = [
        ((m, k // 2), u8),
        ((experts * h, k // 2), u8),
        ((m, k // 16), sf),
        ((experts * h, k // 16), sf),
        ((2,), fp),
        ((m,), fp),
        ((m, 2 * h), bf),
        ((128,), fp),
        ((128,), fp),
    ]
    if routed:
        spec.extend([((m, h // 2), u8), ((m, h // 16), sf)])
    nv._check_sm12x(a.device)
    nv._check_buffers(a.device, [a, b, sa, sb, f, *aux], spec)
    _, pre, sx, _ = aux[:4]
    if (
        pre.data_ptr() % 32
        or any(t.data_ptr() % 16 for t in (a, b, sa, sb, sx))
        or (routed and aux[4].data_ptr() % 8)
    ):
        raise ValueError("Expected wide aligned operands")
    out = fake(a, b, sa, sb, f, aux, experts, rows, corrected, stream)
    with torch.cuda.device(a.device):
        nv._launch_hidden_panels(
            a, b, sa, sb, f, aux, out, experts, rows, corrected, stream
        )
    return out


@panel.register_fake
def fake(a, b, sa, sb, f, aux, experts, rows, corrected, stream):
    return nv._product_fake(
        a, b, sa, sb, f, aux, "adjoint_paired_wide", 16, experts=experts
    )


@contextmanager
def count_panels(routed, shared):
    """Observe launches inside the registered product without changing dispatch."""
    original = nv._launch_hidden_panels
    calls = Counter()

    def count(a, b, sa, sb, factors, aux, out, experts, rows, corrected, stream):
        expected = routed if experts > 1 else shared
        if (rows, corrected, stream) != tuple(expected):
            raise ValueError("Changed hidden panel launch")
        calls["routed" if experts > 1 else "shared"] += 1
        return original(
            a, b, sa, sb, factors, aux, out, experts, rows, corrected, stream
        )

    with patch.object(nv, "_launch_hidden_panels", count):
        yield calls
