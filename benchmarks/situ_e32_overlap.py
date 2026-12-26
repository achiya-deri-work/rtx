"""Hide E32 down dW behind the hidden product or the gradient peak scan."""

import operator

import torch
from torch._inductor.pattern_matcher import stable_topological_sort

from rtx.experimental_ms_eden import _launch_paired
from rtx.experimental_situ_eden import (
    _gradient_peaks,
    _gradient_peaks_fake,
    _product,
    _product_fake,
)

from .situ_axis_pairs import weight_op


@torch.library.custom_op(
    "rtx_study::e32_down_pair", mutates_args=(), device_types="cuda"
)
def down_pair(
    w: list[torch.Tensor], x: list[torch.Tensor], mode: str, first: bool
) -> list[torch.Tensor]:
    if (
        mode not in ("peaks", "adjoint_paired_stream", "adjoint_paired_fma")
        or len(x) != (2 if mode == "peaks" else 11)
        or len(w) != 5
    ):
        raise ValueError("Invalid E32 product pair")
    out = x[0].new_empty((16384, 128), dtype=torch.bfloat16)
    run = weight_op(w, out)
    result = []

    def primary():
        if mode == "peaks":
            result.append(_gradient_peaks(*x))
        else:
            result.extend(_product(*x[:5], x[5:], mode, 16, False, 32, 16, True))

    _launch_paired(primary, run, (*w, out), out.device, caller_first=first)
    return [out, *result]


@down_pair.register_fake
def fake(w, x, mode, first):
    main = (
        [_gradient_peaks_fake(*x)]
        if mode == "peaks"
        else _product_fake(*x[:5], x[5:], mode, 16, False, 32, 16, True)
    )
    return [x[0].new_empty((16384, 128), dtype=torch.bfloat16), *main]


def merge(graph, stage, first):
    ops = torch.ops.rtx_experimental
    products = graph.find_nodes(op="call_function", target=ops.situ_product.default)
    (dw,) = [
        n
        for n in products
        if n.args[6] == "plain" and n.args[0].meta["val"].shape[0] == 16384
    ]
    assert dw.args[6:] == ("plain", 16, True, 32) and not dw.args[5] and not dw.kwargs
    (grad,) = dw.users
    assert grad.target == operator.getitem and grad.args[1] == 0
    if stage == "peaks":
        (op,) = graph.find_nodes(
            op="call_function", target=ops.situ_gradient_peaks.default
        )
        mode = "peaks"
        x = list(op.args)
        outs = [op]
    else:
        (op,) = [n for n in products if n.args[6].startswith("adjoint_")]
        mode = op.args[6]
        assert op.args[7:] == (16, False, 32, 16, True)
        x = [*op.args[:5], *op.args[5]]
        outs = sorted(op.users, key=lambda n: n.args[1])
        assert len(outs) == 5 and all(
            n.target == operator.getitem and n.args[1] == i for i, n in enumerate(outs)
        )
    assert not op.kwargs
    with graph.inserting_before(op):
        new = graph.call_function(
            torch.ops.rtx_study.e32_down_pair.default,
            (list(dw.args[:5]), x, mode, first),
        )
        new.meta["val"] = [v.meta["val"] for v in [grad, *outs]]
        for i, n in enumerate([grad, *outs]):
            val = graph.call_function(operator.getitem, (new, i))
            val.meta["val"] = n.meta["val"]
            n.replace_all_uses_with(val)
    for n in [grad, dw, *outs]:
        graph.erase_node(n)
    if mode != "peaks":
        graph.erase_node(op)
    stable_topological_sort(graph)
    graph.lint()
