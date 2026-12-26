"""Pair the delayed packed transpose with the independent down dW product."""

import operator

import torch
from torch import Tensor
from torch._inductor.pattern_matcher import stable_topological_sort

from rtx import experimental_situ_eden as dense
from rtx.experimental_ms_eden import _launch_paired
from rtx.kernels.mxfp8_saved import launch

from .situ_delay_bank import VectorTranspose, vector_fake

ADJ = ("adjoint_paired_stream", 16, False, 128, 16, True)


def decode(banks, mask):
    i = 0
    for gate in (False, True):
        if mask & (1 if gate else 2):
            q, s = banks[i : i + 2]
            m, k, panel = (32768, 768, 0) if gate else (98304, 128, 384)
            dense._check_buffers(
                banks[0].device,
                [q, s],
                [((m, k // 2), torch.uint8), ((m, k // 16), torch.float8_e4m3fn)],
            )
            yield q, s, gate, m, k, panel
            i += 2
    assert i == len(banks)


@torch.library.custom_op(
    "rtx_study::dw_transpose", mutates_args=(), device_types="cuda"
)
def combine(
    down: list[Tensor], banks: list[Tensor], mask: int, first: bool
) -> list[Tensor]:
    args = list(decode(banks, mask))
    assert len(down) in (5, 11) and all(q.data_ptr() % 16 == 0 for q, *_ in args)
    out = []
    for q, s, gate, _, _, panel in args:
        out.extend(vector_fake(q, s, 128, gate, panel, None))
    products = []

    def transpose():
        for i, (q, s, gate, m, k, panel) in enumerate(args):
            launch(
                VectorTranspose(m // 128, k, gate, True, panel),
                m,
                k,
                q,
                s,
                out[2 * i],
                out[2 * i + 1],
            )

    def product():
        if len(down) == 5:
            products.extend(dense._product(*down, [], "plain", 16, True, 128))
        else:
            products.extend(dense._product(*down[:5], down[5:], *ADJ))

    _launch_paired(
        product, transpose, (*banks, *out), down[0].device, caller_first=first
    )
    return [*products, *out]


@combine.register_fake
def fake(down, banks, mask, first):
    if len(down) == 5:
        out = dense._product_fake(*down, [], "plain", 16, True, 128)
    else:
        out = dense._product_fake(*down[:5], down[5:], *ADJ)
    for q, s, gate, _, _, panel in decode(banks, mask):
        out.extend(vector_fake(q, s, 128, gate, panel, None))
    return out


class Overlap:
    def __init__(self, inner, mask, policy):
        self.inner = inner
        self.mask = mask
        self.policy = policy

    def __call__(self, graph):
        self.inner(graph)
        ns = torch.ops.rtx_study
        transposes = [n for n in graph.nodes if n.target == ns.vector_bank_t.default]
        if not transposes:
            return
        transposes.sort(key=lambda n: n.args[3])
        assert sum(1 if n.args[3] else 2 for n in transposes) == self.mask
        split = self.policy.startswith(("adj", "rev"))
        if self.policy.startswith("chain"):
            pair_chains(graph, transposes, self.policy)
        elif split:
            if self.mask & 2:
                self.pair(graph, transposes[:1], 2, False, False)
            self.pair(graph, transposes[-1:], 1, True, self.policy.startswith("rev"))
        else:
            self.pair(graph, transposes, self.mask, False, self.policy.startswith("dw"))
        self.inner.counts["dw_overlap"] += 1

    def pair(self, graph, transposes, mask, hidden, first):
        ns = torch.ops.rtx_study
        products = [
            n
            for n in graph.nodes
            if n.target == torch.ops.rtx_experimental.situ_product.default
        ]
        if hidden:
            (dw,) = [n for n in products if n.args[6:] == ADJ]
            assert len(dw.args[5]) == 6 and not dw.kwargs
        else:
            (dw,) = [
                n
                for n in products
                if n.args[6] == "plain" and n.args[0].meta["val"].shape[0] == 98304
            ]
            assert (
                dw.args[6:] == ("plain", 16, True, 128)
                and not dw.args[5]
                and not dw.kwargs
            )
        banks = [x for n in transposes for x in n.args[:2]]
        args = ([*dw.args[:5], *dw.args[5]], banks, mask, first)
        original = [dw, *transposes]
        old = []
        for op in original:
            uses = sorted(op.users, key=lambda n: n.args[1])
            assert all(
                n.target == operator.getitem and n.args[1] == i
                for i, n in enumerate(uses)
            )
            assert len(uses) == ((5 if hidden else 1) if op is dw else 2)
            old.extend(uses)
        with graph.inserting_before(dw):
            joint = graph.call_function(ns.dw_transpose.default, args)
            joint.meta["val"] = [v.meta["val"] for v in old]
            for j, v in enumerate(old):
                new = graph.call_function(operator.getitem, (joint, j))
                new.meta["val"] = v.meta["val"]
                v.replace_all_uses_with(new)
        for n in old + original:
            graph.erase_node(n)
        stable_topological_sort(graph)


@torch.library.custom_op("rtx_study::bank_chains", mutates_args=(), device_types="cuda")
def chains(
    dw: list[Tensor],
    hidden: list[Tensor],
    banks: list[Tensor],
    first: bool,
    gate_first: bool,
) -> list[Tensor]:
    """The down transpose feeds the hidden projection. dW and gate T share no inputs."""
    args = list(decode(banks, 3))
    assert (
        len(dw) == 5
        and len(hidden) == 9
        and all(q.data_ptr() % 16 == 0 for q, *_ in args)
    )
    out = [
        vector_fake(q, s, 128, gate, panel, None) for q, s, gate, _, _, panel in args
    ]
    grads = []
    dz = []

    def transpose(i):
        q, s, gate, m, k, panel = args[i]
        launch(VectorTranspose(m // 128, k, gate, True, panel), m, k, q, s, *out[i])

    def dependent():
        transpose(0)
        dz.extend(
            dense._product(
                hidden[0], out[0][0], hidden[1], out[0][1], hidden[2], hidden[3:], *ADJ
            )
        )

    def independent():
        if gate_first:
            transpose(1)
        grads.extend(dense._product(*dw, [], "plain", 16, True, 128))
        if not gate_first:
            transpose(1)

    _launch_paired(
        dependent,
        independent,
        (*dw, *banks[2:], *out[1]),
        dw[0].device,
        caller_first=first,
    )
    grads[0].record_stream(torch.cuda.current_stream(dw[0].device))
    return [*grads, *dz, *out[1]]


@chains.register_fake
def chains_fake(dw, hidden, banks, first, gate_first):
    w, s = vector_fake(*banks[:2], 128, False, 384, None)
    return [
        *dense._product_fake(*dw, [], "plain", 16, True, 128),
        *dense._product_fake(hidden[0], w, hidden[1], s, hidden[2], hidden[3:], *ADJ),
        *vector_fake(*banks[2:], 128, True, 0, None),
    ]


def pair_chains(graph, transposes, policy):
    products = [
        n
        for n in graph.nodes
        if n.target == torch.ops.rtx_experimental.situ_product.default
    ]
    (dw,) = [
        n
        for n in products
        if n.args[6] == "plain" and n.args[0].meta["val"].shape[0] == 98304
    ]
    (hidden,) = [n for n in products if n.args[6:] == ADJ]
    assert dw.args[6:] == ("plain", 16, True, 128) and not dw.args[5] and not dw.kwargs
    assert len(hidden.args[5]) == 6 and not hidden.kwargs

    def uses(op, count):
        result = sorted(op.users, key=lambda v: v.args[1])
        assert len(result) == count and all(
            v.target == operator.getitem and v.args[1] == i
            for i, v in enumerate(result)
        )
        return result

    w, s = uses(transposes[0], 2)
    assert (
        hidden.args[1] is w
        and hidden.args[3] is s
        and all(list(v.users) == [hidden] for v in (w, s))
    )
    old = [*uses(dw, 1), *uses(hidden, 5), *uses(transposes[1], 2)]
    args = (
        list(dw.args[:5]),
        [hidden.args[0], hidden.args[2], hidden.args[4], *hidden.args[5]],
        [x for n in transposes for x in n.args[:2]],
        policy.endswith("A"),
        policy.startswith("chainG"),
    )
    with graph.inserting_before(dw):
        joint = graph.call_function(torch.ops.rtx_study.bank_chains.default, args)
        joint.meta["val"] = [v.meta["val"] for v in old]
        for j, v in enumerate(old):
            new = graph.call_function(operator.getitem, (joint, j))
            new.meta["val"] = v.meta["val"]
            v.replace_all_uses_with(new)
    for node in (*old, dw, hidden, w, s, *transposes):
        graph.erase_node(node)
    stable_topological_sort(graph)
