"""Transfer two independent H128 overlap decisions to larger expert pools."""

import operator

import torch
from torch._inductor.pattern_matcher import stable_topological_sort

from rtx.experimental_ms_eden import _launch_paired
from rtx.experimental_situ_eden import _check_buffers, _product, _product_fake
from rtx.experimental_situ_moe import _token_dw_fake
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_scatter_dy import ScatterRow
from rtx.kernels.situ_token_tile import TokenTile

SHAPES = {
    (64, 4096, 1024, 8),
    (128, 8192, 768, 4),
}
MODES = ("adjoint_paired_stream", "adjoint_paired_panel", "adjoint_paired_fma")


@torch.library.custom_op("rtx_study::pool_dy", mutates_args=(), device_types="cuda")
def pool_dy(
    g: torch.Tensor,
    inv: torch.Tensor,
    index: torch.Tensor,
    signs: torch.Tensor,
    experts: int,
    tile_first: bool,
    stripe: int,
) -> list[torch.Tensor]:
    n, d = g.shape
    routes = inv.shape[1]
    if (experts, n, d, routes) not in SHAPES or stripe not in (0, 64, 256):
        raise ValueError("Expected a supported H128 pool geometry")
    if g.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("Expected FP32 or BF16 gradient")
    _check_buffers(
        g.device,
        [g, inv, index, signs],
        [
            ((n, d), g.dtype),
            ((n, routes), torch.int64),
            ((n * routes,), torch.int32),
            ((128,), torch.float32),
        ],
    )
    if g.data_ptr() % 32:
        g = g.clone()
    row, tmp, dw, scale = fake_dy(g, inv, index, signs, experts, tile_first, stripe)

    def scatter():
        launch(ScatterRow(d, routes, g.dtype == torch.float32), n, d, g, inv, row, tmp)

    def transpose():
        launch(
            TokenTile(d, n * routes // experts, 64, 128, stripe=stripe),
            n * routes,
            d,
            g,
            signs,
            dw,
            scale,
            index,
        )

    _launch_paired(
        scatter,
        transpose,
        (g, signs, index, dw, scale),
        g.device,
        caller_first=not tile_first,
    )
    return [row, tmp, dw, scale]


@pool_dy.register_fake
def fake_dy(g, inv, index, signs, experts, tile_first, stripe):
    n, d = g.shape
    return [
        g.new_empty((inv.numel(), d // 2), dtype=torch.uint8),
        g.new_empty((n, d // 16), dtype=torch.bfloat16),
        *_token_dw_fake(g, index, signs, experts, 32, 16),
    ]


@torch.library.custom_op("rtx_study::pool_hidden", mutates_args=(), device_types="cuda")
def pool_hidden(
    w: list[torch.Tensor], x: list[torch.Tensor], mode: str, experts: int, first: bool
) -> list[torch.Tensor]:
    if len(w) != 5 or len(x) != 11 or mode not in MODES or experts not in (64, 128):
        raise ValueError("Expected H128 dW and hidden gradient")
    primary, side = [], []
    device = w[0].device
    if any(t.device != device for t in (*x, *w)):
        raise ValueError("All operands must be on the same device")
    caller = torch.cuda.current_stream(device)

    def hidden():
        primary.extend(_product(*x[:5], x[5:], mode, 16, False, experts, 16, True))

    def weight():
        (grad,) = _product(*w, [], "plain", 16, True, experts)
        grad.record_stream(caller)
        side.append(grad)

    _launch_paired(hidden, weight, w, device, caller_first=first)
    return [*side, *primary]


@pool_hidden.register_fake
def fake_hidden(w, x, mode, experts, first):
    return [
        *_product_fake(*w, [], "plain", 16, True, experts),
        *_product_fake(*x[:5], x[5:], mode, 16, False, experts, 16, True),
    ]


def replace(graph, op, args, olds, dead):
    with graph.inserting_before(dead[0]):
        pair = graph.call_function(op, args)
        pair.meta["val"] = [x.meta["val"] for x in olds]
        for i, old in enumerate(olds):
            new = graph.call_function(operator.getitem, (pair, i))
            new.meta["val"] = old.meta["val"]
            old.replace_all_uses_with(new)
    for n in [*olds, *dead]:
        graph.erase_node(n)


def items(op, count):
    nodes = sorted(op.users, key=lambda n: n.args[1])
    assert len(nodes) == count and all(
        n.target == operator.getitem and n.args == (op, i) for i, n in enumerate(nodes)
    )
    return nodes


def rewrite(graph, variant, counts):
    """Pair by data edges, including when several identical layers share a graph."""
    opts = set(variant.split("+"))
    if opts - {"current", "row", "tile", "s64", "s256", "hidden", "weight"}:
        raise ValueError("Unknown pool schedule")
    dy = opts & {"row", "tile", "s64", "s256"}
    prod = opts & {"hidden", "weight"}
    if len(dy) > 1 or len(prod) > 1 or ("current" in opts and len(opts) > 1):
        raise ValueError("Incompatible pool schedules")
    if variant == "current":
        return
    ns = torch.ops.rtx_experimental
    products = graph.find_nodes(op="call_function", target=ns.situ_product.default)
    for token in list(
        graph.find_nodes(op="call_function", target=ns.situ_token_dw.default)
    ):
        source, index, signs, e = token.args[:4]
        if e not in (64, 128):
            continue
        copy = (
            source.target == operator.getitem
            and source.args[1] == 2
            and source.args[0].target == ns.situ_scatter_dy.default
        )
        if copy:
            scatter = source.args[0]
            assert list(source.users) == [token]
        else:
            (scatter,) = [
                s for s in source.users if s.target == ns.situ_scatter_dy.default
            ]
        g, inv = scatter.args[:2]
        assert (*g.meta["val"].shape, inv.meta["val"].shape[1]) in [
            s[1:] for s in SHAPES if s[0] == e
        ]
        assert token.args[4:7] == (32, 16, 16) and not token.kwargs
        qr, tr, *_ = items(scatter, 2 + int(copy))
        qt, tt = items(token, 2)
        if prod:
            (dw,) = [p for p in products if p.args[0] is qt]
            (hidden,) = [p for p in products if p.args[0] is qr]
            assert (
                dw.args[6:] == ("plain", 16, True, e)
                and not dw.kwargs
                and not dw.args[5]
            )
            mode = hidden.args[6]
            assert (
                mode in MODES
                and hidden.args[7:] == (16, False, e, 16, True)
                and not hidden.kwargs
            )
            replace(
                graph,
                torch.ops.rtx_study.pool_hidden.default,
                (
                    list(dw.args[:5]),
                    [*hidden.args[:5], *hidden.args[5]],
                    mode,
                    e,
                    "hidden" in prod,
                ),
                items(dw, 1) + items(hidden, 5),
                [hidden, dw],
            )
            counts["pool_hidden"] += 1
        if dy:
            stripe = 64 if "s64" in dy else 256 if "s256" in dy else 0
            replace(
                graph,
                torch.ops.rtx_study.pool_dy.default,
                (g, inv, index, signs, e, "row" not in dy, stripe),
                [qr, tr, qt, tt],
                [token, *([source] if copy else []), scatter],
            )
            counts["pool_dy"] += 1
    stable_topological_sort(graph)
    graph.lint()
