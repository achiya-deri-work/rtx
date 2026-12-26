"""Split the E32 input transpose from the two post-derivative scale packs."""

import operator
from contextvars import ContextVar
from dataclasses import dataclass

import torch
from cutlass import Int32, cute
from torch import Tensor

from rtx import experimental_situ_eden as dense
from rtx.experimental_ms_eden import _launch_paired
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.situ_eden import prepare
from rtx.kernels.situ_partner_tile import PartnerTile

from .situ_partner_rng import Inline, Partner, TrainingSeeds, check_key

# Change placement only during capture. The replayed graph holds no Python state.
PLACEMENT = ContextVar("early_x", default="serial_64_256")
ADJ = ("adjoint_paired_stream", 16, False, 32, 16, True)


@dataclass(frozen=True)
class Early(PartnerTile):
    @cute.jit
    def __call__(self, x, args, m: Int32, k: Int32, stream):
        self.run(x, args, m, k).launch(
            grid=(m * k // (64 * self.cols), 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def run(self, x, args, m: Int32, k: Int32):
        self.transpose(x, args, m, k, cute.arch.block_idx()[0])


@dataclass(frozen=True)
class Late:
    weight: Inline
    grad: Inline

    @cute.jit
    def __call__(self, x, args, m: Int32, k: Int32, stream):
        self.run(x, args).launch(
            grid=(self.weight.extra + self.grad.extra, 1, 1),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def run(self, tx, args):
        mx, tw, mw, key, outer, f, sx, fx, sw, fw = args
        b = cute.arch.block_idx()[0]
        tid = cute.arch.thread_idx()[0]
        if b < self.grad.extra:
            idx = b * 128 + tid
            scale = self.grad.rounder.tensor_scale(mx)
            if idx == 0:
                fx[0] = scale
                fx[1] = f[0]
            self.grad.round4(tx, scale, key, sx, idx)
        else:
            idx = (b - self.grad.extra) * 128 + tid
            scale = self.weight.rounder.tensor_scale(mw)
            if idx == 0:
                fw[0] = scale
                fw[1] = outer[0] * 32.0
            self.weight.round4(tw, scale, key, sw, idx)


@torch.library.custom_op("rtx_study::early_x", mutates_args=(), device_types="cuda")
def early(down: list[Tensor], hidden: list[Tensor], x: list[Tensor]) -> list[Tensor]:
    q = x[0]
    dense._check_buffers(
        q.device,
        x,
        [
            ((32768, 256), torch.uint8),
            ((32768, 32), torch.float8_e4m3fn),
            ((1,), torch.float32),
            ((128,), torch.float32),
        ],
    )
    if q.data_ptr() % 8:
        raise ValueError("Expected aligned X")
    mode, cols, threads = PLACEMENT.get().split("_")
    p = prepare(
        "partner_z", cols=32, vpl=16, segment=1024, rotation_size=16, static_width=512
    )
    op = Early(p, None, int(cols), int(threads))
    out = dense._alloc(q, 16384, 1024)

    def pack():
        launch(op, 32768, 512, *x, *out)

    results = []

    def products():
        if mode not in ("after", "hidden"):
            results.extend(dense._product(*down, [], "plain", 16, True, 32))
        results.extend(dense._product(*hidden[:5], hidden[5:], *ADJ))

    if mode in ("after", "hidden"):
        results.extend(dense._product(*down, [], "plain", 16, True, 32))
    if mode == "serial":
        products()
        pack()
    else:
        _launch_paired(
            products,
            pack,
            (*x, *out),
            q.device,
            caller_first=mode in ("products", "hidden"),
        )
    return [*results, *out]


@early.register_fake
def early_fake(down, hidden, x):
    return [
        *dense._product_fake(*down, [], "plain", 16, True, 32),
        *dense._product_fake(*hidden[:5], hidden[5:], *ADJ),
        *dense._alloc(x[0], 16384, 1024),
    ]


@torch.library.custom_op("rtx_study::late_x", mutates_args=(), device_types="cuda")
def late(
    tx: Tensor,
    mx: Tensor,
    tw: Tensor,
    mw: Tensor,
    seeds: Tensor,
    outer: Tensor,
    f: Tensor,
    index: int,
    start: int,
    other: int,
) -> list[Tensor]:
    key = check_key(seeds, index, tx.device)
    scalar = ((1,), torch.float32)
    dense._check_buffers(
        tx.device,
        [tx, mx, tw, mw, outer, f],
        [
            ((32768, 16), torch.bfloat16),
            scalar,
            ((8192, 64), torch.bfloat16),
            scalar,
            scalar,
            scalar,
        ],
    )
    sw, fw, sx, fx = late_fake(tx, mx, tw, mw, seeds, outer, f, index, start, other)
    launch(
        Late(Inline(tw, start), Inline(tx, other)),
        32768,
        256,
        tx,
        mx,
        tw,
        mw,
        key,
        outer,
        f,
        sx,
        fx,
        sw,
        fw,
    )
    return [sw, fw, sx, fx]


@late.register_fake
def late_fake(tx, mx, tw, mw, seeds, outer, f, index, start, other):
    return [
        tw.new_empty(tw.shape, dtype=torch.float8_e4m3fn),
        f.new_empty(2),
        tx.new_empty(tx.shape, dtype=torch.float8_e4m3fn),
        f.new_empty(2),
    ]


@torch.library.custom_op("rtx_study::prefix_x", mutates_args=(), device_types="cuda")
def prefix(
    down: list[Tensor],
    hidden: list[Tensor],
    x: list[Tensor],
    seeds: Tensor,
    outer: Tensor,
    index: int,
    start: int,
    other: int,
) -> list[Tensor]:
    mode, count = PLACEMENT.get().split("_")
    count = int(count)
    if mode not in ("hidden", "products", "pack") or not 0 < count < 32:
        raise ValueError("Expected 1 to 31 experts")
    rows = count * 1024
    q, s, f, signs = x
    dense._check_buffers(
        q.device,
        x,
        [
            ((32768, 256), torch.uint8),
            ((32768, 32), torch.float8_e4m3fn),
            ((1,), torch.float32),
            ((128,), torch.float32),
        ],
    )
    key = check_key(seeds, index, q.device)
    if q.data_ptr() % 8:
        raise ValueError("Expected aligned X")
    p = prepare(
        "partner_z", cols=32, vpl=16, segment=1024, rotation_size=16, static_width=512
    )
    out = dense._alloc(q, 16384, 1024)

    def pack():
        launch(Early(p, None, 64, 256), rows, 512, *x, *out)

    results = []

    def products():
        if mode != "hidden":
            results.extend(dense._product(*down, [], "plain", 16, True, 32))
        results.extend(dense._product(*hidden[:5], hidden[5:], *ADJ))

    if mode == "hidden":
        results.extend(dense._product(*down, [], "plain", 16, True, 32))
    _launch_paired(products, pack, (*x, *out), q.device, caller_first=mode != "pack")
    dd, qx, tx, qw, tw, dr = results
    mx, mw = dense._gradient_peaks(tx, tw).split(1)
    sw, fw, sx, fx = late_fake(tx, mx, tw, mw, seeds, f, outer, index, start, other)
    rounder = Partner(
        prepare(
            "partner_z",
            *tw.shape,
            cols=32,
            vpl=16,
            segment=1024,
            rotation_size=16,
            static_width=512,
            pack_scales=True,
        ),
        start,
    )
    # Each expert is an integer number of 128-row scale tiles. All offsets
    # remain aligned. Sign positions repeat at every expert boundary.
    suffix = PartnerTile(rounder, Inline(tx, other), 64, 256)
    launch(
        suffix,
        32768 - rows,
        512,
        q[rows:],
        s[rows:],
        f,
        signs,
        out[0][rows // 2 :],
        out[1][rows // 2 :],
        tw,
        mw,
        key,
        sw,
        fw,
        tx,
        mx,
        key,
        sx,
        fx,
        outer,
    )
    return [dd, qx, qw, dr, *out, sw, fw, sx, fx]


@prefix.register_fake
def prefix_fake(down, hidden, x, seeds, outer, index, start, other):
    dd, qx, tx, qw, tw, dr, *out = early_fake(down, hidden, x)
    return [
        dd,
        qx,
        qw,
        dr,
        *out,
        *late_fake(tx, None, tw, None, seeds, x[2], outer, index, start, other),
    ]


class EarlySeeds(TrainingSeeds):
    def __init__(self, prefix=False):
        self.prefix = prefix
        super().__init__(("routed",), share_gradient=False)
        self.hits = 0

    def __call__(self, graph):
        super().__call__(graph)
        ns = torch.ops.rtx_study
        products = [
            n
            for n in graph.nodes
            if n.target == torch.ops.rtx_experimental.situ_product.default
        ]
        found = [n for n in products if n.args[6:] == ADJ]
        if not found:
            return
        (hidden,) = found
        (down,) = [
            n
            for n in products
            if n.args[6] == "plain" and n.args[0].meta["val"].shape[0] == 16384
        ]
        (partner,) = [
            n for n in graph.nodes if n.target == ns.partner_seed.default and n.args[5]
        ]
        w, x, i, start, other, gate, tile, e = partner.args
        assert (gate, tile, e) == (True, "64x64x256", 32)
        assert (
            down.args[6:] == ("plain", 16, True, 32)
            and not down.args[5]
            and not down.kwargs
        )
        assert len(hidden.args[5]) == 6 and not hidden.kwargs
        assert w[6] is x[2] and w[3] is hidden.args[5][3]

        def get(node):
            users = sorted(node.users, key=lambda u: u.args[1])
            assert all(
                u.target == operator.getitem and u.args[1] == j
                for j, u in enumerate(users)
            )
            return users

        a, b, c = map(get, (down, hidden, partner))
        assert (len(a), len(b), len(c)) == (1, 5, 6)

        def replace(target, args, olds):
            joint = graph.call_function(target, args)
            joint.meta["val"] = [v.meta["val"] for v in olds]
            for j, v in enumerate(olds):
                new = graph.call_function(operator.getitem, (joint, j))
                new.meta["val"] = v.meta["val"]
                v.replace_all_uses_with(new)

        if self.prefix:
            with graph.inserting_before(hidden):
                replace(
                    ns.prefix_x.default,
                    (
                        list(down.args[:5]),
                        [*hidden.args[:5], *hidden.args[5]],
                        list(w[:4]),
                        w[6],
                        x[3],
                        i,
                        start,
                        other,
                    ),
                    [*a, b[0], b[2], b[4], *c],
                )
            graph.eliminate_dead_code()
            assert all(v not in graph.nodes for v in (down, hidden, partner))
        else:
            with graph.inserting_before(partner):
                replace(
                    ns.late_x.default,
                    (x[0], x[1], w[4], w[5], w[6], w[2], x[3], i, start, other),
                    c[2:],
                )
            with graph.inserting_before(hidden):
                replace(
                    ns.early_x.default,
                    (
                        list(down.args[:5]),
                        [*hidden.args[:5], *hidden.args[5]],
                        list(w[:4]),
                    ),
                    [*a, *b, *c[:2]],
                )
            for v in (*c, partner, *a, *b, down, hidden):
                graph.erase_node(v)
        from torch._inductor.pattern_matcher import stable_topological_sort

        stable_topological_sort(graph)
        graph.lint()
        self.hits += 1
