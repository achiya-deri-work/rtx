"""Overlap the independent SiTU weight products with dHidden or dX in D512."""

import argparse
import json
import operator
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from torch import Tensor

from rtx import experimental_dense_inductor as compiler
from rtx import experimental_situ_eden as dense
from rtx.experimental_direct_projection import _prepared
from rtx.experimental_ms_eden import _launch_paired

from . import compare_eden_inverse as inverse
from . import compare_situ_local as local


def _primary(values, gate):
    return (
        *values[:5],
        list(values[5:]),
        "row_restore" if gate else "adjoint_paired_corrected",
        16,
        gate,
        1,
        16,
        False,
        True,
    )


@torch.library.custom_op(
    "rtx_study::dense_products", mutates_args=(), device_types="cuda"
)
def products(
    primary: list[Tensor], weight: list[Tensor], gate: bool, first: bool, tile: str
) -> list[Tensor]:
    assert len(primary) == (5 if gate else 9) and len(weight) == 5
    dw = weight[0].new_empty(
        (weight[0].size(0), weight[1].size(0)), dtype=torch.bfloat16
    )
    run_w = _prepared(*weight, tile, dw)
    main = []

    def run():
        main.extend(dense._run_product(*_primary(primary, gate)))

    _launch_paired(run, run_w, (*weight, dw), dw.device, caller_first=first)
    return [dw, *main]


@products.register_fake
def _fake(primary, weight, gate, first, tile):
    return [
        weight[0].new_empty(
            (weight[0].size(0), weight[1].size(0)), dtype=torch.bfloat16
        ),
        *dense._product_fake(*_primary(primary, gate)),
    ]


class ProductPass(compiler.DenseScaleRounding):
    def __init__(self, *args, placement, **kw):
        super().__init__(*args, **kw)
        self.placement = placement

    def uuid(self):
        return (super().uuid(), self.placement)

    def __call__(self, graph):
        super().__call__(graph)
        ops = [n for n in graph.nodes if n.target == dense._product._opoverload]
        for dw in ops:
            if dw._erased or dw.args[6] != "64x128":
                continue
            assert not dw.kwargs and not dw.args[5] and dw.args[7] == 16
            partner = dw.args[1].args[0]
            assert partner.target == compiler._pair._opoverload
            gate = partner.args[6]
            mode = self.placement[int(gate)]
            if mode == "-":
                continue
            (primary,) = [
                n
                for n in ops
                if not n._erased
                and n is not dw
                and n.args[1].args
                and n.args[1].args[0] is partner
            ]
            assert not primary.kwargs and primary.args[6:11] == (
                "row_restore" if gate else "adjoint_paired_corrected",
                16,
                gate,
                1,
                16,
            ), primary.args[6:]
            old = []
            for node in (dw, primary):
                users = sorted(node.users, key=lambda u: u.args[1])
                assert all(
                    u.target == operator.getitem and u.args[1] == i
                    for i, u in enumerate(users)
                )
                old.extend(users)
            assert len(old) == (2 if gate else 5)
            args = (
                [*primary.args[:5], *primary.args[5]],
                list(dw.args[:5]),
                gate,
                mode == "x",
                {"w": "64x128", "x": "64x128", "s": "64x64", "p": "plain", "k": "k256"}[
                    mode
                ],
            )
            with graph.inserting_before(max((dw, primary))):
                out = graph.call_function(products._opoverload, args)
                out.meta["val"] = [n.meta["val"] for n in old]
                for i, n in enumerate(old):
                    use = graph.call_function(operator.getitem, (out, i))
                    use.meta["val"] = n.meta["val"]
                    n.replace_all_uses_with(use)
            for node in (*old, dw, primary):
                graph.erase_node(node)
            self.counts["gate" if gate else "down"] += 1
        graph.lint()


def measure(opt, variants, reverse):
    timing = local.job.timing
    interleave = timing.interleave

    def compare(_, order, create, validate):
        def make(key):
            if key == "mx":
                return create("mx")
            if key == "guard":
                return create("guard_both")
            passes = []

            def build(**kwargs):
                obj = ProductPass(placement=key, **kwargs)
                passes.append(obj)
                return obj

            with ExitStack() as ctx:
                ctx.enter_context(patch.object(compiler, "DenseScaleRounding", build))
                if key.endswith("+"):
                    ctx.enter_context(
                        patch.object(
                            inverse.adj, "CorrectedDerivative", inverse.BothAdjoint
                        )
                    )
                    ctx.enter_context(
                        patch.object(
                            inverse.dual, "GuardedDualGradient", inverse.BothGradient
                        )
                    )
                    ctx.enter_context(
                        patch.object(
                            inverse.situ_eden, "producer_scale_rtz4", inverse.scale_rz
                        )
                    )
                arm = create("guard_both")
            (custom,) = passes
            for i, family in enumerate(("down", "gate")):
                assert custom.counts[family] == (0 if key[i] == "-" else 6)
            return arm

        def check(arms):
            result = validate({**arms, "x4": arms["guard"]})
            result.pop("x4")
            return result

        return interleave(["mx", "guard", *variants], order, make, check)

    with patch.object(timing, "interleave", compare):
        return local.measure(512, opt, ["guard_both"], reverse)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=("adamw", "muon"))
    p.add_argument("out", type=Path)
    p.add_argument("--variants", nargs="+", default=["w-", "x-", "ww", "wx", "xx"])
    p.add_argument("--reverse", action="store_true")
    args = p.parse_args()
    if args.out.exists() or any(
        len(k.removesuffix("+")) != 2 or set(k[:2]) - set("xw-spk")
        for k in args.variants
    ):
        p.error("Use a fresh output and two-character placements")
    local.job.load(
        name="rtx_e32_capture",
        sources=[str(Path(__file__).with_name("situ_e32_capture.cpp"))],
        with_cuda=True,
        is_python_module=False,
    )
    local.job.dense.job.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        data = measure(args.opt, args.variants, args.reverse)
    with args.out.open("x") as f:
        json.dump(data, f, allow_nan=False)
