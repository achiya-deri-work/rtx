"""Compare hard assignment concurrent with independent shared SiTU in E32."""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch
from torch import Tensor

from rtx import _routing_hard as hard
from rtx import _routing_reference as reference
from rtx import experimental_mxfp8_glu as mx
from rtx import experimental_situ_eden as dense
from rtx import experimental_situ_moe as routed_ops
from rtx import experimental_situ_step as step
from rtx._routing_metadata import routing_metadata
from rtx._routing_sequence import _Transport
from rtx.experimental_ms_eden import _launch_paired
from rtx.routing import QB_BACKENDS, BalancedRouting

from . import compare_e32_saves as study
from . import compare_situ_published_model as model
from .transfer_situ_products import SCHEDULES


def shared(x, gu, down, peaks, gate, compiled):
    if not peaks:
        return list(mx._forward(x, gu, down, False, gate, True))
    r, ones, factors, df = step._bank_peaks(x, gu, down, *peaks[:2], 32, compiled)
    aq, sa, gq, gs, wq, ws = dense._pack_grid(x, gu, down, r, ones, df, "x4")
    pre, q, s = dense._product(aq, gq, sa, gs, df[:2], [r], "gate_" + gate + "_row", 16)
    (y,) = dense._product(q, wq, s, ws, df[2:], [], "plain", 16)
    result = [y, r, factors, df, pre, aq, sa, gq, gs, wq, ws, q, s]
    if len(peaks) == 4:
        result.extend(
            routed_ops._square_weights(
                peaks[2].flatten(0, 1), factors[1:2], 32, True, True, 0
            )
        )
        result.extend(
            routed_ops._square_weights(
                peaks[3].flatten(0, 1), factors[3:], 32, False, True, 0
            )
        )
    return result


@torch.library.custom_op(
    "rtx_study::e32_shared_route", mutates_args=(), device_types="cuda"
)
def pair(
    scores: Tensor,
    x: Tensor,
    gu: Tensor,
    down: Tensor,
    peaks: list[Tensor],
    gate: str,
    token: list[int],
    qb: int,
    rounds: int,
    owner: int,
    compiled: bool,
    caller_first: bool,
) -> list[Tensor]:
    if (
        scores.shape != (8192, 32)
        or x.shape != (8192, 512)
        or scores.device != x.device
    ):
        raise ValueError("Expected one E32 pool")
    ids = scores.new_empty((8192, 4), dtype=torch.int64)
    result = [ids]

    def route():
        hard.hard_schedule_into(
            scores,
            ids,
            4,
            qb,
            rounds,
            bool(token[6]),
            owner,
            token[7],
            QB_BACKENDS[token[8]],
            token[9],
            token[12],
            token[13],
            bool(token[14]),
        )

    def compute():
        result.extend(shared(x, gu, down, peaks, gate, compiled))

    with torch.cuda.device(scores.device):
        _launch_paired(
            compute, route, (scores, ids), scores.device, caller_first=caller_first
        )
    return result


@pair.register_fake
def fake_pair(
    scores, x, gu, down, peaks, gate, token, qb, rounds, owner, compiled, caller_first
):
    return [
        scores.new_empty((8192, 4), dtype=torch.int64),
        *shared(x, gu, down, peaks, gate, compiled),
    ]


class SharedNV(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gu, down, plan, y, r, df, pre, aq, sa, gq, gs, wq, ws, q, s):
        ctx.grouped = ctx.hidden = ctx.reverse_x = False
        ctx.dx_panel, ctx.experts = 0, 1
        ctx.joint_peaks, ctx.plan = True, plan
        fx, fg, fz, fd = df.split(1)
        ctx.save_for_backward(r, pre, aq, sa, fx, gq, gs, fg, wq, ws, fd, q, s, fz)
        return y.view_as(y)

    backward = staticmethod(dense._SiTU.backward)


class SharedMX(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gu, down, y, z, s, pre, codes):
        ctx.save_for_backward(x, gu, down, z, s, pre, codes)
        return y.view_as(y)

    @staticmethod
    def backward(ctx, dy):
        x, gu, down, z, s, pre, codes = ctx.saved_tensors
        return (
            *mx._adjoint(
                x, gu, down, dy.contiguous(), z, s, pre, codes, "separate", True
            ),
            None,
            None,
            None,
            None,
            None,
        )


def forward(self, x):
    z = x.flatten(0, 1)
    router = self.router
    token = tuple(router.config.to_token())
    assert self.sinkhorn_length == 512 and router.top_k == 4 and token[10] == 1
    scores = router.log_affinities(z).contiguous()
    logp, prob = _Transport.apply(
        scores, self.sinkhorn_length, 4, router.sinkhorn_iterations, token
    )
    torch._assert_async(torch.isfinite(logp).all(), "Nonfinite sequence transport")
    sg, sd = self.shared_gate_up, self.shared_down
    if self.publish:
        peaks = [self.gu_peak, self.down_peak]
        if self.banks:
            assert not self.plan.dx_panel and not self.plan.down_panel
            peaks.extend((self.gate_up, self.down))
        plan = dense._DenseRotationPlan(
            **{k: getattr(self.shared_schedule, k) for k in dense._DENSE_FIELDS}
        )
        gate = plan.gate_path
        assert not plan.down_k128 and plan.gate_warps == 16
    else:
        assert self.mode == "mx"
        peaks, gate = [], self.shared_gate_tile
    with torch.no_grad():
        ids, y, *saved = pair(
            prob,
            z,
            sg,
            sd,
            peaks,
            gate,
            list(token),
            router.dual_iterations,
            router.repair_rounds,
            id(router),
            torch.compiler.is_compiling(),
            self.compute_first,
        )
    torch._assert_async(
        (reference.assignment_loads(ids, 32) == 1024).all(),
        "Balanced repair exhausted its budget",
    )
    route = BalancedRouting(
        *routing_metadata(logp, ids, num_real_tokens=8192, threads=token[11])
    )
    if self.publish:
        r, factors, *rest = saved
        with torch.no_grad():
            if self.banks:
                rest, weights = rest[:-8], rest[-8:]
                packed = [
                    *weights,
                    *routed_ops._scatter(z, factors[:1], r, route[2], True),
                ]
            else:
                packed = step._published_grid(
                    z,
                    self.gate_up,
                    self.down,
                    r,
                    factors,
                    route[2],
                    self.plan.dx_panel,
                    self.plan.down_panel,
                    self.reverse,
                    False,
                    0,
                    self.plan.gate,
                )
        routed = step._apply(
            z,
            self.gate_up,
            self.down,
            route,
            self.plan,
            (r, factors, *packed),
            graph_cast=self.graph_cast,
        )
        output = SharedNV.apply(z, sg, sd, plan, y, r, *rest)
    else:
        routed = mx.saved_situ_experts(
            z, self.gate_up, self.down, route, config=self.cfg
        )
        output = SharedMX.apply(z, sg, sd, y, *saved)
    return (routed + output.float()).bfloat16().view_as(x)


def trace(keys, reverse, create, validate):
    arms = {k: create(k) for k in (keys[::-1] if reverse else keys)}
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    for key, arm in arms.items():
        with torch.cuda.nvtx.range("expert_" + key):
            arm.advance(12)
            torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    assert all(a.cursor == 24 for a in arms.values())
    return {
        "scores": validate(arms),
        "history": {k: a.history for k, a in arms.items()},
    }


def run(board, reverse, labels, count_tile=None):
    half = SCHEDULES["half"]
    old = study.job.capture
    variants = {
        key: ("mx", 2048, False)
        if key.startswith("mx")
        else ("overlap" if board else "joint", 2048, True)
        for key in labels
    }
    calls = iter(reversed(labels) if bool(board) ^ reverse else labels)

    def capture(a, ids, ref, mode):
        k = next(calls)
        assert mode.startswith("mx") == k.startswith("mx")
        enabled = k.endswith("_count")
        k = k.removesuffix("_count")

        def histogram(assignments, num_experts):
            from rtx.experimental_routing_counts import counts

            assert num_experts == 32 and assignments.shape == (8192, 4)
            return counts(assignments, *count_tile)

        context = (
            patch.object(reference, "assignment_loads", histogram)
            if enabled
            else nullcontext()
        )
        if k in ("mx", "nv"):
            with context:
                return old(a, ids, ref, mode)

        class Overlap(model.Bank):
            compute_first = k.endswith("first")
            banks = "banks" in k

        Overlap.forward = forward
        with context, patch.object(model, "Bank", Overlap):
            return old(a, ids, ref, mode)

    with patch.object(study.job, "capture", capture):
        data = study.run(
            board,
            [],
            bool(board) ^ reverse,
            variants=variants,
            shared_products=dict.fromkeys(labels, half),
        )
    if count_tile:
        data["count_tile"] = count_tile
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    p.add_argument("out", type=Path)
    labels = (
        "mx",
        "nv",
        "mx_side",
        "nv_side",
        "mx_first",
        "nv_first",
        "nv_banks",
        "nv_banks_first",
    )
    p.add_argument(
        "keys", nargs="+", choices=(*labels, *(k + "_count" for k in labels))
    )
    p.add_argument("--count-tile", type=int, nargs=2)
    p.add_argument("--trace", action="store_true")
    p.add_argument("--reverse", action="store_true")
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a new output")
    if len(set(args.keys)) != len(args.keys) or any(
        k.endswith("_count") for k in args.keys
    ) != bool(args.count_tile):
        p.error("Use unique keys and specify --count-tile for counted variants")
    study.job.base.study.setup()
    torch.set_float32_matmul_precision("highest")
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
        patch.object(study.job.base.timing, "interleave", trace)
        if args.trace
        else nullcontext(),
    ):
        data = run(args.board, args.reverse, args.keys, args.count_tile)
    with args.out.open("x") as f:
        json.dump(data, f, allow_nan=False)
