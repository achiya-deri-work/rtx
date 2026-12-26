"""Experimental E128 tall columns. Run each schedule in a fresh process."""

import argparse
import json
from pathlib import Path

import torch

from rtx import _routing_hard as hard
from rtx import routing


def check(output=None):
    from rtx._routing_execution import sinkhorn

    torch.manual_seed(766)
    scores = torch.randn(65536, 128, device="cuda", requires_grad=True)
    grad = torch.randn_like(scores)

    def transport(name):
        cfg = routing.RoutingKernelConfig(
            flat_row_backend=name,
            flat_column_shards_forward=8,
            flat_column_shards_backward=8,
        )
        out, history = sinkhorn(scores, 4, 5, tuple(cfg.to_token()))
        return out.detach(), history, torch.autograd.grad(out, scores, grad)[0]

    def run(backend):
        rank = 2048
        wide = backend == "warp_cached"
        result = hard.quantile(scores.detach(), rank, 1024 if wide else 128, True)
        prices = hard._initialize_native(
            scores.detach(), 4, 5, "native_warp_wide" if wide else "native_warp", 128
        )
        return result, *prices, *transport(backend)

    graphs = {}
    for key in ("warp", "warp_cached"):
        run(key)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            values = run(key)
        graphs[key] = graph, values
    for mode in ("random", "tied", "scaled"):
        with torch.no_grad():
            if mode == "tied":
                scores.round_()
                scores[:, 0].zero_()
            if mode == "scaled":
                scores.normal_(0, 5)
                grad.normal_()
            for graph, _ in graphs.values():
                graph.replay()
            baseline = graphs["warp"][1]
            torch.testing.assert_close(
                baseline[0], scores.topk(2049, dim=0).values[-1], rtol=0, atol=0
            )
            for i, (a, b) in enumerate(
                zip(baseline, graphs["warp_cached"][1], strict=True)
            ):
                if not torch.equal(a, b):
                    raise ValueError((mode, i))
            print(mode, "exact", flush=True)

    if output:
        from .compare_h128_columns import capture
        from .profile_tail_updates import observe
        from .profile_trained_eden import timed

        # Time fixed-input operations independently of full-model routing.
        # The paired helper names its reference "nv". Here it is the tall
        # schedule. Both versions use FP32 scores.
        scores.detach().normal_()
        stages = {}
        for name, op in (
            (
                "column",
                lambda wide: hard.quantile(
                    scores.detach(), 2048, 1024 if wide else 128, True
                ),
            ),
            ("assignment", None),
            ("sinkhorn", lambda wide: transport("warp_cached" if wide else "warp")),
        ):
            stages[name] = {}
            for wide, label in ((True, "nv"), (False, "fallback")):
                if name == "assignment":
                    stages[name][label] = capture(
                        scores.detach(), "native_warp_wide" if wide else "native_warp"
                    )
                    continue
                op(wide)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    values = op(wide)
                stages[name][label] = (
                    graph,
                    values if isinstance(values, tuple) else (values,),
                )
        before = observe()
        records = timed(stages, False)
        for pair in stages.values():
            for graph, _ in pair.values():
                graph.replay()
            for a, b in zip(pair["fallback"][1], pair["nv"][1], strict=True):
                if not torch.equal(a, b):
                    raise ValueError("Changed timed output")
        with output.open("x") as f:
            json.dump(
                {
                    "timings": records,
                    "before": before,
                    "after": observe(),
                    "device": str(torch.cuda.get_device_properties(0).uuid),
                },
                f,
                allow_nan=False,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--timing", type=Path)
    args = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        check(args.timing)
