"""Stream-owned CUDA conditional graphs for bounded variable-degree repair."""

from concurrent.futures import ThreadPoolExecutor
from threading import RLock

import torch

from ._managed import guard_submission, install
from .runtime import (
    BoundedCache,
    runner_cache_byte_limit,
    runner_cache_limit,
    tensor_storage_bytes,
)

_plans = BoundedCache(
    runner_cache_limit("constrained", namespace="ROUTING"),
    max_bytes=runner_cache_byte_limit("constrained", namespace="ROUTING"),
    sizeof=tensor_storage_bytes,
)


class _Plan:
    def __init__(self, scores, capacity, lower, upper, rounds):
        from ._routing_graph import ConditionalRoutingGraph
        from ._routing_hard import _compile_body
        from ._routing_reference import _deterministic_tie_break
        from .constrained import coverage_repair_step, token_degrees
        from .kernels.routing_selection import compile_condition

        n, e = scores.shape
        from ._resources import install_graph_resource_tracking

        install_graph_resource_tracking()
        self.stream = torch.cuda.current_stream(scores.device)
        self.lock = RLock()
        self.input = torch.empty_like(scores)
        self.ordered = torch.empty_like(scores)
        self.ids = scores.new_empty((e, capacity), dtype=torch.int64)
        self.loads = scores.new_empty(n, dtype=torch.int64)
        self.phase = scores.new_empty((), dtype=torch.int64)
        self.input.copy_(scores)
        self.tie = _deterministic_tie_break(n, e, device=scores.device, magnitude=1e-6)
        args = (self.ordered, self.ids, self.loads, self.phase)
        self.__rtx_resources__ = (*args, self.input, self.tie)

        def initialize():
            torch.add(self.input, self.tie, out=self.ordered)
            self.ids.copy_(torch.topk(self.ordered, capacity, dim=0).indices.T)
            self.loads.copy_(token_degrees(self.ids, n))
            self.phase.zero_()

        def build(early):
            def step(x, ids, degrees, phase):
                return coverage_repair_step(
                    x, ids, degrees, phase, lower, upper, early=early
                )

            return _compile_body(step, args)

        fast = build(True)
        late = build(False) if rounds > 4 else fast
        self.ops = (fast, late)

        def body(op):
            ids, loads, phase = op(*args)
            self.ids.copy_(ids)
            self.loads.copy_(loads)
            self.phase.copy_(phase)

        def capture(fn):
            graph = torch.cuda.CUDAGraph(keep_graph=True)
            with torch.cuda.graph(graph, stream=stream):
                fn()
            return graph

        stream = torch.cuda.Stream(device=scores.device)
        stream.wait_stream(self.stream)
        with torch.cuda.stream(stream):
            for _ in range(2):
                initialize()
                body(fast)
                body(late)
            self.initializer = capture(initialize)
            first = capture(lambda: body(fast))
            last = capture(lambda: body(late)) if rounds > 4 else first
        stream.synchronize()
        # Both graph stages consult the current degrees. No CPU polls and
        # no unconditional first round for an already feasible assignment.
        predicate = compile_condition(n, lower, rounds, upper)
        early = (first, compile_condition(n, lower, 4, upper)) if rounds > 4 else None
        self.graph = ConditionalRoutingGraph(
            self.initializer,
            last,
            self.loads,
            self.phase,
            n,
            lower,
            rounds,
            scores.device.index,
            condition=predicate,
            early=early,
        )

    def launch(self, x):
        with self.lock:
            self.input.copy_(x)
            self.graph.launch(self.stream.cuda_stream)
            return self.ids.clone(), self.loads.clone(), self.phase.clone()

    def __del__(self):
        graph = getattr(self, "graph", None)
        if graph is not None:
            try:
                self.stream.synchronize()
                graph.close()
            except (RuntimeError, AttributeError):  # CUDA may already be shut down.
                return


@torch.library.custom_op(
    "rtx_routing::constrained_adaptive", mutates_args=(), device_types="cuda"
)
@guard_submission
def adaptive(
    x: torch.Tensor, capacity: int, lower: int, upper: int, rounds: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from .routing import _validate_native_device

    n, e = x.shape
    if (
        not 1 <= lower <= upper <= e
        or not 1 <= capacity <= n
        or not n * lower <= e * capacity <= n * upper
        or rounds < 1
        or x.dtype != torch.float32
        or not x.is_contiguous()
        or n * e >= 2**31
    ):
        raise ValueError("Invalid constrained plan operands or bounds")
    _validate_native_device(x.device.index)
    install()
    with torch.cuda.device(x.device):
        stream = torch.cuda.current_stream(x.device)
        key = (x.device.index, stream.cuda_stream, n, e, capacity, lower, upper, rounds)
        with _plans._lock:
            plan = _plans.get(key)
            if plan is None:
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError(
                        "Warm ConstrainedRouter on this stream before capture"
                    )

                def prepare():
                    with (
                        torch.cuda.device(x.device),
                        torch.cuda.stream(stream),
                        torch.no_grad(),
                    ):
                        return _Plan(x, capacity, lower, upper, rounds)

                with ThreadPoolExecutor(max_workers=1) as pool:
                    plan = pool.submit(prepare).result()
                _plans[key] = plan
        return plan.launch(x)


@adaptive.register_fake
def _fake(x, capacity, lower, upper, rounds):
    n, e = x.shape
    return tuple(
        x.new_empty(shape, dtype=torch.int64) for shape in ((e, capacity), (n,), ())
    )


def _clear_runtime_caches(*, preserve_compiled=False):
    count = len(_plans)
    _plans.clear()
    return {"constrained_plans": count}
