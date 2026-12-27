"""Optional FP32 L2 partials from the rounded routed expert gradients."""

import statistics
import time

import torch


def _partials(grad, leaf):
    # No persistent pointer table. A single backward returns sibling views,
    # so accumulation, copies and normal in-place edits invalidate reuse.
    if leaf is None or leaf.grad is None:
        return None
    tail = leaf.grad
    if (
        grad.is_inference()
        or grad._version
        or tail._version
        or not grad.is_contiguous()
        or not tail.is_contiguous()
        or grad.untyped_storage().data_ptr() != tail.untyped_storage().data_ptr()
        or tail.data_ptr() != grad.data_ptr() + grad.nbytes
    ):
        return None
    return tail


def global_norm(params, leaves):
    full, parts = [], []
    for p in params:
        tail = _partials(p.grad, leaves.get(p))
        if tail is None:
            full.append(p.grad)
        else:
            parts.append(tail)
    norms = list(torch._foreach_norm(full, 2, dtype=torch.float32)) if full else []
    if parts:
        norms.append(torch.cat(parts).sum().sqrt())
    return torch.linalg.vector_norm(torch.stack(norms))


class ExpertNorm:
    """The two leaves transport the warp sums through eager and compiled autograd."""

    def __init__(self, unit, policy):
        self.search = unit.search
        self.shape = tuple(unit.edges[1].shape)
        self.policy = policy
        self.by_shape = {}
        self.leaves = tuple(
            torch.empty(
                p.numel() // 4096,
                device=p.device,
                dtype=torch.float32,
                requires_grad=True,
            )
            for p in unit.edges
        )

    def select(self, ids, plan):
        from ..experimental_situ_moe import _capacity

        if not torch.is_grad_enabled():
            return None, None
        if self.policy == "fused":
            return self.leaves
        key = (_capacity(ids), plan.dw_k128)
        if key not in self.by_shape:
            if (
                self.search.mode == "off"
                or torch.compiler.is_compiling()
                or torch.cuda.is_current_stream_capturing()
            ):
                return None, None
            from ._muon_schedule import _select

            record = _select(
                self.search,
                ids.device,
                ("grad_norm", self.shape, key),
                ("torch", "fused"),
                lambda budget, deadline: _trials(
                    ids.device, *self.shape, *key, deadline
                ),
            )
            self.search.results[f"grad_norm{key}"] = record
            self.by_shape[key] = record.get("winner") == 1
        return self.leaves if self.by_shape[key] else (None, None)


def _trials(device, e, d, h, k, k128, deadline):
    from ..experimental_situ_eden import _product, _split_gradient
    from ._tuning import _measure

    rng = torch.Generator(device=device).manual_seed(356)

    def operand(n):
        return torch.randint(
            256, (e * n, k // 2), dtype=torch.uint8, device=device, generator=rng
        )

    def scales(n):
        return (torch.rand((e * n, k // 16), device=device, generator=rng) + 0.01).to(
            torch.float8_e4m3fn
        )

    factors = torch.tensor([0.023, 0.016], device=device)
    shapes = ((2 * h, d), (d, h))
    inputs = [(operand(m), operand(n), scales(m), scales(n)) for m, n in shapes]

    def run(i):
        outputs = [
            _product(*args, factors, [], "plain_norm" if i else "plain", 4, k128, e)[0]
            for args in inputs
        ]
        if not i:
            return outputs, torch.linalg.vector_norm(
                torch.stack(torch._foreach_norm(outputs, 2, dtype=torch.float32))
            )
        grads, partials = zip(
            *(
                _split_gradient(t, e * m, n)
                for t, (m, n) in zip(outputs, shapes, strict=True)
            ),
            strict=True,
        )
        return grads, torch.cat(partials).sum().sqrt()

    graphs = []
    times = {}
    for i in (0, 1):
        if i and time.monotonic() >= deadline:
            return times, [], {}
        grads, norm = run(i)
        if not i:
            reference, target = grads, norm
        elif (
            not all(torch.equal(a, b) for a, b in zip(grads, reference, strict=True))
            or not torch.isfinite(norm)
            or not torch.isclose(norm, target, atol=0, rtol=1e-6)
        ):
            return times, [1], {}
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run(i)
        graphs.append(graph)
        times[i] = _measure(graph.replay, 5)
    samples = {0: [], 1: []}
    if times[1] < times[0]:
        for i in (0, 1, 1, 0, 1, 0, 0, 1):
            samples[i].append(_measure(graphs[i].replay, 3))
        return times, [], {i: statistics.median(v) for i, v in samples.items()}
    return times, [], {}
