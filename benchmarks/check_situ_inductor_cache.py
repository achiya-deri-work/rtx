"""Check two outstanding E32 forwards, a skipped backward and cold/warm graph reuse."""

import argparse
import json
from pathlib import Path

import torch
from torch._dynamo.utils import counters

from rtx.experimental_situ_inductor import E32SiTUBackward, e32_schedule
from rtx.experimental_situ_step import published_situ_experts

from .compare_situ_experts import sample
from .compare_situ_publish import summaries


def run(tokens, reload):
    args, ids, inv, dy = sample(32, tokens // 8, 4, 512, 128)
    peaks = summaries(args[1:3])
    plan = e32_schedule(tokens)

    def layer(x, g, w, v, ids, inv, peaks):
        return published_situ_experts(
            x,
            g,
            w,
            (ids, v, inv),
            peaks,
            schedule=plan,
            early_quarters=0,
            peak_warps=16,
        )

    def build(backend):
        torch.compiler.reset()
        return torch.compile(
            layer,
            fullgraph=True,
            dynamic=False,
            options={
                "post_grad_custom_pre_pass": backend,
                "triton.cudagraphs": False,
                "fx_graph_cache": True,
            },
        )

    def step(fn):
        y = fn(*args, ids, inv, peaks)
        return y.detach(), *torch.autograd.grad(y, args, dy)

    def outstanding(fn):
        torch.cuda.manual_seed(719)
        fn(*args, ids, inv, peaks)
        another = (args[0].detach().neg().requires_grad_(), *args[1:])
        first = fn(*args, ids, inv, peaks)
        second = fn(*another, ids, inv, peaks)
        grad2 = torch.autograd.grad(second, another, dy)
        grad1 = torch.autograd.grad(first, args, dy)
        return (
            first.detach(),
            second.detach(),
            *grad1,
            *grad2,
            torch.cuda.get_rng_state(),
        )

    def equal(left, right):
        for a, b in zip(left, right, strict=True):
            assert torch.equal(
                a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
            )

    generic = build(None)
    reference = outstanding(generic)
    counters.clear()
    rewrite = E32SiTUBackward()
    selected = build(rewrite)
    equal(reference, outstanding(selected))
    stats = dict(counters["inductor"])
    print("rewrite", rewrite.counts, "stats", stats, flush=True)
    if reload:
        assert not rewrite.counts and stats.get("fxgraph_cache_hit", 0) >= 2
    else:
        assert rewrite.counts["gate"] == rewrite.counts["down"] == 1
    for _ in range(3):
        step(selected)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        captured = step(selected)
    for seed in (732, 733):
        torch.cuda.manual_seed(seed)
        with torch.no_grad():
            dy.normal_()
            args[0].normal_()
        initial = torch.cuda.get_rng_state()
        expected = step(selected)
        final = torch.cuda.get_rng_state()
        torch.cuda.set_rng_state(initial)
        graph.replay()
        assert torch.equal(final, torch.cuda.get_rng_state())
        equal(expected, captured)
    return {
        "tokens": tokens,
        "reload": reload,
        "counts": dict(rewrite.counts),
        "cache_hits": stats.get("fxgraph_cache_hit", 0),
        "torch": str(torch.__version__),
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "seeds": [732, 733],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--tokens", type=int, choices=(4096, 8192), default=8192)
    p.add_argument("--reload", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    with torch.cuda.stream(torch.cuda.Stream()):
        a.out.write_text(
            json.dumps(run(a.tokens, a.reload), indent=2, allow_nan=False) + "\n"
        )
