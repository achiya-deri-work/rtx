"""Matched SA and CA CUDA graph latency. Run with python -m benchmarks.bench_cross_attention."""
import argparse
import json
from tempfile import TemporaryDirectory

import torch

import rtx
from rtx._qk_mxfp8_schedule import PLANS
from .profile_transformer_stack import PACKS, error, paired, positions


def capture(layer, inputs, kw, dy):
    def run():
        y = layer(*inputs, **kw)
        if not torch.is_grad_enabled():
            return (y,)
        return (y.detach(), *torch.autograd.grad(y, (*inputs, *layer.parameters()), dy))

    layer.autotune_(*inputs, **kw)
    for _ in range(4):
        run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        results = run()
    graph.replay()
    return graph, results, PLANS[next(iter(layer._plans.values()))].name


def compare(pack, d, hk, causal, storage, cache, query_length=None):
    torch.manual_seed(7319)
    lengths = PACKS[pack]
    width = 8 * d
    options = dict(num_kv_heads=hk, causal=causal, device="cuda", autotune="balanced",
                   autotune_cache_dir=cache, config=rtx.MXFP8AttentionConfig(output_storage=storage),
                   tuning_policy=rtx.AutotunePolicy.preset("quick", max_seconds=90, calls_per_sample=2))
    if query_length is None:
        a_layer = rtx.MXFP8SelfAttention(width, **options)
        b_layer = rtx.MXFP8CrossAttention(width, **options)
        queries = lengths
        arms = ("self", "cross")
    else:
        def cross_layer(projection):
            config = rtx.MXFP8AttentionConfig(output_storage=storage, qkv_projection=projection)
            return rtx.MXFP8CrossAttention(width, **dict(options, config=config))

        a_layer, b_layer = cross_layer("separate"), cross_layer("combined")
        queries = [query_length] * len(lengths)
        arms = ("separate_kv", "combined_kv")
    b_layer.load_state_dict(a_layer.state_dict())
    x = torch.randn(sum(queries), width, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    memory = (x.detach().clone().requires_grad_() if query_length is None else
              torch.randn(sum(lengths), width, device="cuda", dtype=x.dtype, requires_grad=True))
    dy = torch.randn_like(x)
    names = ("sin", "cos", "cu_seqlens", "max_seqlen")
    kw = dict(zip(names, positions(queries, d), strict=True))
    cross = {name+"_q": value for name, value in kw.items()}
    cross.update({name+"_k": v for name, v in zip(names, positions(lengths, d), strict=True)})
    inputs = (x, memory)
    a, ref, plan_a = capture(a_layer, (x,) if query_length is None else inputs,
                             kw if query_length is None else cross, dy)
    b, out, plan_b = capture(b_layer, inputs, cross, dy)
    # Only sum the independent input gradients for comparison, outside timing.
    if torch.is_grad_enabled() and query_length is None:
        out = (out[0], out[1].float() + out[2].float(), *out[3:])
    errors = [error(u, v) for u, v in zip(out, ref, strict=True)]
    if not all(0 <= e <= .01 for e in errors):
        raise ValueError(f"unexpected relative L2 {errors}")
    meta = dict(pack=pack, d=d, hk=hk, causal=causal, storage=storage, backward=torch.is_grad_enabled(),
                gpu=torch.cuda.get_device_name(), torch=torch.__version__, relative_l2=errors,
                arms=arms, plans=[plan_a, plan_b], queries=queries, memory=lengths)
    return paired(a.replay, b.replay, meta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-storage", choices=("bf16", "mxfp8", "mxfp8_residual"), default="bf16")
    parser.add_argument("--asymmetric", action="store_true",
                        help="Compare independently tuned separate and combined KV on unequal lengths")
    args = parser.parse_args()
    with TemporaryDirectory() as cache, torch.cuda.stream(torch.cuda.Stream()):
        cases = [("images", 64, 8, False, None), ("flat", 64, 8, False, None),
                 ("text", 128, 2, True, None), ("images", 128, 8, False, None)]
        if args.asymmetric:
            cases = [("images", 64, 8, False, 300), ("text", 128, 2, True, 256)]
        for pack, d, hk, causal, query_length in cases:
            for train in (True, False):
                with torch.set_grad_enabled(train):
                    print(json.dumps(compare(pack, d, hk, causal, args.output_storage, cache, query_length)), flush=True)


if __name__ == "__main__":
    main()
