"""Matched SM120 training graph benchmark with FP32 AdamW masters on both sides."""

import argparse
import json
import statistics

import torch

import rtx
from rtx.autotune.effort import AutotunePolicy


def build(name, d, h, effort):
    kwargs = {
        "device": "cuda",
        "dtype": torch.bfloat16,
        "autotune": "off" if effort == "off" else "balanced",
        "tuning_policy": None if effort == "off" else AutotunePolicy.preset(effort),
    }
    if name == "attention":
        from rtx.self_attention import MXFP8Attention, MXFP8AttentionConfig

        c = MXFP8AttentionConfig(
            projection_precision="mxfp8", output_storage="mxfp8", output_backward="mxfp8"
        )
        return MXFP8Attention(d, config=c, **kwargs)
    if name == "moe-square":
        return rtx.BalancedMoE(
            d,
            32,
            128,
            top_k=4,
            shared_hidden_features=d,
            backend="nvfp4_situ_eden",
            situ_rotation_size=16,
            situ_route_gradient="hidden",
            situ_square_weights=True,
            situ_shared_rotation_size=16,
            **kwargs,
        )
    if name.startswith("moe-"):
        return rtx.BalancedMoE(d, 32, 128, top_k=4, shared_hidden_features=d, backend=name[4:], **kwargs)
    return getattr(rtx, name)(d, h if name.endswith("MLP") else d, **kwargs)


def capture(m, x, dy, packed, effort):
    if packed:
        opt = rtx.optim.AdamW(m, lr=0.0003, autotune=effort)
        masters = []
    else:
        masters = [torch.nn.Parameter(p.detach().float().clone()) for p in m.parameters()]
        opt = torch.optim.AdamW(masters, lr=0.0003, betas=(0.9, 0.95), fused=True, capturable=True)
    extra = {}
    if hasattr(m, "q_proj"):
        if x.size(0) % 512:
            raise ValueError("Use full 512-token samples")
        theta = torch.arange(x.size(0), device=x.device, dtype=torch.float32)[:, None] % 512
        theta = theta * 10000.0 ** (-torch.arange(m.head_dim // 2, device=x.device) * 2 / m.head_dim)
        extra = {
            "cu_seqlens": torch.arange(0, x.size(0) + 1, 512, device=x.device, dtype=torch.int32),
            "max_seqlen": 512,
            "sin": theta.sin(),
            "cos": theta.cos(),
        }

    def fb():
        m.zero_grad(set_to_none=False)
        x.grad = None
        m(x, **extra).backward(dy)

    def step():
        for p, w in zip(m.parameters(), masters):
            w.grad = p.grad.float()
        opt.step()
        with torch.no_grad():
            for p, w in zip(m.parameters(), masters):
                p.copy_(w)

    for _ in range(3):
        fb()
    step()
    if packed:
        opt.capture_step_()
    train = torch.cuda.CUDAGraph()
    with torch.cuda.graph(train, stream=torch.cuda.current_stream()):
        fb()
    if not packed:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            step()
        update = graph.replay
    else:
        update = step
    return (train.replay, update), (m, x, masters, opt, train, extra)


def bench(args, name):
    torch.manual_seed(1234)
    a, b = [build(name, args.width, args.hidden, args.autotune) for _ in range(2)]
    b.load_state_dict(a.state_dict())
    x = torch.randn(args.tokens, args.width, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn_like(x)
    torch.cuda.synchronize()
    with torch.cuda.stream(torch.cuda.Stream()):
        sides = [
            capture(m, x.clone().requires_grad_(), dy, i, args.autotune) for i, m in enumerate((a, b))
        ]
        events = []
        for i in [int(k) for k in "0110100110010110"] * args.repeats:
            train, step = sides[i][0]
            l, m, r = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
            l.record()
            train()
            m.record()
            step()
            r.record()
            events.append((i, l, m, r))
        torch.cuda.synchronize()
        result = {}
        for i, label in enumerate(("dynamic", "prepared")):
            obs = [
                (l.elapsed_time(m), m.elapsed_time(r), l.elapsed_time(r))
                for j, l, m, r in events[16:]
                if i == j
            ]
            result[label] = dict(
                zip(("fb_ms", "step_ms", "total_ms"), map(statistics.median, zip(*obs)))
            )
        for key in result["dynamic"]:
            result[key + "_speedup"] = result["dynamic"][key] / result["prepared"][key]
        print(
            json.dumps(
                dict(
                    case=name,
                    tokens=args.tokens,
                    width=args.width,
                    hidden=args.hidden,
                    samples=len(obs),
                    gpu=torch.cuda.get_device_name(),
                    effort=args.autotune,
                    **result,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+")
    parser.add_argument("--tokens", type=int, default=4096)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--hidden", type=int, default=1536)
    parser.add_argument("--autotune", default="off")
    parser.add_argument("--repeats", type=int, default=6)
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("Use at least two repeats")
    for name in args.cases:
        torch.cuda.synchronize()
        bench(args, name)
