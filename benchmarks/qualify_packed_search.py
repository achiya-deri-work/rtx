"""Measure the optimizer search against independently timed held-out graph replays."""

import argparse
import gc
import json
import statistics
import time
import traceback
from pathlib import Path

import torch

import rtx

EFFORTS = ("quick", "balanced", "thorough", "extensive")


def panel():
    # Each workload gets three reuse counts without paying for redundant searches.
    for i, d in enumerate((512, 768, 1024, 1536, 2048)):
        for j, kind in enumerate(("mx", "hybrid", "direct", "qkv")):
            yield kind, 4096 << ((i + j) % 4), d, d * (3 if kind == "qkv" else 1)
    for i, d in enumerate((512, 768, 1024, 512)):
        for j, kind in enumerate(("mx_mlp", "nv_mlp")):
            yield kind, 4096 << ((i + j + 1) % 4), d, (i + 1) * d
    for i in range(8):
        e = (32, 64, 128, 128)[i % 4]
        h = 128 if i < 4 else 256
        yield (
            ("moe_mx", "moe_hybrid", "moe_nv", "moe_mx")[i % 4],
            (4096, 8192, 16384, 32768)[i % 4],
            512,
            (e, h),
        )


def build(spec):
    kind, _, d, h = spec
    kw = {"device": "cuda", "dtype": torch.bfloat16, "autotune": "off"}
    if kind.startswith("moe"):
        e, h = h
        opt = {}
        if kind == "moe_nv" and h == 128:
            opt = {
                "situ_rotation_size": 16,
                "situ_route_gradient": "hidden",
                "situ_square_weights": True,
            }
        backend = {"moe_mx": "mxfp8", "moe_nv": "nvfp4_situ_eden", "moe_hybrid": "nvfp4"}[kind]
        return rtx.BalancedMoE(
            d,
            e,
            h,
            top_k=4,
            num_shared_experts=0,
            shared_hidden_features=h,
            backend=backend,
            **kw,
            **opt,
        )
    cls = {
        "mx": rtx.MXFP8Linear,
        "hybrid": rtx.NVFP4Linear,
        "direct": rtx.MXFP8Linear,
        "qkv": rtx.MXFP8Linear,
        "mx_mlp": rtx.MXFP8MLP,
        "nv_mlp": rtx.NVFP4MLP,
    }[kind]
    return cls(d, h, **kw)


def fingerprint(opt):
    return {
        name: {
            k: v.get("phases", v["winner"])
            for k, v in {"writer": data["writer"], **data["training"]}.items()
            if v
        }
        for name, data in opt.tuning_results.items()
    }


def prepare(spec, effort, root, x, dy, rerun=False):
    torch.manual_seed(915)
    layer = build(spec)
    torch.cuda.synchronize()
    start = time.monotonic()
    opt = rtx.optim.AdamW(
        layer,
        lr=0.0,
        autotune="cache" if rerun else effort,
        weight_storage="nvfp4" if spec[0] == "direct" else "auto",
        autotune_cache_dir=root / effort,
    )
    opt.autotune_(lambda: layer(x))
    torch.cuda.synchronize()
    seconds = time.monotonic() - start
    torch.cuda.manual_seed(700)

    def fb():
        opt.zero_grad(set_to_none=True)
        x.grad = None
        y = layer(x)
        y.backward(dy)
        return y

    y = fb()
    for tensor in (y, x.grad, *(p.grad for p in layer.parameters() if p.requires_grad)):
        assert tensor is not None and tensor.isfinite().all()
    ref = y.detach().clone()
    opt.step()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        y = fb()
    graph.replay()
    opt.capture_step_()
    opt.step()
    assert torch.equal(ref, y.detach())
    record = {"seconds": seconds, "selection": fingerprint(opt), "results": opt.tuning_results}
    assert all(record["selection"].values()), record["selection"]
    # Use static nonzero gradients and LR zero so all schedules keep identical inputs.
    # The captured owned update includes packing. Routers are outside this search.
    return record, graph, opt._capture[0], (opt, layer, y), ref


def measure(spec, root, order, replay):
    kind, tokens, d, h = spec
    torch.manual_seed(26)
    x = torch.randn(tokens, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn(tokens, h if kind == "qkv" else d, device=x.device, dtype=x.dtype)
    arms = {}
    ref = None
    for effort in order:
        print("arm", spec, effort, flush=True)
        arm = prepare(spec, effort, root, x, dy, replay)
        if ref is None:
            ref = arm[-1]
        assert torch.equal(arm[-1], ref)
        arms[effort] = arm
    samples = {name: [] for name in arms}
    for _ in range(3):
        for _, g, u, *_ in arms.values():
            g.replay()
            u.replay()
    for i in range(12):
        seq = order[i % len(order) :] + order[: i % len(order)]
        if i % 2:
            seq = seq[::-1]
        for effort in seq:
            a, b, c = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
            _, g, u, *_ = arms[effort]
            a.record()
            for _ in range(3):
                g.replay()
            b.record()
            for _ in range(3):
                u.replay()
            c.record()
            samples[effort].append((a, b, c))
    torch.cuda.synchronize()
    out = {}
    for name, events in samples.items():
        times = [(a.elapsed_time(b) / 3, b.elapsed_time(c) / 3) for a, b, c in events]
        out[name] = {
            **arms[name][0],
            "times_ms": times,
            "ms": {str(k): statistics.median(k * f + u for f, u in times) for k in (1, 4, 8)},
        }
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--shard", type=int, choices=(0, 1), required=True)
    parser.add_argument("--ids", type=int, nargs="+")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--replay", action="store_true")
    modes.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    failed = []
    for i, spec in enumerate(panel()):
        if i % 2 != args.shard or (args.ids and i not in args.ids):
            continue
        prefix = "confirm" if args.confirm else "replay" if args.replay else "case"
        file = args.root / f"{prefix}{i}.json"
        if file.exists():
            continue
        order = ("balanced",) if args.replay else EFFORTS[i // 2 % 4 :] + EFFORTS[: i // 2 % 4]
        record = {
            "index": i,
            "spec": spec,
            "order": order,
            "device": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
        }
        try:
            with torch.cuda.stream(stream):
                record["arms"] = measure(spec, args.root, order, args.replay or args.confirm)
            if args.replay or args.confirm:
                base = json.loads((args.root / f"case{i}.json").read_text())["arms"]
                for effort in order:
                    assert base[effort]["selection"] == record["arms"][effort]["selection"], (
                        "changed schedule"
                    )
            file.write_text(json.dumps(record) + "\n")
            print(
                "PASS",
                i,
                {n: (round(a["seconds"], 2), round(a["ms"]["1"], 4)) for n, a in record["arms"].items()},
                flush=True,
            )
        except Exception as exc:
            failed.append(i)
            traceback.print_exc()
            (args.root / f"error_{prefix}{i}.txt").write_text(traceback.format_exc())
            if isinstance(exc, torch.AcceleratorError):
                raise
        gc.collect()
        torch.cuda.empty_cache()
    if failed:
        raise SystemExit(f"Failed cases {failed}")


if __name__ == "__main__":
    main()
