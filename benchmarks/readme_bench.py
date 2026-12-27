"""Reproduce the RTX 5090 layer tables. Use one visible GPU per process."""

import argparse
import gc
import json
import os
import statistics
import subprocess
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn.functional as F

import rtx

CASES = {
    "out": ("linear", 4096, 1024, 1024),
    "qkv": ("linear", 8192, 1024, 3072),
    "wide": ("linear", 16384, 2048, 2048),
    "down": ("linear", 8192, 4096, 1536),
    "mlp768": ("mlp", 4096, 768, 2048),
    "mlp1024": ("mlp", 8192, 1024, 2816),
    "mlp1536": ("mlp", 16384, 1536, 4096),
    "e32": ("moe", 4096, 512, 128, 32, 4, 512),
    "e60": ("moe", 30720, 768, 256, 60, 4, 768),
    "e100": ("moe", 25600, 1024, 256, 100, 4, 1024),
}
DT = torch.bfloat16


def policy(kind):
    if kind == "linear":
        return rtx.AutotunePolicy.preset(
            "thorough", forward_measurement_mode="cuda_graph", backward_measurement_mode="cuda_graph"
        )
    return rtx.AutotunePolicy.preset(
        "thorough", allow_saved_moe=kind == "moe", max_extra_saved_bytes=(256 << 20) if kind == "moe" else 0
    )


def layer(case, fmt, cache, *, shared_mode="outer_capture"):
    kind, _t, d, h, *rest = CASES[case]
    opts = {
        "device": "cuda",
        "autotune": "balanced",
        "tuning_policy": policy(kind),
        "autotune_cache_dir": str(cache),
    }
    if kind == "moe":
        opts["shared_measurement_mode"] = shared_mode
        experts, k, shared = rest
        return rtx.BalancedMoE(d, experts, h, top_k=k, shared_hidden_features=shared, backend=fmt, **opts)
    cls = {
        ("linear", "mxfp8"): rtx.MXFP8Linear,
        ("linear", "nvfp4"): rtx.NVFP4Linear,
        ("mlp", "mxfp8"): rtx.MXFP8MLP,
        ("mlp", "nvfp4"): rtx.NVFP4MLP,
    }
    return cls[kind, fmt](d, h, **opts)


def inputs(case, fmt, cache, *, shared_mode="outer_capture"):
    kind, t, d, h, *_ = CASES[case]
    torch.manual_seed(3901)
    m = layer(case, fmt, cache, shared_mode=shared_mode)
    if kind == "moe":
        # Avoid the tied zero-initialized router on a fresh model.
        with torch.no_grad():
            m.router.projection_weight.normal_(std=d**-0.5)
    torch.manual_seed(3125)
    x = torch.randn(t, d, device="cuda", dtype=DT, requires_grad=True)
    grad = torch.randn(t, h if kind == "linear" else d, device="cuda", dtype=DT)
    return m, x, grad


def tune(case, fmt, cache, *, shared_mode="outer_capture"):
    # Avoid exhausting Dynamo guards when multiple shapes use internal compiled helpers.
    torch._dynamo.reset()
    m, x, dy = inputs(case, fmt, cache, shared_mode=shared_mode)
    if CASES[case][0] == "moe" and fmt == "nvfp4":
        m.autotune_experts_(x, phase="train")
    for phase in ("train", "inference"):
        start = time.monotonic()
        if phase == "train":
            y = m(x)
            torch.autograd.grad(y, (x, *m.parameters()), dy)
        else:
            m.eval()
            with torch.no_grad():
                frozen = m.to_quantized_weight() if CASES[case][0] == "linear" else m
                y = frozen(x)
        torch.cuda.synchronize()
        elapsed = time.monotonic() - start
        if not y.isfinite().all():
            raise ValueError("nonfinite output")
        print(case, fmt, phase, round(elapsed, 2), "s", flush=True)
        with (cache.parent / "setup.jsonl").open("a") as f:
            print(json.dumps({"case": case, "fmt": fmt, "phase": phase, "seconds": elapsed}), file=f)


# Packed THD inputs for both training and inference. Keep the offsets on device.
ATTENTION = {
    "short": ([512] * 4, 8, 8, 64, False),
    "encoder": ([2048] * 4, 8, 8, 64, False),
    "long": ([4096] * 2, 8, 8, 64, False),
    "images": ([201, 401, 581, 1029, 1605, 2309, 789, 1301] * 2, 8, 8, 64, False),
    "vision128": ([241, 531, 1031, 1997] * 2, 8, 8, 128, False),
    "causal": ([2048] * 4, 8, 8, 64, True),
    "gqa64": ([129, 577, 1237, 2149] * 4, 8, 2, 64, True),
    "gqa128": ([2048] * 4, 8, 2, 128, True),
}


def attention(case, cache):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.attention.varlen import varlen_attn

    from rtx._attention_inference import _CUTE_INFERENCE_TILE, prefer_cute
    from rtx.autotune import tune_flash_attention, tune_mxfp8_flash_attention

    lengths, h, hk, d, causal = ATTENTION[case]
    torch.manual_seed(3125)
    q, k, v = (
        torch.randn(sum(lengths), n, d, device="cuda", dtype=DT, requires_grad=True) for n in (h, hk, hk)
    )
    dy = torch.randn_like(q)
    cu = torch.tensor([0, *lengths], dtype=torch.int32, device="cuda").cumsum(0, dtype=torch.int32)
    common = {"cu_seqlens_q": cu, "max_seqlen_q": max(lengths), "causal": causal}
    tune_opts = {
        "tuning_policy": rtx.AutotunePolicy.preset("extensive"),
        "workload_samples": [lengths],
        "autotune_cache_dir": cache,
    }
    t = time.monotonic()
    train_plan = tune_mxfp8_flash_attention(q, k, v, **common, **tune_opts)
    train_s = time.monotonic() - t
    print("training plan", case, train_plan, train_s, flush=True)
    infer = dict(common, cu_seqlens_k=cu, max_seqlen_k=max(lengths), inference_precision="mxfp8")
    t = time.monotonic()
    with torch.no_grad():
        infer_plan = tune_flash_attention(q, k, v, **infer, **tune_opts)
    cute = infer_plan.tile == _CUTE_INFERENCE_TILE or (
        infer_plan.tile == 0 and prefer_cute(d, causal, d**-0.5)
    )
    info = {
        "training": repr(train_plan),
        "inference": repr(infer_plan),
        "inference_backend": "CuTe" if cute else "Triton",
        "training_seconds": train_s,
        "inference_seconds": time.monotonic() - t,
    }

    def baseline():
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            return varlen_attn(
                q,
                k,
                v,
                cu,
                cu,
                max(lengths),
                max(lengths),
                window_size=(-1, 0 if causal else -1),
                enable_gqa=h != hk,
            )

    def train():
        return rtx.mxfp8_flash_attention(q, k, v, **common, plan=train_plan)

    def predict():
        return rtx.flash_attention(q, k, v, **infer, plan=infer_plan)

    return (baseline, baseline, (q, k, v)), (train, predict, (q, k, v)), dy, info


def dense_reference(x, module, kind, fmt):
    if kind == "linear":
        return F.linear(x, module.weight)
    g, u = F.linear(x, module.gate_up_weight).chunk(2, dim=-1)
    if fmt == "nvfp4":
        g, u = g.float(), u.float()
        hidden = (4 * torch.tanh(g / 4) * torch.sigmoid(g)) * (25 * torch.tanh(u / 25))
    else:
        hidden = F.silu(g) * u
    return F.linear(hidden.bfloat16(), module.down_weight)


def check_routes(left, right):
    """Parallel routing may assign different physical slots to identical token/expert pairs."""

    def canonical(route):
        ids, weights, inverse = route
        tokens = torch.arange(inverse.size(0), device=ids.device)[:, None].expand_as(inverse)
        if not torch.equal(ids.flatten()[inverse], tokens):
            raise ValueError("Inconsistent router inverse")
        experts, order = (inverse // ids.shape[1]).sort(dim=1)
        return experts, weights.flatten()[inverse].gather(1, order)

    a, wa = canonical(left)
    b, wb = canonical(right)
    if not torch.equal(a, b):
        raise ValueError(f"Different expert assignments for {int((a != b).any(dim=1).sum())} tokens")
    torch.testing.assert_close(wa, wb, rtol=1e-5, atol=1e-6)


def layers(case, fmt, cache, dynamic=False, *, shared_mode="outer_capture"):
    kind = CASES[case][0]
    m, x, dy = inputs(case, fmt, cache, shared_mode=shared_mode)
    info = {}
    if kind == "moe":
        info["shared_measurement_mode"] = shared_mode
        control = layer(case, "bf16", cache, shared_mode=shared_mode)
        control.load_state_dict(m.state_dict())
        with torch.no_grad():
            route, ref = m.router(x), control.router(x)
            check_routes(route, ref)
        if fmt == "nvfp4":
            from dataclasses import asdict

            info["expert_plan"] = asdict(m.autotune_experts_(x, phase="train"))
        ref_leaves = (x, *control.parameters())
        assert list(dict(control.named_parameters())) == list(dict(m.named_parameters()))
        reference = control
    else:
        ref_leaves = (x, *m.parameters())

        def reference(z):
            return dense_reference(z, m, kind, fmt)

    # Use a compiled BF16 control with cuBLAS eligible alongside Inductor
    # candidates. Capture explicitly to expose separate forward/backward graphs.
    ref = torch.compile(reference, fullgraph=True, dynamic=False, mode="max-autotune-no-cudagraphs")
    with torch.no_grad():
        frozen = m.to_quantized_weight() if kind == "linear" and not dynamic else m
    train = torch.compile(m, fullgraph=True, dynamic=False)
    predict = torch.compile(frozen, fullgraph=True, dynamic=False)
    a = (lambda: ref(x), lambda: ref(x), ref_leaves)
    b = (lambda: train(x), lambda: predict(x), (x, *m.parameters()))
    return a, b, dy, info


def capture(ops, dy):
    train, infer, leaves = ops
    start = time.monotonic()

    def step():
        y = train()
        return y.detach(), *torch.autograd.grad(y, leaves, dy)

    @torch.no_grad()
    def predict():
        return infer()

    for _ in range(4):
        step()
        predict()
    torch.cuda.synchronize()
    graphs = {phase: torch.cuda.CUDAGraph() for phase in ("forward", "backward", "joint", "inference")}

    @contextmanager
    def record(phase):
        # Avoid resource finalizers synchronizing the routing stream while
        # appending conditional graph nodes. Restore GC before timing.
        enabled = gc.isenabled()
        gc.collect()
        gc.disable()
        try:
            with torch.cuda.graph(
                graphs[phase], stream=torch.cuda.current_stream(), capture_error_mode="thread_local"
            ):
                yield
        finally:
            if enabled:
                gc.enable()

    # Independent private pools keep the forward's saved buffers alive.
    with record("forward"):
        y = train()
    with record("backward"):
        grads = torch.autograd.grad(y, leaves, dy)
    with record("joint"):
        joint = step()
    with record("inference"):
        pred = predict()
    for graph in graphs.values():
        graph.replay()
    torch.cuda.synchronize()
    values = (y.detach(), *grads, pred)
    replay_errors = errors(joint, values[:-1])
    if max(replay_errors) > 0.01:
        raise ValueError(f"split and joint replays disagree: {replay_errors}")
    return (
        graphs,
        values,
        joint,
        {"setup_seconds": time.monotonic() - start, "replay_relative_l2": replay_errors},
    )


def errors(ref, actual):
    results = []
    for a, b in zip(ref, actual, strict=True):
        assert a.shape == b.shape and a.dtype == b.dtype
        results.append((a.float() - b.float()).norm() / a.float().norm().clamp_min(1.0e-8))
    result = torch.stack(results)
    if not result.isfinite().all():
        raise ValueError("nonfinite result")
    return result.tolist()


def observe():
    index = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    keys = "uuid,power.draw,clocks.sm,memory.free,temperature.gpu,driver_version"
    line = subprocess.check_output(
        ["nvidia-smi", "-i", index, "--query-gpu=" + keys, "--format=csv,noheader,nounits"], text=True
    )
    return dict(zip(keys.split(","), line.strip().split(", "), strict=True))


def compare(a, b, metadata):
    try:
        from paired_bench import measure
    except ModuleNotFoundError:
        from .profile_transformer_stack import paired as measure

    # Collect three additional intervals in the same order as the joint
    # measurement. Insert a fresh forward before *every* backward.
    arms = {"A": a, "B": b}
    samples = {"A": [], "B": []}
    spans = ("forward", "backward", "inference")
    events = {
        p: (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for p in spans
    }
    count = 6

    def prepare(arm):
        g = arms[arm]
        for p, (start, end) in events.items():
            if p == "backward":
                g["forward"].replay()
            start.record()
            for _ in range(1 if p == "backward" else count):
                g[p].replay()
            end.record()
        end.synchronize()
        samples[arm].append(
            {p: t.elapsed_time(u) / (1 if p == "backward" else count) for p, (t, u) in events.items()}
        )

    def joint(arm):
        for _ in range(count):
            arms[arm]["joint"].replay()

    record = measure(lambda: joint("A"), lambda: joint("B"), metadata=metadata, prepare=prepare)
    records = []
    for i, g in enumerate(record["groups"]):
        group = {"order": g["order"]}
        for arm in arms:
            data = samples[arm][-16:][4 * i : 4 * i + 4]
            group[arm] = [
                dict(row, joint=elapsed / count) for row, elapsed in zip(data, g[arm], strict=True)
            ]
        records.append(group)
    return {
        "groups_ms": records,
        "joint_repeats": count,
        "gap": record["gap_s"],
        "warmup": record["warmup"],
    }


def summarize(records):
    result = {}
    for phase in ("forward", "backward", "joint", "inference"):

        def median(g, arm, phase=phase):
            return statistics.median(s[phase] for s in g[arm])

        ratios = [median(group, "A") / median(group, "B") for group in records]
        times = {arm: [s[phase] for group in records for s in group[arm]] for arm in ("A", "B")}
        result[phase] = {
            "speedup": 1 / statistics.median(1 / r for r in ratios),
            "groups": ratios,
            "median_ms": {k: statistics.median(v) for k, v in times.items()},
        }
    return result


def run(case, fmt, opts):
    torch._dynamo.reset()
    root = opts.out
    cache = root / "cache"
    args = ATTENTION[case] if case in ATTENTION else CASES[case]
    output = root / "dynamic" if opts.dynamic else root
    output.mkdir(exist_ok=True)
    destination = output / f"{case}-{fmt}.json"
    if destination.exists():
        if args[0] == "moe":
            saved = json.loads(destination.read_text())
            mode = saved["plans"].get("shared_measurement_mode", "selected_direct")
            if mode != opts.shared_mode:
                raise ValueError(
                    f"{destination} used {mode}. Choose a separate output directory for {opts.shared_mode}."
                )
        print("Already measured", destination)
        return
    row = {
        "case": case,
        "fmt": fmt,
        "shape": args,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "gpu": observe(),
    }
    if case in ATTENTION:
        a, b, dy, plans = attention(case, cache)
    else:
        a, b, dy, plans = layers(case, fmt, cache, opts.dynamic, shared_mode=opts.shared_mode)
        if CASES[case][0] == "linear":
            plans["inference_weight"] = "dynamic" if opts.dynamic else "prepacked"
    row["plans"] = plans
    ac, av, _aj, row["control"] = capture(a, dy)
    bc, bv, _bj, row["candidate"] = capture(b, dy)
    row["relative_l2"] = errors(av, bv)
    print(
        "relative L2 (output, max grad, inference)",
        row["relative_l2"][0],
        max(row["relative_l2"][1:-1]),
        row["relative_l2"][-1],
        flush=True,
    )
    row["before"] = observe()
    row.update(compare(ac, bc, {"case": case, "fmt": fmt}))
    row["after"] = observe()
    row["summary"] = summarize(row["groups_ms"])
    destination.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
    print("RESULT", case, fmt, {k: round(v["speedup"], 3) for k, v in row["summary"].items()}, flush=True)


@torch.no_grad()
def profile_linear(case, fmt, cache):
    """Separate diagnostic pass. Do not use profiler results as paired timings."""
    from torch.profiler import ProfilerActivity, profile

    m, x, _dy = inputs(case, fmt, cache)
    for mode in ("dynamic", "packed"):
        layer = m.to_quantized_weight() if mode == "packed" else m
        f = torch.compile(layer, fullgraph=True, dynamic=False)
        for _ in range(5):
            f(x)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            y = f(x)
        for _ in range(10):
            g.replay()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(8):
                g.replay()
            torch.cuda.synchronize()
        print(case, fmt, mode, "norm", y.float().norm().item())
        for k in prof.key_averages():
            if k.self_device_time_total:
                print(k.key[:102], k.count, round(k.self_device_time_total / 8, 3), "us/replay")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cases", nargs="+", choices=(*CASES, *ATTENTION), required=True)
    p.add_argument("--tune", action="store_true")
    p.add_argument(
        "--shared-mode",
        choices=["outer_capture", "selected_direct"],
        default="outer_capture",
        help="Match shared MoE tuning to the timed graph, or reproduce the direct-submit control",
    )
    p.add_argument("--formats", nargs="+", choices=["mxfp8", "nvfp4"], default=["mxfp8", "nvfp4"])
    p.add_argument(
        "--dynamic", action="store_true", help="Also measure linear inference with dynamic BF16 weights"
    )
    p.add_argument(
        "--profile-linear", action="store_true", help="Inspect packed and dynamic linear CUDA kernels"
    )
    opts = p.parse_args()
    if opts.profile_linear and (
        opts.tune or opts.dynamic or any(c not in CASES or CASES[c][0] != "linear" for c in opts.cases)
    ):
        p.error("Use --profile-linear by itself with linear shapes")
    if opts.tune and any(c in ATTENTION for c in opts.cases):
        p.error("Attention tunes during measurement. Omit --tune.")
    if opts.dynamic and (opts.tune or any(c not in CASES or CASES[c][0] != "linear" for c in opts.cases)):
        p.error("--dynamic is for linear measurements only")
    opts.out.mkdir(exist_ok=True, parents=True)
    failed = []
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for case in opts.cases:
            for fmt in ["mxfp8"] if case in ATTENTION else opts.formats:
                print(time.ctime(), case, fmt, flush=True)
                try:
                    if opts.profile_linear:
                        profile_linear(case, fmt, opts.out / "cache")
                    elif opts.tune:
                        tune(case, fmt, opts.out / "cache", shared_mode=opts.shared_mode)
                    else:
                        run(case, fmt, opts)
                except Exception:  # noqa: BLE001 - collect failures across independent shapes
                    traceback.print_exc()
                    failed.append((case, fmt))
                gc.collect()
                torch.cuda.empty_cache()
    if failed:
        raise SystemExit(f"Failed cases: {failed}")


if __name__ == "__main__":
    main()
