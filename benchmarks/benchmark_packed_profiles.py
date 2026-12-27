"""Calibrate segmented transport and rotary CuTe training on fixed-budget packs."""

import argparse
import json
import time
from pathlib import Path

import torch

import rtx
from rtx.autotune._cute_panels import tune


def lengths():
    return [
        [512] * 100,
        [0, 1024, 63, 961, 196, 828, 256, 768, 577, 447] * 5
        + [384, 640, 1, 1023, 511, 513, 0, 1024, 95, 929] * 5,
        [196, 256, 576, 1020] * 25,
        [0, 0, 1024, 1024] * 25,
    ]


def calibrate(root, reverse=False, trials=6, stress=False):
    torch.manual_seed(137)
    profiles = lengths()
    if reverse:
        profiles = [row[::-1] for row in profiles]
    t = sum(profiles[0])
    cu = torch.tensor([0, *profiles[0]], device="cuda").cumsum(0, dtype=torch.int32)
    policy = rtx.AutotunePolicy(max_trials=trials, max_seconds=100, calls_per_sample=2)
    router = rtx.BalancedRouter(
        1024,
        100,
        top_k=4,
        device="cuda",
        routing_scope="sequence_sinkhorn_pooled",
        affinity_precision="bf16_fp32",
        affinity_layout="row_broadcast",
        autotune="off",
    )
    with torch.no_grad():
        router.projection_weight.normal_(std=0.05)
    x = torch.randn(t, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    before = time.monotonic()
    if reverse:
        router.autotune = "cache"
    plan = router.autotune_(
        x,
        cu_seqlens=cu,
        workload_samples=profiles,
        tuning_policy=policy,
        output_dir=root,
    )
    elapsed = time.monotonic() - before
    print("transport", plan.forward, plan.backward, elapsed, flush=True)
    q, k, v = torch.randn(t, 48, 64, device="cuda", dtype=torch.bfloat16).chunk(
        3, dim=1
    )
    angles = torch.randn(t, 32, device="cuda")
    tables = (
        torch.ones(2, 1, 64, device="cuda"),
        torch.zeros(16, 1, 1, device="cuda"),
        angles.sin(),
        angles.cos(),
    )
    start = time.monotonic()
    attention = tune(
        q,
        k,
        v,
        cu,
        1024,
        tables=tables,
        workload_samples=profiles,
        tuning_policy=policy,
        autotune_cache_dir=root,
        cache_only=reverse,
        eps=1e-5,
    )
    result = {
        "attention": list(attention),
        "transport": [
            [c.threads, c.column_groups] for c in (plan.forward, plan.backward)
        ],
        "transport_s": elapsed,
        "attention_s": time.monotonic() - start,
        "reverse": reverse,
    }
    if stress:
        from rtx.autotune.attention_plans import _capture
        from rtx.autotune.mxfp8_attention import compare

        def step(tuned):
            key = (x.device.index, t, len(cu) - 1, True)
            router._pooled_plans[key] = plan if tuned else router.config
            ids, w, inv = router(x, cu_seqlens=cu)
            return (
                ids,
                w,
                inv,
                *torch.autograd.grad(w, (x, *router.parameters()), w.detach()),
            )

        a, ref = _capture(step, False, 3)
        b, actual = _capture(step, True, 3)
        result["stress"] = []
        for row in [*profiles, sorted(profiles[-1]), [32, 448, 576, 992] * 25]:
            cu.copy_(
                torch.tensor([0, *row], device="cuda").cumsum(0, dtype=torch.int32)
            )
            a.replay()
            b.replay()
            for values in (ref, actual):
                _ids, w, inv, *grads = values
                assert all(bool(g.isfinite().all()) for g in [w, *grads])
                torch.testing.assert_close(
                    w.flatten()[inv].sum(-1), torch.ones(t, device="cuda")
                )
                assert inv.unique().numel() == 4 * t
            result["stress"].append(
                {"lengths": row, "timing": compare(a, b, repeats=4, gap=0.0)}
            )
    print("RESULT", json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--stress", action="store_true")
    args = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        calibrate(args.root, args.reverse, stress=args.stress)
