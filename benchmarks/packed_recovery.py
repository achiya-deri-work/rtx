"""Interleaved full-step ablations of packed encoders, with matched inputs and seed."""

import argparse
import json
import math
import sys
import time
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import torch

from .packed_training_models import MODELS, prepare


def measure(a, b, *, metadata, gap, stage=None):
    # Both callbacks synchronize the complete update, including any host repair.
    callbacks = {"A": a, "B": b}
    for key in "AB" * 3:
        if stage:
            stage(key)
        callbacks[key]()
    groups = []
    for order in ("ABBABAAB", "BAABABBA", "BAABABBA", "ABBABAAB"):
        if groups:
            time.sleep(gap)
        sample = {"order": order, "A": [], "B": []}
        for key in order:
            if stage:
                stage(key)
            start = time.perf_counter_ns()
            callbacks[key]()
            sample[key].append((time.perf_counter_ns() - start) / 1e6)
        groups.append(sample)
    ratios = [median(g["B"]) / median(g["A"]) for g in groups]
    summary = {
        "median_ms": {k: median(t for g in groups for t in g[k]) for k in callbacks},
        "speedup_a_over_b": 1 / median(ratios),
        "latency_change_pct": 100 * (median(ratios) - 1),
        "group_b_over_a": ratios,
    }
    return {
        "metadata": metadata,
        "clock": "cpu",
        "repeats": 1,
        "warmup": 3,
        "gap": gap,
        "groups": groups,
        "summary": summary,
    }


def _move_moments(opt, device):
    """Temporarily free moment storage while the second arm compiles."""
    for p in opt.param_groups[0]["params"]:
        state = opt.state[p]
        names = ("momentum_buffer",) if "momentum_buffer" in state else ("exp_avg", "exp_avg_sq")
        for name in names:
            state[name] = state[name].to(device=device)


def _alternate_moments(first, second, *, share_masters=False):
    """Keep independent FP32 histories in one device allocation across two graphs."""
    active = "B"
    banks = []
    other = {s.name: p for p, s in second._slots.items()}
    assert len(other) == len(first._slots)
    for p, slot in first._slots.items():
        if share_masters:
            # Forward/backward graphs read only the published operands.
            # The first optimizer graph has been released. Rebind its master
            # storage before recapture, preserving the slot and hook identities.
            if first._capture is not None:
                raise RuntimeError("Release the first update graph before sharing master storage")
            src = slot.master
            dst = second._slots[other[slot.name]].master
            assert src.shape == dst.shape and src.dtype == dst.dtype == torch.float32
            assert src.is_contiguous() and dst.is_contiguous() and src.device == dst.device
            saved = src.cpu()
            src.set_(dst)
            banks.append((dst, {"A": saved, "B": torch.empty_like(saved)}))
        names = (
            ("momentum_buffer",) if "momentum_buffer" in first.state[p] else ("exp_avg", "exp_avg_sq")
        )
        for name in names:
            host = first.state[p][name]
            device = second.state[other[slot.name]][name]
            assert host.shape == device.shape and host.dtype == device.dtype == torch.float32
            assert host.device.type == "cpu" and device.is_cuda
            banks.append((device, {"A": host, "B": torch.empty_like(host)}))
            first.state[p][name] = device

    def stage(key):
        nonlocal active
        if key != active:
            for device, copies in banks:
                copies[active].copy_(device)
                device.copy_(copies[key])
            active = key
        torch.cuda.synchronize()

    return stage


def compare(args):
    arms = {}
    stats = {}
    spec = MODELS[args.model]
    _, _, hidden, experts, shared, _ = spec
    delayed = bool(experts and hidden == 128)
    stage_moments = args.model == "moe1b"
    for key, recipe in (("A", args.a), ("B", args.b)):
        flags = tuple(recipe.split("+"))
        unknown = set(flags) - {
            "mx",
            "clip",
            "base",
            "release",
            "auto",
            "joint",
            "head",
            "whole",
            "prenorm",
            "bf16",
            "staged",
            "dual",
            "native",
        }
        if (
            unknown
            or ("native" in flags and (not experts or hidden != 256))
            or ("dual" in flags and (not experts or hidden != 256 or "mx" in flags))
            or ("mx" in flags and ("bf16" in flags or "joint" in flags))
            or ("head" in flags and args.optimizer != "Muon")
            or ("staged" in flags and "bf16" not in flags)
        ):
            raise ValueError(f"Invalid recipe {recipe} for {args.optimizer}")
        cfg = SimpleNamespace(
            root=args.root,
            optimizer=args.optimizer,
            effort=args.effort,
            eager=False,
            delayed=(delayed or "dual" in flags) and "mx" not in flags,
            recovery=flags,
        )

        def setup(model, opt, flags=flags):
            for layer in model.layers:
                layer.bf16_core = "bf16" in flags
                layer.fused_pre = "prenorm" in flags
                layer.fused_rotary = "staged" not in flags
                if "mx" in flags or not delayed or not shared:
                    continue
                joint = layer.ffn._rtx_routed.joint
                joint.policy = (
                    "shared" if "joint" in flags else "auto" if "auto" in flags else "separate"
                )

        cfg.configure = setup
        arms[key] = prepare(cfg, spec, "mx" if "mx" in flags else "nv", True)
        stats[key] = arms[key][2]
        stats[key]["flags"] = flags
        stats[key]["delayed"] = cfg.delayed
        if stage_moments and key == "A":
            first_opt = arms[key][3][1]
            first_opt.release_graph_()
            _move_moments(first_opt, "cpu")
            torch.cuda.empty_cache()
    stage = None
    if stage_moments:
        torch.cuda.empty_cache()
        stage = _alternate_moments(first_opt, arms["B"][3][1], share_masters=args.optimizer == "AdamW")
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        first_opt.capture_step_()
    assert stats["A"]["parameters"] == stats["B"]["parameters"]
    for first, second in zip(arms["A"][3][3:6], arms["B"][3][3:6], strict=True):
        assert torch.equal(first, second)
    if ("native" in stats["A"]["flags"]) != ("native" in stats["B"]["flags"]):
        raise ValueError("Use the same router for both precisions")
    if not {"mx", "bf16", "prenorm"}.intersection((*stats["A"]["flags"], *stats["B"]["flags"])):
        assert abs(stats["A"]["initial"] - stats["B"]["initial"]) < (
            1.0e-4 if "whole" in args.a + args.b else 1.0e-5
        )
    record = measure(
        arms["A"][0],
        arms["B"][0],
        metadata={
            "model": args.model,
            "spec": spec,
            "optimizer": args.optimizer,
            "effort": args.effort,
            "staged_during_setup": stage_moments,
            "staged_between_samples": stage is not None,
            "staged_masters": stage is not None and args.optimizer == "AdamW",
            "a": args.a,
            "b": args.b,
            "args": sys.argv,
            "torch": str(torch.__version__),
            "gpu": str(torch.cuda.get_device_properties(0).uuid),
        },
        gap=args.gap,
        stage=stage,
    )
    record["arms"] = stats
    for key, (run, (loss, _), meta, (graph, opt, *_)) in arms.items():
        if stage:
            stage(key)
        meta["ms"] = median(x for g in record["groups"] for x in g[key])
        meta["loss"] = float(loss)
        meta["repairs"] = opt.expert_repairs if opt._delayed else None
        assert math.isfinite(meta["loss"])
        samples = []
        for _ in range(6):
            a, b, c = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
            a.record()
            graph.replay()
            b.record()
            opt.step(max_grad_norm=1.0 if "clip" in meta["flags"] else None)
            c.record()
            c.synchronize()
            samples.append((a.elapsed_time(b), b.elapsed_time(c)))
        meta["phases"] = samples
        print(
            key,
            meta["ms"],
            [median(col) for col in zip(*samples, strict=True)],
            meta["loss"],
            meta["repairs"],
        )
    print(record["summary"])
    (args.root / (args.tag + ".json")).write_text(json.dumps(record, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("tag")
    parser.add_argument("a")
    parser.add_argument("b")
    parser.add_argument("--optimizer", choices=("AdamW", "Muon"), default="Muon")
    parser.add_argument("--model", choices=tuple(MODELS), default="e128")
    parser.add_argument("--effort", default="balanced")
    parser.add_argument("--gap", type=float, default=4.0)
    args = parser.parse_args()
    args.root.mkdir(exist_ok=True, parents=True)
    torch._dynamo.config.recompile_limit = 128
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        compare(args)
