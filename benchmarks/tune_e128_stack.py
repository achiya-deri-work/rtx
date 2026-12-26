"""Tune the fused branches used by the 331M bidirectional encoder on SM120."""

import argparse
import json
import time
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch

import rtx
from rtx.autotune.core import DiscreteKernelAdapter, KernelContext, stable_id
from rtx.autotune.first_hit import FirstHitPolicy, tune_first_hit
from rtx.autotune.legacy import DeviceFingerprint
from rtx.autotune.measurement import capture_graph, measure_graph_batches
from rtx.autotune.outcomes import TrialOutcome, raise_if_fatal_device_context_error
from rtx.autotune.preparation_runtime import _warm_measurement_graph
from rtx.autotune.store import JsonlTuningStore
from rtx.experimental_e128 import E128Router
from rtx.experimental_eden_layers import EdenProjection

from .check_deep_e128_restart import job, state
from .compare_situ_mx import mx_experts
from .situ_h128_rotary import DirectPair
from .situ_rotary_panels import MXPair
from .tail_thorough import gradient, raster


class Packed(state.Bank):
    def route(self, z):
        return self.router(z)


class MX(job.job.Bank):
    def route(self, z):
        return self.router(z)


def build(a, key):
    with patch.object(job.job, "Bank", Packed if key == "publish" else MX):
        model = job.job.build(a, key)
    params = list(map(id, model.parameters()))
    for layer in model.layers:
        bank = layer.mlp
        bank.router = E128Router.from_router(bank.router)
        if bank.publish:
            att = layer.self_attn
            att.out_proj = EdenProjection(att.out_proj.weight, gradient_policy="direct")
    assert params == list(map(id, model.parameters()))
    return model


def inputs():
    return torch.randn(
        64,
        512,
        768,
        device="cuda",
        dtype=torch.bfloat16,
        generator=torch.Generator("cuda").manual_seed(776),
    )


def bind_out(att, x, root):
    policy = rtx.AutotunePolicy.preset("thorough", max_trials=32, max_seconds=180)
    att.out_proj.autotune_(x, tuning_policy=policy, output_dir=root / "nv_out")
    return att.out_proj.tuning_result(x)


def options(layer, role):
    nv = layer.mlp.publish
    att = layer.self_attn
    if role == "qkv_f":
        tiles = ("k256_full_n", "k256", "plain") if nv else ("n1", "n2", "n4")
        return [
            {"rows": r, "tile": t}
            for r, t in product(
                (16384, 8192, 32768, 4096) if nv else (16384, 8192), tiles
            )
        ]
    if role == "out_f":
        g = att.out_proj.f.gemm
        return [
            {"tile": s}
            for s in dict.fromkeys(
                [g.raster + str(g.grid_swizzle), "n2", "n1", "n4", "m2", "m4"]
            )
        ]
    if role in ("qkv_b", "out_b"):
        if nv:
            return [
                {"dx": d, "dw": w, "order": o}
                for d, w, o in product(
                    ("k256", "plain"),
                    ("plain", "64x128", "64x64"),
                    ("dw_first", "dx_first"),
                )
            ]
        cfg = (att.qkv_proj if role == "qkv_b" else att.out_proj).b

        def name(side):
            return side.gemm.raster + str(side.gemm.grid_swizzle)

        base = {"dx": name(cfg.dx), "dw": name(cfg.dw), "order": cfg.stream_schedule}
        return [base] + [
            {"dx": d, "dw": w, "order": o}
            for d, w, o in product(
                ("n2", "n1", "m2"), ("n2", "n1", "m2"), ("dual_stream", "single")
            )
            if (d, w, o) != tuple(base.values())
        ]
    assert role == "experts"
    if nv:
        return [
            {"down_dw_tile": d, "gu_dw_tile": g, "dy_tile": y}
            for d, g, y in product(
                ("64x64", "64x128", ""),
                ("64x128", "64x64"),
                ("64x64x128_stripe64", "64x64x256"),
            )
        ]
    return [
        {"tile": t, "variant": v}
        for t, v in product(("128x64", "64x64", "128x128"), (2, 1, 0))
    ]


def apply(layer, role, p):
    att, bank = layer.self_attn, layer.mlp
    if role == "experts":
        if bank.publish:
            bank.shared_schedule = replace(
                bank.shared_schedule,
                down_dw_tile=p["down_dw_tile"],
                gu_dw_tile=p["gu_dw_tile"],
            )
            bank.plan = replace(bank.plan, dy_tile=p["dy_tile"])
        else:
            bank.shared_gate_tile = p["tile"]
            bank.cfg = mx_experts(p["variant"], bank.capacity)
        return
    proj = att.qkv_proj if role.startswith("qkv") else att.out_proj
    if role == "qkv_f":
        panel = (p["rows"], p["tile"])
        if bank.publish:
            proj.plan = (panel, *proj.plan[1:])
        else:
            att.rotary_panel = panel
    elif role == "out_f":
        proj.f = replace(proj.f, gemm=raster(proj.f.gemm, p["tile"]))
    elif bank.publish:
        proj.plan = (proj.plan[0], p["dx"], p["dw"], p["order"])
    else:
        proj.b = replace(gradient(proj.b, p), stream_schedule=p["order"])


def search(layer, role, x, folder):
    bank, att = layer.mlp, layer.self_attn
    nv = bank.publish
    name = ("nv_" if nv else "mx_") + role
    candidates = options(layer, role)
    ctx = KernelContext(
        "e128_stack",
        1,
        {
            "role": name,
            "workload": E128Router._policy,
            "shape": [64, 512, 768, 512, 128],
            "schedules": candidates,
            "execution": "eager_graph",
            "inputs": "shared_codes" if nv else "mx_saved",
        },
        device=DeviceFingerprint.current().as_dict(),
    )
    if role.startswith("qkv"):
        c, s = att.rope.values(512)
        qkv = att.qkv_proj
        norm = (
            torch.stack((att.qk_norm.q_weight, att.qk_norm.k_weight))
            .detach()
            .requires_grad_()
        )
        args = (x, qkv.weight, norm)

        def call():
            a = (x.flatten(0, 1), qkv.weight, norm, c, s)
            if nv:
                return DirectPair.apply(*a, (*qkv.plan, att.qk_tiles))
            return MXPair.apply(*a, att.rotary_panel, qkv.b)

        dy = tuple(torch.randn_like(x).view(64, 512, 12, 64) for _ in range(3))
    else:
        mod = bank if role == "experts" else att.out_proj
        args = (x, *mod.parameters())

        def call():
            return (mod(x),)

        dy = (torch.randn_like(x),)

    def backward(y):
        return torch.autograd.grad(y, args, dy, retain_graph=True)

    def check():
        torch.cuda.set_rng_state(rng)
        y = call()
        dx = backward(y)
        return (*[t.detach() for t in y], *dx, torch.cuda.get_rng_state())

    rng = torch.cuda.get_rng_state()
    expected = None

    def evaluate(p):
        nonlocal expected
        started = time.monotonic()
        try:
            if expected is None:
                expected = check()
                assert all(torch.isfinite(t).all() for t in expected)
            apply(layer, role, p)
            actual = check()
            for i, (t, ref) in enumerate(zip(actual, expected, strict=True)):
                if not torch.equal(t, ref):
                    return TrialOutcome(
                        "correctness_error", error=f"Changed output/gradient/RNG {i}"
                    )
            graph = torch.cuda.CUDAGraph()
            if role.endswith("_b"):
                saved = call()
            with capture_graph(graph, torch.cuda.current_stream()):
                if role.endswith("_b"):
                    outputs = backward(saved)
                else:
                    y = call()
                    outputs = backward(y) if role == "experts" else y
            compile_ms = (time.monotonic() - started) * 1000
            _warm_measurement_graph(graph)
            times, meta = measure_graph_batches(
                graph, samples=7, calls_per_sample=4, device=x.device
            )
            if not all(torch.isfinite(t).all() for t in outputs):
                return TrialOutcome("correctness_error", error="Nonfinite replay")
            return TrialOutcome(
                "ok",
                median_ms=median(times),
                timings_ms=times,
                compile_ms=compile_ms,
                metadata=meta,
            )
        except Exception as exc:  # noqa: BLE001 - log a rejected schedule, propagate device faults
            raise_if_fatal_device_context_error(exc)
            return TrialOutcome("runtime_error", error=str(exc)[:500])

    adapter = DiscreteKernelAdapter(
        context=ctx,
        initial_config=candidates[0],
        axes={k: tuple(dict.fromkeys(p[k] for p in candidates)) for k in candidates[0]},
        config_id_fn=stable_id,
        serialize_fn=dict,
        deserialize_fn=dict,
        update_fn=lambda p, k, v: p | {k: v},
        evaluator=evaluate,
        rejection_fn=lambda p: (
            None if p in candidates else ("implementation_rejected", "unknown")
        ),
    )
    result = tune_first_hit(
        adapter,
        JsonlTuningStore(folder / name),
        candidates,
        policy=FirstHitPolicy(max_trials=len(candidates), seconds=180),
        progress=None,
    )
    apply(layer, role, result.config)
    return result


def tune(opt, folder, nv):
    a = job.configure(opt, 742, 93)
    a.depth = 8
    model = build(a, "publish" if nv else "mx")
    x = inputs().requires_grad_()
    layer = model.layers[0]
    report = {}

    def record(k, r):
        report[k] = {
            "plan": asdict(r.config) if k == "out" else r.config,
            "ms": r.median_ms,
            "trials": r.evaluated_trials,
            "seconds": r.elapsed_s,
            "context": r.context_id,
            "phases": r.tuning_evidence,
        }
        print(k, report[k], flush=True)

    if nv:
        record("out", bind_out(layer.self_attn, x, folder))
        opt_state = job.packed.grouped.Update(
            model,
            opt,
            getattr(a, "schedules", None),
            group_dense_muon=a.group_dense_muon,
        )
        assert len(opt_state.writers) == 16
    for k in ["qkv_f", "qkv_b"] + ([] if nv else ["out_f", "out_b"]) + ["experts"]:
        with torch.random.fork_rng(devices=[0]):
            record(k, search(layer, k, x, folder))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    job.control.settings()
    with (
        job.packed.test.setup(job.OPTS[a.board]),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        for nv, key in [(True, "nv"), (False, "mx")]:
            path = a.folder / (key + ".json")
            if not path.exists():
                result = tune(job.OPTS[a.board], a.folder, nv)
                with path.open("x") as f:
                    json.dump(result, f, allow_nan=False)
