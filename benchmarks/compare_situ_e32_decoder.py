"""Check E32 schedules with live routing, six decoder blocks and a single clip."""

import argparse
import json
from contextlib import nullcontext
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import torch
from torch._inductor import config

from . import compare_situ_published_model as job
from .compare_situ_gate_pack import study
from .situ_e32_decoder_graph import DecoderPass
from .situ_e32_gemm import schedule
from .situ_h128_muon import Schedule
from .tune_situ_publish_split import case

ROOT = Path("docs/nvfp4_goal/quant_prep/e32_peaks")


def configure(args):
    idx = 0 if args.tokens == 8192 else 5
    shape, plan = case(idx)
    gpu = str(torch.cuda.get_device_properties(0).uuid)
    logs = [json.loads((ROOT / f"reload{i}.json").read_text()) for i in (0, 1)]
    (data,) = [
        d for d in logs if d["device"] == gpu and d["torch"] == str(torch.__version__)
    ]
    row = next(r for r in data["rows"] if r["index"] == idx)
    assert list(shape) == row["shape"] and asdict(plan) == row["schedule"]
    return SimpleNamespace(
        control=args.control,
        opt=args.opt,
        seed=getattr(args, "seed", 731),
        depth=args.depth,
        seq=512,
        batch=args.tokens // 512,
        steps=12 + 16 * args.repeats,
        repeats=args.repeats,
        reverse=args.reverse,
        inline_phases=not args.no_events,
        profile=False,
        wide=False,
        experts=32,
        front="paired",
        expert_record={"shape": shape, "nv": asdict(plan)},
        preparation=row["selected"],
        mx_routed=study.case(idx)[2],
        schedules=(Schedule(), Schedule()) if args.opt == "muon" else None,
    )


class DecoderArm(job.Arm):
    def update(self, batch):
        if torch.cuda.is_current_stream_capturing():
            torch.ops.rtx_study.e32_capture_init()
        return super().update(batch)


def main(args):
    from torch.utils.cpp_extension import load

    load(
        name="rtx_e32_capture",
        sources=[str(Path(__file__).with_name("situ_e32_capture.cpp"))],
        with_cuda=True,
        is_python_module=False,
    )
    job.settings()
    a = configure(args)
    if getattr(args, "cached_router", False):
        if not args.stack or args.control != "mx":
            raise ValueError("Use a matched full-stack MXFP8 comparison")
        a.wide = True
        a.qb_backend = "native_warp_fused"
    path = Path("training_data/tinystories-train-00000.byte_tokens.npy")
    a.masked_bytes = getattr(args, "masked_bytes", False)
    a.sample_sinkhorn = (
        a.masked_bytes and getattr(args, "sinkhorn_scope", "sample") == "sample"
    )
    a.ordered_embedding = getattr(args, "ordered_embedding", False)
    a.stabilization = getattr(args, "stabilization", "rms")
    if a.stabilization != "rms" and not a.sample_sinkhorn:
        raise ValueError("Stabilization requires masked bytes and per-sample Sinkhorn")
    shared_adjoint = getattr(args, "shared_adjoint", None)
    scope = getattr(args, "nv_scope", "all")
    if scope != "all" and (
        not a.sample_sinkhorn
        or a.stabilization != "rms"
        or a.ordered_embedding
        or shared_adjoint
    ):
        raise ValueError("Precision isolation requires the per-sample RMS control")
    if (a.ordered_embedding or shared_adjoint) and not a.masked_bytes:
        raise ValueError("These variants require the masked-byte experiment")
    if a.masked_bytes:
        from .e32_masked import batches

        if not a.wide or not args.registered or args.control != "mx":
            raise ValueError("Use both registered schedules with cached routing")
        ids, task = batches(path, a)
    else:
        ids = job.make_ids(a, path, False)
    counts = {}
    plans = {}
    screen = None
    if args.stack:
        raw = args.stack.read_bytes()
        screen = json.loads(raw)
        if (
            not args.registered
            or screen["tokens"] != args.tokens
            or screen["torch"] != str(torch.__version__)
            or screen["device"] != str(torch.cuda.get_device_properties(0).uuid)
        ):
            raise ValueError("Expected a matching E32 screen and registered backward")
    if shared_adjoint:
        trial = json.loads(shared_adjoint.read_text())
        if (
            trial["tokens"] != args.tokens
            or trial["torch"] != screen["torch"]
            or trial["plans"]["old"] != screen["selected"]["sharednv"]
        ):
            raise ValueError("Expected an adjoint screen with the same shared control")
        shared_control = screen["selected"]["sharednv"]
        candidate = trial["plans"]["nv"]
        for k in set(shared_control) | set(candidate):
            if shared_control.get(k) != candidate.get(k) and k not in (
                "down_dw_tile",
                "gu_dw_tile",
                "joint_tile",
                "dw_k128",
            ):
                raise ValueError("Only backward schedule changes are allowed")
        screen["selected"]["sharednv"] = candidate

    def factory(a, key, ids):
        torch.compiler.reset()
        print("begin", key, flush=True)
        # The stack ablation holds routed forward and backward fixed.
        bank = "mx" if key == "mx" or scope == "projections" else "publish"
        projections = "mx" if key == "mx" or scope == "ffn" else "publish"
        active = (
            bank == "publish" and (key == "publish" or screen is not None)
        ) and not args.generic
        capacity = a.expert_record["shape"][1]
        if active and args.registered:
            from rtx.experimental_situ_inductor import E32SiTUBackward

            rewrite = E32SiTUBackward()
        else:
            rewrite = DecoderPass(a.depth, capacity) if active else None
        names = {
            "hidden": "h128",
            "gate": "swide" if capacity == 1024 else "short",
            "down": "wide" if capacity == 1024 else "short",
            "dx": "s256low",
        }
        cfg = SimpleNamespace(**vars(a))
        if scope != "all":
            cfg.masked_projection_arm = projections
        if screen and key != "prior":
            cfg.tuning = screen["selected"]
        if active and capacity == 1024:
            cfg.expert_record = {
                "shape": a.expert_record["shape"],
                "nv": dict(a.expert_record["nv"], dy_tile="64x64x128_parallel"),
            }
        if active and args.registered:
            from rtx.experimental_situ_inductor import e32_schedule

            assert cfg.expert_record["nv"] == asdict(e32_schedule(args.tokens))
        plans[key] = (
            {"nv": cfg.expert_record["nv"], "gemms": names if active else {}}
            if bank != "mx"
            else {"mx": cfg.mx_routed.to_dict()}
        )
        with (
            config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False),
            schedule(capacity, names)
            if active and not args.registered
            else nullcontext(),
        ):
            arm = DecoderArm(cfg, bank, ids)
        if a.masked_bytes:
            arm.key = key
            for layer in arm.model.layers:
                att = layer.self_attn
                assert not att.causal and att.qk_norm.eps == 1e-6
                assert layer.mlp.publish == (bank == "publish")
                for linear in (att.qkv_proj, att.out_proj):
                    assert isinstance(
                        linear,
                        job.Direct if projections == "publish" else job.Projection,
                    )
                if a.sample_sinkhorn:
                    assert layer.mlp.sinkhorn_length == a.seq
        if a.stabilization != "rms":
            if hasattr(a, "base_init"):
                assert a.base_init == cfg.base_init
            a.base_init = cfg.base_init
        if rewrite:
            counts[key] = dict(rewrite.counts)
            assert all(
                rewrite.counts[role] == a.depth for role in ("routed", "down", "gate")
            ), counts
            print(counts, flush=True)
        return arm

    result = job.compare(a, ids, arm_factory=factory)
    if a.masked_bytes:
        result["task"] = task
        result["qk_norm"] = "rms"
        result["nv_scope"] = scope
        if a.stabilization != "rms":
            result["stabilization"] = a.stabilization
            result["base_init"] = a.base_init
        if a.ordered_embedding:
            result["embedding"] = "ordered_fp32"
        if shared_adjoint:
            result["shared_adjoint"] = {
                "source_device": trial["device"],
                "screen_hash": sha256(shared_adjoint.read_bytes()).hexdigest(),
                "previous": shared_control,
            }
    if screen:
        result.update(stack=screen["selected"], screen_hash=sha256(raw).hexdigest())
    result.update(
        counts=counts,
        generic=args.generic,
        registered=args.registered,
        preparation=a.preparation,
        shape=a.expert_record["shape"],
        plans=plans,
        mx=a.mx_routed.to_dict(),
    )
    if a.wide:
        result["router"] = {
            "flat_row_backend": "warp_cached",
            "qb_backend": a.qb_backend,
        }
        if a.sample_sinkhorn:
            result["router"] = {
                "sinkhorn_tokens": a.seq,
                "sinkhorn_samples": a.batch,
                "packed_row_backend": "warp",
                "qb_backend": a.qb_backend,
                "qb_tokens": a.seq * a.batch,
                "repair_tokens": a.seq * a.batch,
            }
    if args.out is None:
        return
    with args.out.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--control", choices=("mx", "prior"), default="mx")
    p.add_argument("--tokens", type=int, choices=(4096, 8192), default=8192)
    p.add_argument("--opt", choices=("adamw", "muon"), default="adamw")
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--repeats", type=int, default=32)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--cached-router", action="store_true")
    p.add_argument("--masked-bytes", action="store_true")
    p.add_argument(
        "--nv-scope",
        choices=("all", "projections", "ffn"),
        default="all",
        help="Use NVFP4 for these linears in the trial. Keep the others MXFP8.",
    )
    p.add_argument(
        "--sinkhorn-scope",
        choices=("sample", "batch"),
        default="sample",
        help="Masked bytes only. QB and repair always use the full batch.",
    )
    p.add_argument("--ordered-embedding", action="store_true")
    p.add_argument(
        "--stabilization",
        choices=("rms", "tanhnorm", "dyt", "derf", "sink"),
        default="rms",
    )
    p.add_argument("--shared-adjoint", type=Path)
    p.add_argument("--seed", type=int, default=731)
    p.add_argument("--stack", type=Path, help="Device-specific tune_e32_stack result")
    backend = p.add_mutually_exclusive_group()
    backend.add_argument("--generic", action="store_true")
    backend.add_argument("--registered", action="store_true")
    p.add_argument("--no-events", action="store_true")
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    with torch.cuda.stream(torch.cuda.Stream()):
        main(args)
