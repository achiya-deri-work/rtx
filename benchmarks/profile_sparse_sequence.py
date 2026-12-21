"""Profile a completed 2× or 4× sequence MLM checkpoint without modifying it.

Timing replays the actual conditional graphs. For counter collection, reconstruct
the first replay with the recorded loop counts and verify its exact assignments.
Use a fresh process for each capture and set CUDA_VISIBLE_DEVICES to one GPU.
"""

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from benchmarks.profile_sparse_moe import compiled, configure
from benchmarks.profile_sparse_muon import observe
from benchmarks.sparse_muon import FullTrainer
from benchmarks.sparse_update import configure_study
from benchmarks.train_decoder import _sha256
from benchmarks.train_sparse_mlm import (
    LENGTH, SWIGLU_PACKS, TOKENS, Encoder, configure_qkv, configure_sequence_transport,
    configure_swiglu_pack, examples, join_windows, windows,
)
from rtx import _routing_varlen as packed


def batches(cfg, corpus):
    n = cfg["windows_per_update"]
    count = cfg["steps"] * n
    if _sha256(corpus) != cfg["corpus_sha256"]:
        raise ValueError("The corpus differs from the training run")
    data = np.load(corpus, mmap_mode="r")
    offsets, _ = windows(data, count, 32, cfg["seed"], tokens=TOKENS)
    if hashlib.sha256(np.asarray(offsets, dtype=np.int64).tobytes()).hexdigest() != cfg["data_offsets"]:
        raise ValueError("Training windows changed")
    draws = []
    for i in range(count - 40, count):
        start = offsets[i]
        ids, labels, pos, cu = examples(
            data[start:start + TOKENS], LENGTH, mlm=True, seed=cfg["seed"] + i + 1, rate=0.15,
        )
        draws.append((ids, labels, pos, cu[:TOKENS // LENGTH + 1]))
    return [join_windows(*draws[i:i + n]) for i in range(0, len(draws), n)]


def capture(path, corpus, target, *, combine_norm=None, inverse_pack=None, swiglu_pack=None):
    state = torch.load(path / "latest.pt", map_location="cpu", mmap=True, weights_only=True)
    cfg = state["config"]
    required = dict(arm="swiglu", attention="mxfp8", qkv="vector", warp_norm=True,
                    assignment_sequences=15, sinkhorn_tokens=LENGTH, execution="wide",
                    outer_scales="hybrid", expert_optimizer="full_split", steps=state["step"])
    n = cfg["windows_per_update"]
    if (any(cfg.get(k) != v for k, v in required.items()) or n not in (2, 4)
            or cfg["tokens"] != n * TOKENS or n * cfg["steps"] != 12000):
        raise ValueError("Expected the 92.16M-token fixed sequence study")
    torch.manual_seed(cfg["seed"])
    data = batches(cfg, corpus)
    model = Encoder("silu", "nvfp4", attention="mxfp8", residual_k=cfg.get("residual_k"),
                    moe_group64_k=cfg.get("moe_group64_k"))
    model.load_state_dict(state["model"])
    model.cuda()
    configure_qkv(model, "vector", warp_norm=True)
    if swiglu_pack is None:
        swiglu_pack = cfg.get("swiglu_pack", "separate")
    configure_swiglu_pack(model, swiglu_pack)
    configure_study(model, "wide", outer_scales="hybrid")
    model.combine_norm = cfg.get("combine_norm", False) if combine_norm is None else combine_norm
    if inverse_pack is None:
        inverse_pack = cfg.get("inverse_pack", False)
    if inverse_pack:
        from benchmarks.sparse_qkv import enable
        enable(model)
    configure_sequence_transport(model)
    for block in model.blocks:
        configure(block.router, 8 * n)
    plans = []
    original = packed.HardPlan.launch

    def watch(plan, inputs, out, status):
        if all(plan is not p for p in plans):
            plans.append(plan)
        if target is None:
            return original(plan, inputs, out, status)
        layer = next(j for j, p in enumerate(plans) if plan is p)
        for dst, src in zip((plan.scores, plan.scheduled, plan.sequence, plan.local), inputs, strict=True):
            dst.copy_(src)
        plan.initialize()
        for i in range(target["rounds"][layer]):
            plan.body(plan.early_op if i < 16 else None)
        finalize = packed.compiled(plan.key, out.device.index)[4]
        finalize(plan.current.flatten(), plan.scheduled, out.flatten())
        status.copy_(plan.load_caps)

    with patch.object(packed.HardPlan, "launch", watch):
        trainer = FullTrainer(compiled(model), symmetry=True, momentum_chunk=5, split=True)
        trainer.capture(data[0], trim_warmup=True)
        trainer.prepare_update()
        trainer.reset_optimizer()
    if len(plans) != 8:
        raise ValueError("Expected eight independent routing plans")
    expected = json.loads((path / "muon_tuning.json").read_text())
    for key, record in json.loads(json.dumps(trainer.tuning_info)).items():
        if expected[key]["winner"] != record["winner"]:
            raise ValueError(f"Muon schedule changed for {key}")
    return trainer, plans, data


def signature(plans, result):
    digest = hashlib.sha256()
    for plan in plans:
        if not torch.equal(plan.loads, plan.caps):
            raise ValueError("Unbalanced assignments")
        digest.update(plan.current.cpu().numpy().tobytes())
    return dict(rounds=[int(p.phase) for p in plans], ids=digest.hexdigest(),
                loss=float(result[0]), hits=int(result[1]))


def run(args):
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_accumulation = False
    dest = args.output
    dest.mkdir(parents=True, exist_ok=True)
    target = None
    if args.mode == "counter":
        target = json.loads((dest / "events.json").read_text())["signature"]
    trainer, plans, examples = capture(
        args.checkpoint_dir, args.corpus, target, combine_norm=args.combine_norm,
        inverse_pack=args.inverse_pack, swiglu_pack=args.swiglu_pack,
    )
    graph, buf, result = next(iter(trainer.graphs.values()))
    data = [tuple(x.cuda() for x in batch) for batch in examples]
    trainer.lr.zero_()

    def replay():
        graph.replay()
        trainer.optimizer_step(0.0)

    def load(i):
        for src, dst in zip(data[i % len(data)], buf, strict=True):
            dst.copy_(src)

    for _ in range(6):
        replay()
    torch.cuda.synchronize()
    sig = signature(plans, result)
    trainer.outer.check()
    trainer.check_peaks()
    if target is not None:
        if target != sig:
            raise ValueError("Unrolled counters do not match the original graph")
        torch.cuda.cudart().cudaProfilerStart()
        replay()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        if sig != signature(plans, result):
            raise ValueError("Counter replay changed assignments or predictions")
        return
    torch.cuda.reset_peak_memory_stats()
    tokens = buf[0].numel()
    stats = dict(signature=sig, training_schedules=trainer.tuning_info, arm=f"s{tokens // TOKENS}",
                 gpu=observe(), tokens=tokens, torch=str(torch.__version__), groups=[tokens // TOKENS] * 10)
    events = [[torch.cuda.Event(enable_timing=True) for _ in range(4)] for _ in range(50)]
    for i, (a, b, c, d) in enumerate(events):
        a.record()
        load(i)
        b.record()
        graph.replay()
        c.record()
        trainer.optimizer_step(0.0)
        d.record()
    torch.cuda.synchronize()
    stats.update(
        gpu_end=observe(), peak=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved(),
        ms=[[a.elapsed_time(b), b.elapsed_time(c), c.elapsed_time(d), b.elapsed_time(d), a.elapsed_time(d)]
            for a, b, c, d in events],
    )
    trainer.outer.check()
    trainer.check_peaks()
    name = "events.json" if args.mode == "trace" else "clean.json"
    (dest / name).write_text(json.dumps(stats, indent=2))
    if args.mode == "trace":
        torch.cuda.cudart().cudaProfilerStart()
        for i in range(10):
            load(i)
            replay()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        trainer.outer.check()
        trainer.check_peaks()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_dir", type=Path, help="swiglu directory containing latest.pt")
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("mode", choices=("trace", "counter", "clean"))
    combine = parser.add_mutually_exclusive_group()
    combine.add_argument("--combine-norm", action=argparse.BooleanOptionalAction, default=None)
    combine.add_argument("--ordered-combine-norm", dest="combine_norm", action="store_const", const="ordered")
    parser.add_argument("--inverse-pack", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--swiglu-pack", choices=SWIGLU_PACKS, help="Override the checkpoint policy")
    options = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(options)
