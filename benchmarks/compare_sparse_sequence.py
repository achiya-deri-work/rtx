"""Compare fixed-length sparse MLM routing policies on matched training and held-out data."""

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from benchmarks.eval_sparse_mlm import heldout
from benchmarks.sparse_mlm_report import read
from benchmarks.sparse_outer import prepare_evaluation
from benchmarks.sparse_qkv_long import score
from benchmarks.sparse_update import configure_study
from benchmarks.train_decoder import _atomic_json, _sha256
from benchmarks.train_sparse_mlm import (
    LENGTH, TOKENS, Encoder, configure_qkv, configure_sequence_transport, fingerprint,
)


def records(path):
    cfg, history = read(path, "swiglu")
    done = json.loads((path / "swiglu" / "done.json").read_text())
    steps = cfg["steps"]
    if (done["steps"] != steps or done["stream"] != history[steps]["stream"]
            or cfg["execution"] != "wide" or cfg["outer_scales"] != "hybrid"
            or cfg["expert_optimizer"] != (
                "adamw" if cfg.get("optimizer_study") in ("A", "D") else "full_split"
            )):
        raise ValueError(f"Unexpected or incomplete study: {path}")
    return cfg, history, done


def training_summary(path):
    cfg, history, done = records(path)
    tokens = done["steps"] * cfg["tokens"]
    steady = [
        r["speed/tok_s"] for step, r in history.items()
        if "speed/tok_s" in r and step >= 100 and step % cfg["save_every"] != cfg["log_every"]
    ]
    return dict(
        tokens=tokens,
        steps=done["steps"],
        train_tok_s=tokens / done["train_seconds"],
        wall_tok_s=tokens / done["wall_seconds"],
        steady_median_tok_s=statistics.median(steady),
        train_seconds=done["train_seconds"],
        wall_seconds=done["wall_seconds"],
        peak_bytes=done["peak_allocated"],
        stream=done["stream"],
        points=[
            dict(tokens=r["tokens"], loss=r["val/loss"], accuracy=r["val/accuracy"])
            for r in history.values() if "val/loss" in r
        ],
    )


@torch.no_grad()
def profile_qb(model, batches):
    """Time only the compiled QB initializers on two real four-window inputs."""
    from rtx._routing_hard import HardRoutingPlan, _compile_body, _initialize_native

    scores = []
    launch = HardRoutingPlan.launch_into

    def track(plan, x, out):
        scores.append(x.clone())
        return launch(plan, x, out)

    with patch.object(HardRoutingPlan, "launch_into", track):
        for i in (0, 4):
            ids = torch.cat([x for x, _ in batches[i:i + 4]])
            if not torch.isfinite(model(ids, None, None)).all():
                raise FloatingPointError("Nonfinite logits")
    if len(scores) != 16 or any(x.shape != (30720, 60) for x in scores):
        raise ValueError("Expected two inputs and eight flat routing pools each")

    graphs, results = {}, {}
    for key, backend in (("A", "native_warp"), ("B", "native_warp_wide")):
        def initialize(x):
            return _initialize_native(x, 4, 5, backend, 128)

        op = _compile_body(initialize, (scores[0],))
        graph = torch.cuda.CUDAGraph()
        for _ in range(2):
            for x in scores:
                op(x)
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            results[key] = [op(x) for x in scores]
        graphs[key] = graph
        for _ in range(8):
            graph.replay()
    for a, b in zip(results["A"], results["B"], strict=True):
        for x, y in zip(a, b, strict=True):
            if not torch.equal(x, y):
                raise ValueError("QB assignments or loads differ")

    samples = []
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for i, order in enumerate(("ABBABAAB", "BAABABBA", "BAABABBA", "ABBABAAB")):
        if i:
            time.sleep(4)
        graphs["A"].replay()
        graphs["B"].replay()
        times = []
        for key in order:
            start.record()
            graphs[key].replay()
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end) / 2)
        samples.append(dict(order=order, ms=times))
    return dict(gpu=torch.cuda.get_device_name(), samples=samples, checked=len(scores))


@torch.no_grad()
def evaluate(path, corpus, output, *, measure_qb=False):
    cfg, _, done = records(path)
    ckpt = torch.load(path / "swiglu/latest.pt", map_location="cpu", mmap=True, weights_only=True)
    # Config JSON stores Muon's coefficient tuple as a list.
    if (json.loads(json.dumps(ckpt["config"])) != cfg
            or ckpt["step"] != done["steps"] or ckpt["stream"] != done["stream"]
            or _sha256(corpus) != cfg["corpus_sha256"]):
        raise ValueError("Final checkpoint or corpus mismatch")
    batches = list(heldout(np.load(corpus, mmap_mode="r"), cfg))
    result = {
        "training": training_summary(path),
        "controls": {key: cfg[key] for key in (
            "seed", "initial", "validation", "data_offsets", "corpus_sha256",
            "peak_lr", "muon", "optimizer", "expert_optimizer", "attention",
            "forward", "backward", "qkv", "warp_norm", "outer_scales",
        )},
        "train_sinkhorn": cfg.get("sinkhorn_tokens", cfg["tokens"]),
        "train_group": ("randomized" if "assignment_patterns" in cfg else
                        cfg.get("assignment_sequences", cfg["tokens"] // LENGTH)),
        "documents": len(batches) * TOKENS // LENGTH,
        "holdout_stream": fingerprint(t for pair in batches for t in pair),
    }
    batches = [(ids.cuda(), labels.cuda()) for ids, labels in batches]
    for key in ("residual_k", "moe_group64_k", "optimizer_study", "initial_shared",
                "dense_interfaces", "attention_optimizer", "interface_study", "tied_classifier"):
        if key in cfg:
            result[key] = cfg[key]
    model = Encoder("silu", cfg["forward"], attention=cfg["attention"],
                    dense_interfaces=cfg.get("dense_interfaces", False),
                    interface_study=cfg.get("interface_study"),
                    residual_k=cfg.get("residual_k"), moe_group64_k=cfg.get("moe_group64_k"))
    model.load_state_dict(ckpt["model"])
    model.cuda().eval()
    configure_qkv(model, cfg["qkv"], warp_norm=cfg["warp_norm"])
    configure_study(model, cfg["execution"], outer_scales=cfg["outer_scales"])
    outer = prepare_evaluation(model)
    if measure_qb:
        result["qb"] = profile_qb(model, batches)
        outer.check()
    for name in ("global", "sequence"):
        if name == "sequence":
            configure_sequence_transport(model)
        stats = score(model, batches)
        stats["loss"] = stats["bits"] * math.log(2)
        result[name] = stats
        outer.check()
        print(path.name, name, stats["targets"], stats["loss"], stats["accuracy"], flush=True)
    _atomic_json(output, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--profile-qb", action="store_true", help="Time 4× old and wide QB on real scores")
    p.add_argument("--corpus", type=Path, default=Path("training_data/byte150/fineweb.npy"))
    args = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        evaluate(args.run, args.corpus, args.output, measure_qb=args.profile_qb)
