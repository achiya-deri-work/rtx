"""Score matched byte checkpoints on fresh windows using common attention precision."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from benchmarks.report_byte_attention import compare
from benchmarks.train_byte_attention import ByteLM, SEP, TASKS, evaluate, examples, split_windows
from benchmarks.train_decoder import _sha256


def holdout_offsets(data, configs, count, seed):
    """Reserve whole stories on both sides of every new scoring window."""
    tokens = configs[0]["tokens"]
    end = configs[0]["validation_start"]
    if count < 1:
        raise ValueError("expected at least one window")
    occupied = set()
    for cfg in configs:
        if (cfg["tokens"], cfg["bound"]) != (tokens, configs[0]["bound"]):
            raise ValueError("all models must use the same packed shape")
        train, validation = split_windows(data, tokens, cfg["steps"], cfg["val_batches"], cfg["seed"])
        if validation.start != end or cfg["validation_start"] != end:
            raise ValueError("inconsistent validation set")
        occupied.update(train.tolist())
    result = []
    for index in np.random.default_rng(seed).permutation(np.arange(1, end // tokens - 1)):
        offset = int(index * tokens)
        if any(p in occupied for p in (offset - tokens, offset, offset + tokens)):
            continue
        # The two unused neighbor windows must each contain a story boundary.
        if SEP not in data[offset - tokens:offset] or SEP not in data[offset + tokens:offset + 2 * tokens]:
            continue
        occupied.add(offset)
        result.append(offset)
        if len(result) == count:
            return result
    raise ValueError("not enough unused windows with document boundaries")


def difference(a, b, seed):
    """Resample the same held-out windows for both models, weighting by target count."""
    left, right = map(np.asarray, (a["batches"], b["batches"]))
    if left.shape != right.shape or not np.array_equal(left[:, 1], right[:, 1]):
        raise ValueError("unequal validation denominators")
    indices = np.random.default_rng(seed).integers(len(left), size=(5000, len(left)))
    change = (right[:, 0] - left[:, 0])[indices].sum(axis=1)
    delta = change / left[:, 1][indices].sum(axis=1) / np.log(2)
    return dict(delta_bits=b["bits"] - a["bits"], window_interval=np.quantile(delta, [.025, .975]).tolist())


def load(folder, cfg, precision, eval_precision="bf16"):
    state = torch.load(folder / "last.pt", weights_only=True, mmap=True, map_location="cpu")
    if (any(state["config"][k] != v for k, v in cfg.items()) or state["config"]["precision"] != precision
            or state["step"] != cfg["steps"]):
        raise ValueError(f"checkpoint and metrics disagree in {folder}")
    model = ByteLM(cfg["task"], eval_precision == "mx", cfg["layers"], cfg["bound"], cfg.get("head_dim", 64))
    model.load_state_dict(state["model"], strict=True)
    params = list(model.parameters())
    moments = state["optimizer"]["state"]
    if len(moments) != len(params) or any(int(m["step"]) != cfg["steps"] for m in moments.values()):
        raise ValueError(f"incomplete optimizer state in {folder}")
    for x in params + [m[key] for m in moments.values() for key in ("exp_avg", "exp_avg_sq")]:
        if x.dtype != torch.float32 or not torch.isfinite(x).all():
            raise ValueError(f"invalid FP32 training state in {folder}")
    return model.eval().cuda()


@torch.no_grad()
def score(args):
    data = np.load(args.corpus, mmap_mode="r")
    digest = _sha256(args.corpus)
    pairs = [(root, compare(root, task)["config"]) for root in args.runs for task in args.tasks]
    if any(cfg["corpus_sha256"] != digest for _, cfg in pairs):
        raise ValueError("different token corpus")
    offsets = holdout_offsets(data, [cfg for _, cfg in pairs], args.batches, args.seed)
    results = []
    for task in args.tasks:
        tokens, bound = (pairs[0][1][k] for k in ("tokens", "bound"))
        batches = [tuple(x.cuda() for x in examples(data[start:start + tokens], bound, mlm=task == "bidi",
                                                  seed=args.seed + i + 1, evaluation=True))
                   for i, start in enumerate(offsets)]
        for root, cfg in pairs:
            if cfg["task"] != task:
                continue
            scores = {p: evaluate(load(root / task / p, cfg, p, args.eval_precision), batches)
                      for p in ("bf16", "mx")}
            result = dict(task=task, seed=cfg["seed"], layers=cfg["layers"], steps=cfg["steps"], **scores,
                          **difference(scores["bf16"], scores["mx"], args.seed))
            print(task, cfg["layers"], cfg["seed"], result["delta_bits"], flush=True)
            results.append(result)
    return dict(eval_precision=args.eval_precision, corpus_sha256=digest, seed=args.seed, offsets=offsets,
                tokens=tokens, bound=bound, results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    parser.add_argument("--eval-precision", choices=("bf16", "mx"), default="bf16")
    parser.add_argument("--corpus", type=Path, default=Path("training_data/tinystories-train-00000.byte_tokens.npy"))
    parser.add_argument("--batches", type=int, default=128)
    parser.add_argument("--seed", type=int, default=94627)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    report = score(args)
    args.output.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
