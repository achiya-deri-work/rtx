"""Check the matched byte-encoder runs, reload AdamW checkpoints and score a reserved tail."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from benchmarks.train_attention_convergence import (
    BOUND, HOLDOUT, TOKENS, VAL, Encoder, batches, digest_batch, evaluate, split_windows, step_policy,
)
from benchmarks.train_decoder import _atomic_json, _sha256


def read_run(root, arm):
    folder = root / arm
    cfg = json.loads((folder / "config.json").read_text())
    rows = list(map(json.loads, (folder / "metrics.jsonl").read_text().splitlines()))
    steps = cfg["steps"]
    if cfg["arm"] != arm or len(rows) != steps + 1:
        raise ValueError(f"incomplete training for {arm}")
    curve = []
    for i, r in enumerate(rows):
        if r["step"] != i:
            raise ValueError("missing or repeated step")
        if i:
            if not math.isfinite(r["train_nll"] + r["grad_norm"]):
                raise ValueError(f"nonfinite update {i}")
            if r["lr"] != step_policy(i, steps, cfg["lr"])[0]:
                raise ValueError(f"unexpected learning rate at {i}")
        if i % cfg["interval"] == 0 or i == steps:
            val = r["validation"]
            if not math.isfinite(val["bits"]) or val["targets"] <= 0:
                raise ValueError(f"invalid score at {i}")
            curve.append(dict(step=i, bits=val["bits"], accuracy=val["accuracy"], targets=val["targets"],
                              digest=r.get("stream"), train_targets=r.get("targets", 0),
                              full_segments=r.get("full_segments", 0), elapsed_s=r["elapsed_s"]))
    return cfg, rows, curve


@torch.no_grad()
def score_arm(root, arm, corpus):
    cfg, rows, _ = read_run(root, arm)
    if (cfg["tokens"], cfg["bound"], cfg["holdout_batches"]) != (TOKENS, BOUND, HOLDOUT):
        raise ValueError("unexpected training geometry")
    if _sha256(corpus) != cfg["corpus_sha256"]:
        raise ValueError("wrong corpus")
    if cfg["source"] != _sha256(Path(__file__).with_name("train_attention_convergence.py")):
        raise ValueError("trainer changed since initialization")
    data = np.load(corpus, mmap_mode="r")
    _, tail = split_windows(data, TOKENS, cfg["steps"], VAL + HOLDOUT + 2, cfg["seed"])
    if tail.start != cfg["holdout_start"] or tail[-VAL] != cfg["val_start"]:
        raise ValueError("unexpected holdout boundary")
    state = torch.load(root / arm / "last.pt", map_location="cpu", mmap=True, weights_only=True)
    if state["config"] != cfg or state["step"] != cfg["steps"] or state["stream"] != rows[-1]["stream"]:
        raise ValueError("checkpoint does not match the final step")
    model = Encoder(arm)
    model.load_state_dict(state["model"], strict=True)
    params = list(model.parameters())
    moments = state["optimizer"]["state"]
    if len(moments) != len(params) or any(int(m["step"]) != cfg["steps"] for m in moments.values()):
        raise ValueError("incomplete optimizer state")
    for t in params + [m[key] for m in moments.values() for key in ("exp_avg", "exp_avg_sq")]:
        if t.dtype != torch.float32 or not torch.isfinite(t).all():
            raise ValueError("invalid FP32 parameter or optimizer moment")
    model.eval().cuda()
    digest = hashlib.sha256()
    held = []
    for batch in batches(data, tail[:HOLDOUT], 94627):
        digest_batch(digest, batch)
        held.append(tuple(x.cuda() for x in batch))
    native = evaluate(model, held)
    if arm == "reference":
        common = native
    else:
        model.arm = "reference"
        common = evaluate(model, held)
    result = dict(arm=arm, step=state["step"], stream=state["stream"], holdout=digest.hexdigest(),
                  native=native, common=common, parameters_checked=len(params), adamw_states_checked=len(moments))
    _atomic_json(root / arm / "holdout.json", result)
    print(arm, "native", native["bits"], "common", common["bits"], "targets", common["targets"])


def paired_delta(a, b):
    # Resample consecutive groups of 16 windows to keep most document continuations together.
    left, right = (np.asarray(score["batches"], dtype=np.float64) for score in (a, b))
    if (left.shape != right.shape or len(left) != HOLDOUT or not np.array_equal(left[:, 1], right[:, 1])
            or not np.isfinite([left, right]).all() or np.any(left[:, 1] <= 0)):
        raise ValueError("unmatched or invalid holdout rows")
    groups = np.stack((right[:, 0] - left[:, 0], left[:, 1], right[:, 2] - left[:, 2]), 1)
    groups = groups.reshape(-1, 16, 3).sum(1)
    idx = np.random.default_rng(943).integers(len(groups), size=(10000, len(groups)))
    nll, targets, hits = groups[idx].sum(1).T
    return dict(bits=b["bits"] - a["bits"], accuracy=b["accuracy"] - a["accuracy"],
                bits_interval=np.quantile(nll / targets / math.log(2), [.025, .975]).tolist(),
                accuracy_interval=np.quantile(hits / targets, [.025, .975]).tolist())


def compare(root, candidate):
    results = []
    identities = []
    for arm in ("reference", candidate):
        cfg, rows, curve = read_run(root, arm)
        score = json.loads((root / arm / "holdout.json").read_text())
        if score["arm"] != arm or score["step"] != cfg["steps"] or score["stream"] != curve[-1]["digest"]:
            raise ValueError("stale held-out results")
        meta = {k: v for k, v in cfg.items() if k not in ("ordinal", "arm")}
        identities.append((meta, score["holdout"], [(r["step"], r["digest"], r["targets"],
                           r["train_targets"], r["full_segments"]) for r in curve]))
        norms = np.array([r["grad_norm"] for r in rows[1:]])
        history = [[r[k] for k in ("train_nll", "grad_norm", "lr")] for r in rows[1:]]
        results.append(dict(arm=arm, meta=meta, initial=cfg["initial"], stream=curve[-1]["digest"],
                            ordinal=cfg["ordinal"], parameters=cfg["parameters"], curve=curve,
                            history=history, history_fields=["train_nll", "grad_norm", "lr"],
                            norm_quantiles=np.quantile(norms, [.5, .95, .99, 1]).tolist(),
                            clipped_fraction=float(np.mean(norms > 1)), peak_bytes=rows[-1]["peak_bytes"],
                            **{k: v for k, v in score.items() if k not in ("arm", "stream")}))
    if identities[0] != identities[1]:
        raise ValueError("mismatched recipe, initialization, training stream, validation or holdout")
    deltas = {mode: paired_delta(results[0][mode], results[1][mode]) for mode in ("common", "native")}
    return results, deltas


def compare_stacks(root):
    """Verify paired trajectories without requiring saved optimizer checkpoints."""
    result = {}
    identity = None
    for arm in ("bf16", "stack", "stack_fused"):
        cfg, rows, curve = read_run(root, arm)
        if not rows[-1].get("finite_state"):
            raise ValueError(f"missing finite-state check for {arm}")
        current = ({k: v for k, v in cfg.items() if k not in ("ordinal", "arm")},
                   [(p["digest"], p["targets"], p["train_targets"], p["full_segments"]) for p in curve])
        if identity is not None and current != identity:
            raise ValueError("initialization, corpus, stream, schedule or evaluation mismatch")
        identity = current
        norms = np.array([r["grad_norm"] for r in rows[1:]])
        result[arm] = dict(config=cfg, curve=curve, peak_bytes=rows[-1]["peak_bytes"],
                           finite_state=True, norm_quantiles=np.quantile(norms, [.5, .95, .99, 1]).tolist(),
                           clipped_fraction=float(np.mean(norms > 1)),
                           history=[[r["train_nll"], r["grad_norm"], r["lr"]] for r in rows[1:]])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--corpus", type=Path, default=Path("training_data/byte150/fineweb.npy"))
    parser.add_argument("--candidate", choices=("both", "combined", "local", "output"), default="both")
    parser.add_argument("--score-arm", choices=("reference", "both", "combined", "local", "output"))
    parser.add_argument("--stacks", action="store_true", help="Verify BF16, MXFP8 stack and fused-backward runs")
    args = parser.parse_args()
    if args.stacks:
        runs = compare_stacks(args.root)
        _atomic_json(args.root / "stacks.json", runs)
        for name, run in runs.items():
            print(name, run["curve"][-1])
    elif args.score_arm:
        score_arm(args.root, args.score_arm, args.corpus)
    else:
        runs, delta = compare(args.root, args.candidate)
        _atomic_json(args.root / "runs.json", runs)
        _atomic_json(args.root / "delta.json", delta)
        print(json.dumps(delta, indent=2))
