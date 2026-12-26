"""Warm a fixed-length short-input router before packing an E32 snapshot."""

import argparse
import json
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path

import torch

import rtx
from rtx._routing_hard import dispatch_hard
from rtx._routing_sequence import _Transport
from rtx.autotune.core import stable_id
from rtx.autotune.frozen_situ import select_frozen

from . import qualify_masked_inference as study


@dataclass(frozen=True)
class Quota:
    segmented: bool


def first_bank_scores(model, ids, length):
    layer = model.layers[0]
    router = layer.mlp.router
    x = model.embed_tokens(ids) * model._embedding_multiplier
    z = layer.self_attn(layer.input_layernorm(x))
    z = layer.pre_feedforward_layernorm(x + layer.post_attention_layernorm(z))
    s = router.log_affinities(z.flatten(0, 1)).contiguous()
    return _Transport.apply(
        s,
        length,
        router.top_k,
        router.sinkhorn_iterations,
        tuple(router.config.to_token()),
    )[1]


def tune(model, calibration, policy, cache):
    """Change only the execution threshold, keeping both algorithms available."""
    r = model.layers[0].mlp.router
    cfg = r.config
    if any(block.mlp.router.config != cfg for block in model.layers):
        raise ValueError("Expected a common routing schedule")
    if calibration.shape != (4, 1, 128) or r.num_experts != 32 or r.top_k != 4:
        raise ValueError("Only the E32 top-four short-input experiment is qualified")
    if not cfg.segmented_quotas or cfg.quota_threshold != 1024 or r.autotune != "off":
        raise ValueError("Expected the original static E32 quota schedule")
    scores = tuple(first_bank_scores(model, ids, 128) for ids in calibration)

    def run(*args):
        *probs, choice = args
        return torch.stack(
            [
                dispatch_hard(
                    p,
                    r.top_k,
                    r.dual_iterations,
                    r.repair_rounds,
                    True,
                    id(r),
                    512 if choice.segmented else 1024,
                    cfg.qb_backend,
                    cfg.qb_threads,
                    cfg.quota_cache_items,
                    cfg.quota_threads,
                    cfg.quota_early_exit,
                )
                for p in probs
            ]
        )

    plans = (Quota(False), Quota(True))
    winner = select_frozen(
        run,
        scores,
        plans,
        policy.for_pass(),
        cache,
        "masked_quota",
        {
            "shape": [128, 32, 4],
            "samples": len(scores),
            "config": cfg.to_dict(),
            "rounds": [r.dual_iterations, r.repair_rounds],
            "implementation": stable_id(
                [
                    sha256(Path(p).read_bytes()).hexdigest()
                    for p in (
                        __file__,
                        "rtx/_routing_hard.py",
                        "rtx/kernels/routing_selection.py",
                        "rtx/kernels/routing_quota_cached.py",
                    )
                ]
            ),
        },
        reference_plan=plans[0],
    )
    if winner.segmented:
        for layer in model.layers:
            router = layer.mlp.router
            router.config = replace(router.config, quota_threshold=512)
            router._refresh_selection_spec()
    return winner


def run(args):
    before = study.base.profile.ev.cache_signature(args.cache)
    old = json.loads(args.reload.read_text()) if args.reload else None
    if (old and (not before or old["cache"] != before)) or (not old and before):
        raise ValueError("Expected empty cache or exact restart")
    model, held, meta = study.saved.restore(args.board, 741, args.checkpoint)
    ids, _ = study.windows(held, (1, 128))
    # Both formats use a shared router schedule chosen without tuning either GEMM path.
    with rtx.inference(cache_dir=args.cache, policy=study.base.POLICY) as session:
        calibration = study.prepare(session, model, "bf16", args.cache)
        choice, elapsed = study.base.elapsed(
            lambda: tune(calibration, ids[:4], session.policy, args.cache)
        )
        config = calibration.layers[0].mlp.router.config
        for block in model.layers:
            block.mlp.router.config = config
            block.mlp.router._refresh_selection_spec()
        study.configure(calibration, "bf16", (1, 128))
        digest = study.base.signature(calibration(ids[4]))
    records = [
        json.loads(s)
        for s in (args.cache / "frozen_situ/observations.jsonl")
        .read_text()
        .splitlines()
    ]
    ms = {
        str(r["config"]["segmented"]): r["outcome"]["median_ms"]
        for r in records
        if r["outcome"]["status"] == "ok"
    }
    assert len(records) == len(ms) == 2
    data = {
        "meta": meta,
        "winner": asdict(choice),
        "threshold": config.quota_threshold,
        "cache": study.base.profile.ev.cache_signature(args.cache),
        "ms": ms,
        "held_hash": digest,
    }
    if old:
        assert {k: old[k] for k in data} == data
    data["setup_s"] = elapsed
    with args.out.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
    print(choice, ms, elapsed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    for name in ("checkpoint", "cache", "out", "--reload"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    study.saved.job.settings()
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        run(args)
