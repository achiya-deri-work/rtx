"""Same-weight causal MXFP8 attention readouts during the aligned projection runs."""

import argparse
import json
from contextlib import contextmanager
from hashlib import sha256
from itertools import product
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from rtx import mxfp8_flash_attention

from . import tail_directions as d
from . import tail_local_vjp, tail_margins
from . import tail_precision as study

job = study.job
STEPS = (2600, 2700, 2800, 2900, 3000)
MODES = tuple(product(("mx", "nv"), ("bf16", "mx")))


def source():
    h = sha256(d.source().encode())
    for name in (
        __file__,
        tail_local_vjp.__file__,
        "rtx/_mxfp8_cute.py",
        "rtx/_mxfp8_flash_attention.py",
    ):
        h.update(Path(name).read_bytes())
    return h.hexdigest()


def packed(q, k, v, cu):
    b, h, t, n = q.shape
    if (b, h, t, n) != (8, 8, 512, 64) or cu.shape != (b + 1,):
        raise ValueError("Expected 8 causal sequences, 512 tokens and eight D64 heads")
    args = [a.transpose(1, 2).reshape(b * t, h, n).contiguous() for a in (q, k, v)]
    out = mxfp8_flash_attention(*args, cu_seqlens_q=cu, max_seqlen_q=t, causal=True)
    return out.view(b, t, h, n).transpose(1, 2)


@contextmanager
def readout(model, projections, core, cu):
    if torch.is_grad_enabled() or model.training or (projections, core) not in MODES:
        raise ValueError("Expected a held-out evaluation")
    sdpa = F.scaled_dot_product_attention
    calls = []

    def attention(q, k, v, *, dropout_p, is_causal):
        if (
            not is_causal
            or dropout_p != 0
            or any(x.dtype != torch.bfloat16 for x in (q, k, v))
        ):
            raise ValueError("Unexpected attention")
        calls.append(1)
        if core == "mx":
            return packed(q, k, v, cu)
        return sdpa(q, k, v, dropout_p=0.0, is_causal=True)

    saved = []
    try:
        for block in model.layers:
            a = block.self_attn
            if (
                a.qk_norm is None
                or a.rope.cos.dtype != torch.float32
                or a.rope.sin.dtype != torch.float32
            ):
                raise ValueError("QK normalization and FP32 tables required")
            for p in (a.qkv_proj, a.out_proj):
                if not isinstance(p, d.Direction) or p.bwd != "mx" or p.common:
                    raise ValueError("Expected native projection")
                saved.append((p, p.fwd))
                p.fwd = projections
        with patch.object(F, "scaled_dot_product_attention", attention):
            yield calls
    finally:
        for p, fwd in saved:
            p.fwd = fwd


class Score:
    def __init__(self, ids):
        self.cu = torch.arange(0, 4097, 512, dtype=torch.int32, device=ids.device)
        self.held = ids[study.CONFIG.steps :]
        if len(self.held) != 16:
            raise ValueError("Expected all 65,536 validation targets")
        self.graphs = {}

    @torch.no_grad()
    def __call__(self, model):
        rng = torch.cuda.get_rng_state()
        results = {}
        for mode in MODES:
            with readout(model, *mode, self.cu) as calls:
                if mode not in self.graphs:
                    self.graphs[mode] = job.replay.Replay(
                        lambda t: job.metrics(model, t), self.held[0], warmup=2
                    )
                evaluate = self.graphs[mode]
                values = torch.stack([torch.stack(evaluate(t)) for t in self.held])
                check = torch.stack(job.metrics(model, self.held[-1]))
                if (
                    evaluate.graph is None
                    or not values[-1].equal(check)
                    or not values.isfinite().all()
                    or len(calls) < len(model.layers)
                ):
                    raise ValueError("Invalid held-out graph or attention dispatch")
                results["_".join(mode)] = values.mean(0).tolist()
        if not rng.equal(torch.cuda.get_rng_state()):
            raise ValueError("Attention readout changed training RNG")
        return results


def run(root, seed, arm, ids):
    dest = root / "directions"
    dest.mkdir(exist_ok=True)
    path = dest / f"core-{arm}-{seed}.json"
    if path.exists():
        check(root, seed, arm)
        return
    if (root / f"{arm}-{seed}.json").exists():
        raise ValueError("Expected a fresh aligned trajectory for readout")
    score = Score(ids)
    inspect = job.inspect
    results = {}
    index = 0
    final_model = None

    def observe(model, t):
        nonlocal index, final_model
        original = inspect(model, t)
        if index == STEPS[-1]:
            final_model = model
        if index in STEPS:
            results[index] = score(model)
            print("CORE", arm, seed, index, results[index], flush=True)
        index += study.CONFIG.interval
        return original

    with patch.object(job, "inspect", observe):
        d.split.train(root, arm, seed, ids)
    ref = study.read(root, arm, seed)
    record = {
        "source": source(),
        "seed": seed,
        "arm": arm,
        "final": ref["final"],
        "observations": results,
    }
    with path.open("x") as f:
        json.dump(record, f, indent=2, allow_nan=False)
    check(root, seed, arm)
    score.graphs.clear()
    rows = tail_local_vjp.evaluate(final_model, score.held)
    if job.digest(final_model.parameters()) != ref["final"]:
        raise ValueError("VJP diagnostic changed model weights")
    with (dest / f"vjp-{arm}-{seed}.json").open("x") as f:
        json.dump(
            {
                "source": source(),
                "seed": seed,
                "arm": arm,
                "final": ref["final"],
                "rows": rows,
            },
            f,
            allow_nan=False,
        )


def check(root, seed, arm):
    data = json.loads((root / "directions" / f"core-{arm}-{seed}.json").read_text())
    ref = study.read(root, arm, seed)
    if (data["source"], data["seed"], data["arm"], data["final"]) != (
        source(),
        seed,
        arm,
        ref["final"],
    ):
        raise ValueError("Invalid readout attribution")
    obs = data["observations"]
    if tuple(map(int, obs)) != STEPS:
        raise ValueError("Missing scores")
    for i in STEPS:
        native = ref["records"][i // 100]["native"]
        if set(obs[str(i)]) != {"_".join(m) for m in MODES} or obs[str(i)][
            d.SYNC[arm][0] + "_bf16"
        ] != [native["loss"], native["accuracy"]]:
            raise ValueError("Native readout changed")
    return obs


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shard", type=int, choices=(0, 1), required=True)
    p.add_argument("--root", type=Path, default=study.ROOT)
    args = p.parse_args()
    study.tail_grid.setup()
    tail_margins.check(args.root)
    with d.experiment(), torch.cuda.stream(torch.cuda.Stream()):
        ids = job.eden_matrix.make_ids(study.CONFIG, job.TOKENS, False)
        for i, seed in enumerate(study.SEEDS[args.shard :: 2]):
            for arm in list(d.SYNC)[:: 1 - 2 * (i ^ args.shard)]:
                run(args.root, seed, arm, ids)
