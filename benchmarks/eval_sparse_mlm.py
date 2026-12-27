"""Score final sparse MLM checkpoints on unseen documents, grouped 15 per routing pool."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from benchmarks.sparse_mlm_report import compare, read
from benchmarks.train_byte_attention import IGNORE, MASK, SEP, examples
from benchmarks.train_decoder import _atomic_json, _sha256
from benchmarks.train_moe_precision import windows
from benchmarks.train_sparse_mlm import (
    FORMATS,
    LENGTH,
    TOKENS,
    D,
    E,
    Encoder,
    H,
    configure_sequence_transport,
    configure_wide_qb,
    configure_qkv,
    configure_swiglu_pack,
    fingerprint,
)


def heldout(data, cfg):
    # The regular validation protocol uses contiguous long-document windows.
    # Exclude those documents entirely here, then sample one segment per document.
    _, validation = windows(data, 1, 32, cfg["seed"], tokens=TOKENS)
    validate = []
    for i, o in enumerate(validation):
        v = examples(
            data[o : o + TOKENS],
            LENGTH,
            mlm=True,
            seed=901 + i,
            rate=0.15,
            evaluation=True,
        )
        validate.extend((*v[:3], v[3][: 1 + TOKENS // LENGTH]))
    if fingerprint(validate) != cfg["validation"]:
        raise ValueError("Expected the recorded 32-window validation split")
    first = len(data) - 2_000_000
    while data[first - 1] != SEP:
        first -= 1
    ends = np.flatnonzero(data[first:] == SEP) + first
    excluded = set(np.searchsorted(ends, validation))
    rng = np.random.default_rng(1647)
    segments = []
    start = first
    for i, end in enumerate(ends):
        if i not in excluded and end - start >= LENGTH:
            offset = int(rng.integers(start, end - LENGTH + 1))
            segments.append(offset)
        start = int(end + 1)
    rng.shuffle(segments)
    size = TOKENS // LENGTH
    for j in range(len(segments) // size):
        chunk = np.concatenate(
            [data[k : k + LENGTH] for k in segments[j * size : (j + 1) * size]]
        )
        if SEP in chunk:
            raise ValueError("Segment crossed document boundary")
        ids, labels, *_ = examples(
            chunk, LENGTH, mlm=True, seed=33189 + j, rate=0.15, evaluation=True
        )
        yield ids, labels


def bf16_experts(model, ids):
    x = model.token_inputs(ids)
    tables = model.attention_inputs(ids)
    for b in model.blocks:
        x = b.attention(x, *tables)
        z = b.mid(x.float()).bfloat16()
        idx, w, inv = b.route(z)
        g, u = torch.bmm(z[idx], b.gu.view(E, 2 * H, D).mT).float().chunk(2, -1)
        h = (
            F.silu(g) * u
            if b.activation == "silu"
            else 4 * torch.tanh(g / 4) * torch.sigmoid(g) * (25 * torch.tanh(u / 25))
        )
        out = torch.bmm(h.bfloat16(), b.down.view(E, D, H).mT)
        y = (out.view(-1, D)[inv].float() * w.flatten()[inv][..., None]).sum(1)
        x = x + b.expert_output(y).bfloat16()
    return F.linear(
        model.output_proj(model.norm(x.float()).bfloat16()), model.classifier_weight().bfloat16()
    ).float()


@torch.no_grad()
def evaluate(root, corpus, single=None):
    if single is None:
        logs, status = compare(root)
    else:
        logs = {single: read(root, single)}
        done = json.loads((root / single / "done.json").read_text())
        recipe, history = logs[single]
        if (
            recipe["arm"] != single
            or recipe["forward"] != FORMATS[single]
            or done["steps"] != recipe["steps"]
            or done["stream"] != history[done["steps"]]["stream"]
        ):
            raise ValueError("Need complete matching training records")
        status = {single: {"status": "complete"}}
    cfg = next(iter(logs.values()))[0]
    if _sha256(corpus) != cfg["corpus_sha256"]:
        raise ValueError("Corpus mismatch")
    batches = list(heldout(np.load(corpus, mmap_mode="r"), cfg))
    result = {
        "documents": len(batches) * TOKENS // LENGTH,
        "stream": fingerprint(t for pair in batches for t in pair),
    }
    for arm, (recipe, history) in logs.items():
        if status[arm]["status"] != "complete":
            raise RuntimeError("Need final checkpoints")
        ckpt = torch.load(
            root / arm / "latest.pt", map_location="cpu", weights_only=True, mmap=True
        )
        if (
            json.loads(json.dumps(ckpt["config"])) != recipe
            or ckpt["step"] != recipe["steps"]
            or ckpt["stream"] != history[recipe["steps"]]["stream"]
        ):
            raise ValueError("Final checkpoint mismatch")
        model = Encoder(
            "situ" if arm == "situ" else "silu",
            recipe["forward"],
            attention=recipe.get("attention", "bf16"),
            dense_interfaces=recipe.get("dense_interfaces", False),
            interface_study=recipe.get("interface_study"),
            residual_k=recipe.get("residual_k"),
            moe_group64_k=recipe.get("moe_group64_k"),
        )
        model.load_state_dict(ckpt["model"])
        model.cuda().eval()
        configure_qkv(
            model, recipe.get("qkv", "bf16"), warp_norm=recipe.get("warp_norm", False)
        )
        configure_swiglu_pack(model, recipe.get("swiglu_pack", "separate"))
        if (recipe.get("qb_backend") == "native_warp_wide"
                or recipe.get("execution") in ("wide", "compact")):
            configure_wide_qb(model)
        if "sinkhorn_tokens" in recipe:
            group = configure_sequence_transport(model, recipe["sinkhorn_tokens"])
            if group != recipe["assignment_sequences"]:
                raise ValueError("Checkpoint assignment group mismatch")
        for block in model.blocks:
            block.rms_pack = recipe.get("rms_pack", False)
        if recipe.get("outer_scales") == "hybrid":
            from benchmarks.sparse_outer import prepare_evaluation

            prepare_evaluation(model, weight_pack=recipe.get("weight_pack", "forward"))
        for name in dict.fromkeys([recipe["forward"], "bf16"]):
            rows = []
            for ids, labels in batches:
                ids, labels = ids.cuda(), labels.cuda()
                logits = (
                    model(ids, None, None)
                    if name == recipe["forward"]
                    else bf16_experts(model, ids)
                )
                loss = F.cross_entropy(logits, labels, reduction="sum")
                rows.append(
                    torch.stack(
                        [
                            loss / math.log(2),
                            (logits.argmax(-1) == labels).sum(),
                            (labels != IGNORE).sum(),
                        ]
                    )
                )
            values = torch.stack(rows).cpu().double()
            bits, hits, n = values.sum(0).tolist()
            score = {"bits": bits / n, "accuracy": hits / n, "targets": int(n)}
            print(arm, name, score)
            result[arm + "_" + name] = {**score, "pools": values.tolist()}
    _atomic_json(
        root / (f"holdout_{single}.json" if single else "holdout.json"), result
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument(
        "--corpus", type=Path, default=Path("training_data/byte150/fineweb.npy")
    )
    p.add_argument("--arm", choices=list(FORMATS))
    args = p.parse_args()
    evaluate(args.root, args.corpus, args.arm)
