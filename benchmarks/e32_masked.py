"""Bidirectional masked bytes for the E32 balanced MoE precision comparison."""

from hashlib import sha256

import numpy as np
import torch
from torch.nn import functional as F

from .eden_matrix import HOLDOUT

MASK = 257
HIDDEN = 77
IGNORE = -100


def corrupt(raw, seed):
    """Hide exactly 77 of 512 bytes per row, independently of byte values."""
    if raw.shape[-1] != 512 or raw.dtype != np.uint16 or raw.max() >= MASK:
        raise ValueError("Expected 512-byte sequences")
    rng = np.random.default_rng(seed)
    out = np.empty((len(raw), 2, *raw.shape[1:]), dtype=np.int64)
    for i, batch in enumerate(raw):
        keys = rng.random(batch.shape)
        positions = np.argpartition(keys, HIDDEN - 1, axis=-1)[:, :HIDDEN]
        mask = np.zeros_like(batch, dtype=bool)
        np.put_along_axis(mask, positions, True, axis=-1)
        out[i, 0] = np.where(mask, MASK, batch.astype(np.int64))
        out[i, 1] = np.where(mask, batch.astype(np.int64), IGNORE)
    return out


def batches(path, args):
    raw = np.load(path, mmap_mode="r")
    size = args.batch * args.seq
    if raw.ndim != 1 or len(raw) < size * (args.steps + HOLDOUT):
        raise ValueError("Need disjoint training and validation windows")
    train = raw[: args.steps * size].reshape(-1, args.batch, args.seq)
    val = raw[-HOLDOUT * size :].reshape(-1, args.batch, args.seq)
    data = np.concatenate([corrupt(train, 8000 + args.seed), corrupt(val, 19873)])
    return torch.from_numpy(data).cuda(), {
        "objective": "bidirectional_masked_bytes",
        "mask": MASK,
        "hidden_per_sequence": HIDDEN,
        "sequence": args.seq,
        "targets_per_step": args.batch * HIDDEN,
        "validation_targets": args.batch * HIDDEN * HOLDOUT,
        "mask_seed": 8000 + args.seed,
        "validation_seed": 19873,
        "train_bytes": sha256(train).hexdigest(),
        "validation_bytes": sha256(val).hexdigest(),
    }


def score(model, batch):
    inputs, labels = batch.unbind(0)
    logits = model(inputs)[..., :MASK].flatten(0, 1).float()
    labels = labels.flatten()
    count = inputs.shape[0] * HIDDEN
    loss = F.cross_entropy(logits, labels, ignore_index=IGNORE, reduction="sum")
    return loss / count, (logits.argmax(1) == labels).sum().float() / count


def common_readout(mx, nv, validation, native):
    """Evaluate NV-trained parameters in the compiled MX arm, then restore it."""
    assert mx.key == "mx" and nv.key == "publish"
    left = dict(mx.model.named_parameters())
    right = dict(nv.model.named_parameters())
    assert left.keys() == right.keys()
    saved = {k: p.detach().clone() for k, p in left.items()}
    try:
        with torch.no_grad():
            for k, p in left.items():
                assert p.shape == right[k].shape and p.dtype == right[k].dtype
                p.copy_(right[k])
        values = mx.check(validation)
        assert torch.isfinite(torch.tensor(values)).all()
    finally:
        with torch.no_grad():
            for k, p in left.items():
                p.copy_(saved[k])
    assert mx.check(validation) == native["mx"]
    return {"mx": native["mx"], "publish": values}
