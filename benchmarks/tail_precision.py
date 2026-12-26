"""Full MXFP8 control and crossed SiTU / projection ablations on the prenorm recipe."""

import argparse
import json
import time
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from . import tail_grid
from . import train_eden_projection as layers
from . import train_nvfp4_tail as job

ROOT = job.OUT / "precision"
SEEDS = (713, 714, 715, 716)
CONFIG = SimpleNamespace(depth=16, batch=8, seq=512, steps=3000, interval=100)
# (attention projection, SiTU) precision for both directions
ARMS = {
    "mx": ("mx", "mx"),
    "pre": ("nv", "nv"),
    "nv_proj": ("nv", "mx"),
    "nv_situ": ("mx", "nv"),
}


def source():
    h = sha256(job.source().encode())
    for path in [
        Path(__file__),
        Path(tail_grid.__file__),
        Path("rtx/fp8.py"),
        Path("rtx/experimental_mxfp8_glu.py"),
        Path("rtx/kernels/eden_projection.py"),
    ]:
        h.update(path.read_bytes())
    return h.hexdigest()


def build(arm, depth, seed, device="cuda"):
    return _configure(job.tail.build(job.P(), depth, seed, device), arm)


def _configure(model, arm):
    proj, mlp = ARMS[arm]
    for layer in model.layers:
        att = layer.self_attn
        if proj == "mx":
            for name in ("qkv_proj", "out_proj"):
                setattr(
                    att,
                    name,
                    layers.Projection(
                        getattr(att, name), "mx", stack=True, tokens=4096
                    ),
                )
        if mlp == "mx":
            layer.mlp = layers.StackSiTU(layer.mlp.source, "mx")
    return model


def common(model, enabled):
    for layer in model.layers:
        for module in (layer.self_attn.qkv_proj, layer.self_attn.out_proj):
            if isinstance(module, layers.Projection):
                module.mode = "bf16" if enabled else "mx"
            else:
                module.common = enabled
        layer.mlp.mode = (
            "bf16"
            if enabled
            else ("fixed" if isinstance(layer.mlp, job.tail.MLP) else "mx")
        )


@contextmanager
def recipe():
    policies = {name: job.P() for name in ARMS}
    original = job.tail.build

    def create(policy, *args, **kw):
        arm = next(name for name, p in policies.items() if policy is p)
        return _configure(original(policy, *args, **kw), arm)

    with (
        patch.dict(job.POLICIES, policies),
        patch.object(job.tail, "build", create),
        patch.object(job.tail, "common", common),
    ):
        yield


def read(root, arm, seed):
    path = root / f"{arm}-{seed}.json"
    r = json.loads(path.read_text())
    if (
        r["name"],
        r["seed"],
        r["source"],
        r["worker"],
        tuple(r["families"]),
        r["depth"],
        r["steps"],
        r["warm"],
    ) != (arm, seed, job.source(), source(), ARMS[arm], 16, 3000, 300):
        raise ValueError(("Unmatched recipe", path))
    if [t["step"] for t in r["records"]] != list(range(0, 3001, 100)):
        raise ValueError(path)
    return r


def match(r, ref):
    for k in (
        "seed",
        "init",
        "matrices",
        "tokens",
        "heldout",
        "board",
        "torch",
        "steps",
        "depth",
        "warm",
        "lr",
        "start",
        "sigma",
        "policy",
    ):
        if ref[k] != r[k]:
            raise ValueError(("Unmatched", k))
    if ref["records"][0]["common"] != r["records"][0]["common"]:
        raise ValueError("Unmatched BF16 readout")


def train(root, seed, arm, ids):
    path = root / f"{arm}-{seed}.json"
    if path.exists():
        if read(root, arm, seed)["board"] != job.board():
            raise ValueError("Changed board")
        return
    if arm != "mx":
        from .tail_margins import check

        check(root)
    start = time.monotonic()
    with recipe():
        r = job.train(CONFIG, arm, seed, ids)
    r.update(worker=source(), families=ARMS[arm], elapsed=time.monotonic() - start)
    if arm != "mx":
        match(r, read(root, "mx", seed))
    if seed in (713, 714):
        prior = (job.OUT / "long" / f"pre-{seed}.json").read_bytes()
        old = json.loads(prior)
        match(r, old)
        r["prior"] = sha256(prior).hexdigest()
        if arm == "pre":
            r["prior_reproduced"] = all(
                r[k] == old[k] for k in ("final", "rng")
            ) and all(
                all(v == b[k] for k, v in a.items() if k != "seconds")
                for a, b in zip(r["records"], old["records"], strict=True)
            )
    with path.open("x") as f:
        json.dump(r, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shard", type=int, choices=(0, 1), required=True)
    p.add_argument("--arms", choices=ARMS, nargs="+", required=True)
    p.add_argument("--root", type=Path, default=ROOT)
    a = p.parse_args()
    a.root.mkdir(exist_ok=True, parents=True)
    tail_grid.setup()
    with torch.cuda.stream(torch.cuda.Stream()):
        ids = job.eden_matrix.make_ids(CONFIG, job.TOKENS, False)
        for seed in SEEDS[a.shard :: 2]:
            for arm in a.arms:
                train(a.root, seed, arm, ids)
