"""Initialize LayerScale once to equalize branch RMS on the first training batch."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from . import train_nvfp4_tail as job

ARMS = {
    "match": job.P("", "nv", 0, "scale"),
    "match32": job.P("", "nv", 0, "scale", True),
}
BUILD = job.tail.build


def source():
    return sha256(Path(__file__).read_bytes()).hexdigest()


@torch.no_grad()
def calibrate(model, ids):
    target = 0.02 / (2 * len(model.layers)) ** 0.5
    rows = []

    def fit(mod, args):
        x = args[0].float()
        rms = x.square().mean().sqrt()
        gain = target / rms
        mod.weight.fill_(gain)
        rows.append(torch.stack((rms, gain)))

    hooks = []
    try:
        for b in model.layers:
            for post in (b.post_attention_layernorm, b.post_feedforward_layernorm):
                if post.normalize or post.weight is None:
                    raise ValueError("Expected LayerScale")
                hooks.append(post.register_forward_pre_hook(fit))
        model(ids[:, :-1].contiguous())
    finally:
        for h in hooks:
            h.remove()
    checked = job.inspect(model, ids)
    values = [m[0] for layer in checked["rms_max"] for m in layer[:2]]
    if len(rows) != 2 * len(model.layers) or not all(
        abs(v / target - 1) < 0.001 for v in values
    ):
        raise ValueError(("Calibration failed", target, values))
    return {
        "target": target,
        "rms": values,
        "inputs_gains": torch.stack(rows).tolist(),
        "hash": job.digest([ids]),
        "source": source(),
    }


def run(root, seed, names):
    def build(*args):
        model = BUILD(*args)
        calibration.update(calibrate(model, ids[0]))
        return model

    reference = json.loads((root / f"pre-{seed}.json").read_text())
    a = SimpleNamespace(
        depth=reference["depth"], steps=reference["steps"], interval=100
    )
    ids = job.eden_matrix.make_ids(
        SimpleNamespace(batch=8, seq=512, steps=a.steps), job.TOKENS, False
    )
    if (
        reference["source"] != job.source()
        or reference["board"] != job.board()
        or job.digest([ids[: a.steps]]) != reference["tokens"]
    ):
        raise ValueError("Reference changed")
    for name in names:
        path = root / f"{name}-{seed}.json"
        if path.exists():
            raise FileExistsError(path)
        calibration = {}
        with patch.dict(job.POLICIES, ARMS), patch.object(job.tail, "build", build):
            result = job.train(a, name, seed, ids)
        if any(
            result[k] != reference[k] for k in ("matrices", "heldout", "rng", "board")
        ):
            raise ValueError("Changed paired control")
        result["calibration"] = calibration
        with path.open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    a = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    with torch.cuda.stream(torch.cuda.Stream()):
        run(a.root, a.seed, a.arms)
