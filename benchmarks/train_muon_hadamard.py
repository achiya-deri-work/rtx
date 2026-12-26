"""Measure rotation/scale interactions on the deterministic D512 Muon controls."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

from rtx.models.decoder import FP32RMSNorm, QKRMSNorm

from . import muon_hadamard_pack as pack
from . import train_muon_forward as job

ROOT = job.BASE / "hadamard_fit"
MODES = {
    "r128_sr": (128, "sr"),
    "eden": (0, "eden"),
    "r128_46": (128, "46"),
    "sr": (0, "sr"),
    "r128_eden": (128, "eden"),
}


def source():
    h = sha256(job.source().encode())
    for p in [
        Path(__file__),
        Path(pack.__file__),
        *(
            Path("rtx/kernels") / (name + ".py")
            for name in ("nvfp4_rng", "nvfp4_scale_bits", "nvfp4_quant", "mxfp8_saved")
        ),
    ]:
        h.update(p.read_bytes())
    return h.hexdigest()


def schedule(seed):
    rng = torch.Generator().manual_seed(seed + 39112)
    masks = torch.randint(65536, (12, 32), generator=rng, dtype=torch.int32)
    keys = torch.randint(
        2**32, (job.study.STEPS + 1, 12, 2), generator=rng, dtype=torch.int64
    )
    signature = sha256(masks.numpy().tobytes() + keys.numpy().tobytes()).hexdigest()
    return masks, keys, signature


def run(root, mode, seed, report=False):
    nv = job.control(job.ROOT, "base", seed)
    mx = job.control(job.ROOT, "mx", seed)
    size, fit = MODES[mode]
    signs, keys, signature = schedule(seed)
    dest = root / mode
    path = job.study.path(dest / "replay", "base", seed)
    if not report and not path.exists():
        if job.saved.board() != nv["board_hash"]:
            raise ValueError("Wrong device for this seed")
        signs, keys = signs.cuda(), keys.cuda()
        active = keys[0].clone()
        slots = iter(range(12))

        class Layer(job.study.train.Projection):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.slot = next(slots)
                if self.weight.shape != (1536 if self.slot % 2 == 0 else 512, 512):
                    raise ValueError("Unexpected projection order")

            def forward(self, x):
                if self.mode == "bf16":
                    return super().forward(x)
                key = active[self.slot] if self.training else keys[0, self.slot]
                return pack.projection(
                    x.contiguous(), self.weight, signs[self.slot], key, size, fit
                )

        class Optimizer(job.grouped.GroupedHiddenMuon):
            def __init__(self, model, masters):
                for layer in model.layers:
                    if not (
                        isinstance(layer.input_layernorm, FP32RMSNorm)
                        and isinstance(layer.pre_feedforward_layernorm, FP32RMSNorm)
                        and isinstance(layer.self_attn.qk_norm, QKRMSNorm)
                    ):
                        raise TypeError("Expected RMS prenorm and QK norm")
                super().__init__(model, masters)

        class KeyReplay(job.replay.Replay):
            def __call__(self, tokens):
                # Independent Philox keys leave the backward generator untouched.
                if fit == "sr":
                    active.copy_(keys[self.count + 1])
                return super().__call__(tokens)

        with (
            patch.object(job.study.train, "Projection", Layer),
            patch.object(job.study.train, "HiddenMuon", Optimizer),
            patch.object(job.replay, "Replay", KeyReplay),
        ):
            trial = job.replay.run(
                dest, job.HISTORY, "base", seed, job.saved.TOKENS, False, True
            )
        if next(slots, None) is not None or (
            fit == "sr" and not torch.equal(active, keys[-1])
        ):
            raise ValueError("Incomplete forward schedule")
        trial.update(
            strategy=mode,
            rotation=size,
            fit=fit,
            signs_keys=signature,
            fit_source=source(),
        )
        path.write_text(json.dumps(trial, indent=2, allow_nan=False) + "\n")
    r = json.loads(path.read_text())
    job.study.checked(
        r, job.study.NAME, "muon", "fixed", seed, steps=job.study.STEPS, mlp_arm="fixed"
    )
    job.study.match([mx, nv, r])
    if (r["strategy"], r["rotation"], r["fit"], r["signs_keys"], r["fit_source"]) != (
        mode,
        size,
        fit,
        signature,
        source(),
    ):
        raise ValueError("Changed rotation policy")
    for k in (
        "digest",
        "dispatch",
        "script_hash",
        "board_hash",
        "rng_hash",
        "deterministic",
        "fill_uninitialized",
        "warmup",
        "replays",
        "optim_recipe",
    ):
        if r[k] != nv[k]:
            raise ValueError(("Unmatched control", k))
    if r["records"][0]["native"] == nv["records"][0]["native"]:
        raise ValueError("Inactive correction")
    print("CHECKED", mode, seed, r["records"][-1]["native"], flush=True)
    return r


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--shard", type=int, required=True, choices=(0, 1))
    p.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    a = p.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    with job.saved.recipe(), torch.cuda.stream(torch.cuda.Stream()):
        for i, seed in enumerate(job.study.SEEDS[a.shard :: 2]):
            for mode in a.modes if i == a.shard else reversed(a.modes):
                run(a.root, mode, seed)
