"""3,000 updates with forward-only projection changes against deterministic controls."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

from rtx.models.decoder import FP32RMSNorm, QKRMSNorm

from . import direct_scale_duration as study
from . import grouped_projection_muon as grouped
from . import muon_forward_correction as correction
from . import muon_projection_replay as replay
from . import save_projection_states as saved

BASE = Path("docs/nvfp4_goal/projection_direct")
HISTORY = BASE / "duration"
ROOT = BASE / "forward_correction"


def source():
    h = sha256(study.source().encode())
    for src in (
        __file__,
        correction.__file__,
        grouped.__file__,
        replay.__file__,
        Path(__file__).with_name("eden_qkv_source.py"),
    ):
        h.update(Path(src).read_bytes())
    return h.hexdigest()


def control(root, mode, seed):
    folder = BASE / "muon_replay" if seed in (711, 712) else root / "controls"
    return replay.run(folder, HISTORY, mode, seed, None, True, True)


def train(root, mode, seed, report=False):
    nv = control(root, "base", seed)
    mx = control(root, "mx", seed)
    study.match([nv, mx])
    dest = root / mode
    path = study.path(dest / "replay", "base", seed)
    if not report and not path.exists():
        if saved.board() != nv["board_hash"] or mode not in correction.MODES:
            raise ValueError("Mismatched board or arm")

        class Layer(study.train.Projection):
            def forward(self, x):
                if self.mode == "bf16":
                    return super().forward(x)
                return correction.projection(x.contiguous(), self.weight, mode)

        class Optimizer(grouped.GroupedHiddenMuon):
            def __init__(self, model, masters):
                for block in model.layers:
                    if not (
                        isinstance(block.input_layernorm, FP32RMSNorm)
                        and isinstance(block.pre_feedforward_layernorm, FP32RMSNorm)
                        and isinstance(block.self_attn.qk_norm, QKRMSNorm)
                        and isinstance(block.self_attn.qkv_proj, Layer)
                        and isinstance(block.self_attn.out_proj, Layer)
                    ):
                        raise TypeError(
                            "Expected both prenorms, QK norm, and both corrected projections"
                        )
                super().__init__(model, masters)

        with (
            patch.object(study.train, "Projection", Layer),
            patch.object(study.train, "HiddenMuon", Optimizer),
        ):
            run = replay.run(dest, HISTORY, "base", seed, saved.TOKENS, False, True)
        run.update(
            correction=mode, correction_source=source(), strategy="corrected_" + mode
        )
        path.write_text(json.dumps(run, indent=2, allow_nan=False) + "\n")
    run = json.loads(path.read_text())
    study.checked(
        run, study.NAME, "muon", "fixed", seed, steps=study.STEPS, mlp_arm="fixed"
    )
    study.match([nv, mx, run])
    if (
        run["correction"] != mode
        or run["correction_source"] != source()
        or run["strategy"] != "corrected_" + mode
    ):
        raise ValueError("Changed correction")
    for key in (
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
        if run[key] != nv[key]:
            raise ValueError(("Unmatched NVFP4 control", key))
    if run["records"][0]["native"] == nv["records"][0]["native"]:
        raise ValueError("Intervention inactive")
    print("CHECKED", mode, seed, run["records"][-1]["native"], flush=True)
    return run


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shard", type=int, required=True, choices=(0, 1))
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument(
        "--modes",
        nargs="+",
        choices=correction.MODES,
        default=("both", "gain", "weight", "mean"),
    )
    a = p.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    with saved.recipe(), torch.cuda.stream(torch.cuda.Stream()):
        for i, seed in enumerate(study.SEEDS[a.shard :: 2]):
            for mode in a.modes if (i == a.shard) else reversed(a.modes):
                train(a.root, mode, seed)
