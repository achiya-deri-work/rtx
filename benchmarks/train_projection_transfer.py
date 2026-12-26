"""Fixed-token transfer study for D512 QKV and O, using rebuilt controls."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

from rtx.experimental_direct_projection import direct_projection

from . import direct_scale_duration as study
from . import grouped_projection_muon as grouped
from . import muon_projection_replay as replay
from . import save_projection_states as saved
from .train_dense_situ import digest, make_training_step


def baseline(x, w):
    o = w.shape[0] == 512
    return direct_projection(
        x,
        w,
        fwd="handoff_4" if o else "projection_wide",
        dw="64x64" if o else "64x128",
        parallel="dw_first",
    )


def run(root, mode, seed):
    label = "mx" if mode == "mx" else "base"
    out = study.path(root / mode, label, seed)
    if out.exists():
        raise FileExistsError(out)
    args, ids = saved.parameters(root / mode, label, saved.TOKENS)
    args.output.mkdir(parents=True, exist_ok=True)
    state = {}

    def setup(*a, **kw):
        factory = kw["optimizer_factory"]

        def make(model, masters):
            opt = replay.capturable(factory(model, masters))
            state.update(model=model, masters=masters, opt=opt)
            return opt

        kw["optimizer_factory"] = make
        step, model, forward, meta = make_training_step(*a, **kw)
        state["runner"] = replay.Replay(step, ids[0])
        return state["runner"], model, forward, meta

    implementation = baseline
    if mode not in ("base", "mx"):
        from .projection_neighbor import project

        def implementation(x, w):
            return project(x, w, mode)

    class Layer(study.train.Projection):
        def forward(self, x):
            if self.mode == "fixed":
                return implementation(x.contiguous(), self.weight)
            return super().forward(x)

    torch.compiler.reset()
    with (
        patch.object(study.train, "make_training_step", setup),
        patch.object(study.train, "Projection", Layer),
        patch.object(study.train, "HiddenMuon", grouped.GroupedHiddenMuon),
    ):
        study.train.run(args, seed, ids)
    data = json.loads(out.read_text())
    runner = state.pop("runner")
    if runner.count != study.STEPS or runner.graph is None:
        raise ValueError("Incomplete replay")
    study.checked(
        data,
        study.NAME,
        "muon",
        study.arm(label),
        seed,
        steps=study.STEPS,
        mlp_arm="fixed",
    )
    data.update(
        strategy=mode,
        digest=study.source(),
        board_hash=saved.board(),
        rng_hash=digest([torch.cuda.get_rng_state()]),
        state_hash=digest(replay.state_tensors(**state)),
        train_script=sha256(Path(__file__).read_bytes()).hexdigest(),
        warmup=runner.warmup,
        replays=runner.count - runner.warmup,
    )
    out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print("COMPLETED", mode, seed, data["records"][-1]["native"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--modes", nargs="+", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[711, 712, 713, 714])
    a = p.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    with saved.recipe(), torch.cuda.stream(torch.cuda.Stream()):
        for i, seed in enumerate(a.seeds):
            for mode in a.modes if i % 2 == 0 else reversed(a.modes):
                run(a.root, mode, seed)
