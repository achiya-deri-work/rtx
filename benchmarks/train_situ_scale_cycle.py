"""Vary the E4M3 grid phase of just the routed weight banks on E128."""

import argparse
import gc
from pathlib import Path
from unittest.mock import patch

import torch
from torch._inductor import config

from rtx import experimental_situ_step as step

from . import train_situ_h128_learning as base
from . import train_situ_projection_rng as inline

control = inline.control
ROOT = Path("docs/nvfp4_goal/scale_cycle")
OFFSETS = (4, -2, 2, -3, 3, -1, 1, -4)
WARM = 100


def table(device):
    return torch.tensor(
        [[1, 1 + i / 64, 1, 1 - i / 64] for i in OFFSETS] + [[1] * 4],
        device=device,
        dtype=torch.float32,
    )


def select(step_count, grid, phase):
    idx = ((step_count.long() - WARM) % len(OFFSETS)).view(1)
    idx = torch.where(step_count < WARM, len(OFFSETS), idx)
    torch.index_select(grid, 0, idx, out=phase)


def paths(opt, seed):
    return (
        control.ROOT / opt / f"mx{seed}.json",
        inline.ROOT / opt / f"inline{seed}.json",
    )


def trial(opt, seed):
    a = control.configuration(opt, control.study.load(control.REFERENCE))
    a.seed = seed
    ids = control.stream(a, seed)
    mp, np = paths(opt, seed)
    mx, nv = map(control.study.load, (mp, np))
    control.match(mx, nv)
    assert nv["device"] == str(torch.cuda.get_device_properties(0).uuid)
    assert nv["torch"] == str(torch.__version__)
    assert nv["data"] == control.digest([ids[: control.STEPS]])
    assert nv["validation"] == control.digest([ids[control.LIMIT :]])
    assert a.share_input == "codes"
    grid = table(ids.device)
    phase = torch.ones((1, 4), device=ids.device)
    peaks = step._bank_peaks
    update = base.Arm.update
    rewrite = inline.TrainingSeeds(inline.ROLES)
    checks = []

    def scaled(*args):
        r, ones, factors, shared = peaks(*args)
        return r, ones, factors * phase[0], shared

    def run(arm, batch):
        select(arm.opt.step, grid, phase)
        return update(arm, batch)

    def validate_prefix(live):
        assert live.init == nv["init"]
        assert live.history[:WARM] == nv["history"][:WARM]
        assert live.history[WARM] != nv["history"][WARM]

    def prefix(args, arm, live):
        assert arm == "publish" and args.seed == seed
        validate_prefix(live)

    class Training(base.Training):
        def read(self, kind, refstep):
            cursor = self.live.cursor
            expected = (
                (cursor - WARM - 1) % len(OFFSETS) if cursor > WARM else len(OFFSETS)
            )
            assert torch.equal(phase[0], grid[expected])
            checks.append([cursor, expected])
            phase.fill_(1)
            super().read(kind, refstep)
            if cursor == WARM:
                assert self.live.history == nv["history"][:WARM]
                for key in ("bf16", "native"):
                    assert self.fixed[0][key] == nv["fixed"][0][key]
            else:
                validate_prefix(self.live)

    with (
        control.study.scale.wide_repair_plans(),
        config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False),
        patch.object(step, "_bank_peaks", scaled),
        patch.object(base.Arm, "update", run),
        patch.object(base, "ensure_prefix", prefix),
    ):
        trainer = Training(a, "publish", ids, mx)
        assert all(rewrite.counts[k] == 4 for k in inline.ROLES)
        assert rewrite.counts["bytes"] == inline.REMOVED
        doc = trainer.run()
        control.match(mx, doc)
        assert doc["consumed"] == control.digest([ids[: doc["step"]]])
        doc.update(
            recipe="cycle",
            checks=checks,
            offsets=list(OFFSETS),
            study=control.signature(ROOT / "protocol.md"),
            source=control.signature(Path(__file__)),
            mx=control.signature(mp),
            nv=control.signature(np),
            counts=dict(rewrite.counts),
        )
        return doc


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=("adamw", "muon"))
    p.add_argument("out", type=Path)
    p.add_argument(
        "--seeds", type=int, nargs="+", default=control.SEEDS, choices=control.SEEDS
    )
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    control.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=48),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        for seed in args.seeds:
            dest = args.out / f"{args.opt}{seed}.json"
            if dest.exists():
                raise FileExistsError(dest)
            gc.collect()
            torch.cuda.empty_cache()
            print("start", args.opt, seed, flush=True)
            control.write(dest, trial(args.opt, seed))
