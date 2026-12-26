"""Train E128 with per-head O and per-head QKV Muon using paired controls."""

import argparse
import gc
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch
from torch._inductor import config

from . import situ_output_heads as heads
from . import train_situ_average as data
from . import train_situ_h128_learning as loop

inline = data.inline
control = data.control
ROOT = inline.ROOT / "output_heads"
PLANS = (((712, False), (712, True)), ((711, True), (713, True)))


def stamp():
    return {
        p.name: control.signature(p)
        for p in (
            ROOT / "protocol.md",
            Path(__file__),
            Path(heads.__file__),
            Path(heads.dense.__file__),
            Path(loop.__file__),
            Path(data.study.job.__file__),
            Path(inline.__file__),
        )
    }


def check_history(history, ref, split):
    assert history[0] == ref["history"][0]
    if split:
        assert history[1] != ref["history"][1]
    else:
        n = min(len(history), len(ref["history"]))
        assert history[:n] == ref["history"][:n]


def trial(seed, split, key, mx):
    ref_path = data.reference("muon", key, seed)
    ref = control.study.load(ref_path)
    a = control.configuration("muon", control.study.load(control.REFERENCE))
    a.seed = seed
    a.study = ROOT
    ids = control.stream(a, seed)
    assert ref["torch"] == str(torch.__version__)
    assert ref["data"] == control.digest([ids[:3000]])
    assert ref["validation"] == control.digest([ids[control.LIMIT :]])
    device = str(torch.cuda.get_device_properties(0).uuid)
    assert (device == ref["device"]) == (seed != 712)
    rewrite = inline.TrainingSeeds(inline.ROLES)

    def prefix(args, which, arm):
        assert args is a and which == arm.key and arm.init == ref["init"]
        check_history(arm.history, ref, split)

    with (
        config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False),
        heads.split() if split else nullcontext(),
        patch.object(loop, "ensure_prefix", prefix),
    ):
        trainer = control.Training(a, "publish" if key == "nv" else "mx", ids, mx)
        arm = trainer.live
        prefix(a, arm.key, arm)
        expected = {id(layer.self_attn.out_proj.weight) for layer in arm.model.layers}
        actual = {
            id(p)
            for rows, parts in arm.opt.dense_plan
            for p, _, _ in parts
            if p.shape == (rows, rows)
        }
        assert actual == expected and len(actual) == 4
        assert all(rewrite.counts[k] == (4 if key == "nv" else 0) for k in inline.ROLES)
        assert rewrite.counts["bytes"] == (inline.REMOVED if key == "nv" else 0)
        counts = dict(rewrite.counts)
        read = trainer.read
        rng = []

        def checkpoint(kind, refstep):
            if kind == "fixed" and refstep == 3000:
                rng.append(control.digest([arm.rng]))
            read(kind, refstep)

        with patch.object(trainer, "read", checkpoint):
            record = trainer.run()
        assert len(rng) == 1
        assert counts == dict(rewrite.counts)
        assert record["zero"] == ref["zero"] and arm.init == ref["init"]
        assert record["consumed"] == control.digest([ids[: record["step"]]])
        check_history(record["history"], ref, split)
        if not split:
            for r, old in zip(record["fixed"], ref["fixed"], strict=True):
                assert all(r[k] == old[k] for k in ("step", "native", "bf16"))
        if mx:
            control.match(mx, record)
        record.update(
            split=split,
            counts=counts,
            source=stamp(),
            base=control.signature(ref_path),
            rng3000=rng[0],
        )
        return record


def path(folder, seed, split, key):
    return folder / f"{'heads' if split else 'whole'}_{key}_{seed}.json"


def run(board, folder):
    folder.mkdir(parents=True, exist_ok=True)
    with control.study.scale.wide_repair_plans():
        for seed, split in PLANS[board]:
            mx = None
            for key in ("mx", "nv"):
                dest = path(folder, seed, split, key)
                if dest.exists():
                    result = control.study.load(dest)
                    assert result["source"] == stamp() and result["device"] == str(
                        torch.cuda.get_device_properties(0).uuid
                    )
                    assert (result["seed"], result["split"], result["arm"]) == (
                        seed,
                        split,
                        "mx" if key == "mx" else "publish",
                    )
                else:
                    print("start", seed, split, key, flush=True)
                    gc.collect()
                    torch.cuda.empty_cache()
                    torch._dynamo.reset()
                    result = trial(seed, split, key, mx)
                    control.write(dest, result)
                    print("saved", dest, flush=True)
                if key == "mx":
                    mx = result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("board", type=int, choices=(0, 1))
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    control.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=48),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        run(args.board, args.out)
