"""Matched D512 learning and full update timing for directional gradient fits."""

import argparse
import gc
import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch._inductor import config
from torch.utils.cpp_extension import load

from . import report_masked_precision_directions as archive
from . import situ_angle as angle
from . import verify_situ_streams as streams

train = streams.train
timing = streams.timing
KEYS = ("mx", "nn", "nearest", "four_near", "pair", "pair_near", "shift_near")


def grid(key):
    return "nn" if key in KEYS[:3] else key.split("_")[0]


def source():
    return {
        p.name: sha256(p.read_bytes()).hexdigest()
        for p in map(
            Path,
            (
                __file__,
                angle.__file__,
                streams.__file__,
                timing.__file__,
                train.__file__,
                streams.inline.__file__,
            ),
        )
    }


def run(opt, seed):
    control = archive.load_pair(archive.DEFAULT, opt, seed)["nn"][1]
    near = json.loads(
        (streams.audit.DEFAULT / f"{opt}{seed}_nearest.json").read_bytes()
    )
    assert str(torch.cuda.get_device_properties(0).uuid) == control["device"]
    assert control["torch"] == str(torch.__version__)
    a = SimpleNamespace(
        opt=opt,
        seed=seed,
        batch=16,
        seq=512,
        steps=1500,
        masked_bytes=True,
        inline_phases=True,
        plans=json.loads((archive.ROOT / "d512/plans.json").read_bytes()),
        group_dense_muon=opt == "muon",
    )
    a.plans["situ"]["nv"]["adjoint_path"] = "paired_evict"
    ids, _ = train.batches(train.DATA, a)
    held = ids[a.steps :]
    extra, window = streams.study.split.phase.tail.additional_holdout(a)
    assert (
        window == control["extra"] and train.job.digest([held]) == control["validation"]
    )
    assert train.job.digest(ids[: a.steps].split(64)) == control["data"]
    refs = {
        "mx": control["history"]["A"],
        "nn": control["history"]["B"],
        "nearest": near["history"],
    }
    counts = {}

    def make(key):
        rewrite = streams.Rules(
            "nearest" if key == "nearest" or key.endswith("_near") else "nn"
        )
        torch.compiler.reset()
        with (
            angle.use(grid(key)),
            config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False),
        ):
            arm = train.DecoderArm(
                a, "mx" if key == "mx" else "publish", ids, model_factory=train.build
            )
        assert arm.init == control["init"] and arm.replay.graph is not None
        if key != "mx":
            assert (
                rewrite.round.counts["situ"] == 6
                and rewrite.round.counts["projections"] == 12
            )
            assert rewrite.changed == 12 * (key == "nearest" or key.endswith("_near"))
            assert arm.history[0][:2] == refs["nn"][0][:2]
        counts[key] = {**rewrite.round.counts, "changed": rewrite.changed}
        return arm

    final = {}

    def check(arms):
        assert len({a.history[0][2] for a in arms.values()}) == len(KEYS)
        for k, arm in arms.items():
            train.verify(arm, opt)
            if k != "mx":
                assert torch.equal(arm.rng, arms["nn"].rng)
            if k in refs:
                assert arm.history == refs[k][: arm.cursor], (k, arm.cursor)
        step = arms["nn"].cursor
        scores = {k: a.check(held) for k, a in arms.items()}
        index = (step - 12) // 93
        assert scores["nearest"] == near["records"][index]["native"]
        for k, i in (("nn", "B"), ("mx", "A")):
            assert scores[k] == control["records"][index]["native"][i]
        if step == 1500:
            for arm in arms.values():
                assert torch.stack([t.isfinite().all() for t in arm.opt.state()]).all()
            native = {k: a.check(extra) for k, a in arms.items()}
            common = {"mx": native["mx"]}
            for k in KEYS[1:]:
                common[k] = train.common_readout(arms["mx"], arms[k], extra, native)[
                    "publish"
                ]
                assert native[k] == arms[k].check(extra)
            assert (
                native["nearest"] == near["additional"]["native"]
                and common["nearest"] == near["additional"]["common"]
            )
            final.update(
                native=native,
                common=common,
                rng=sha256(arms["nn"].rng.numpy()).hexdigest(),
            )
            assert final["rng"] == near["rng"]
            print(
                "extra",
                opt,
                seed,
                {k: round(v[0], 6) for k, v in native.items()},
                flush=True,
            )
        return scores

    with patch.object(timing, "REPEATS", 93):
        result = timing.interleave(
            KEYS, (seed + train.OPTS.index(opt)) % 2, make, check
        )
    result.update(
        final=final,
        source=source(),
        counts=counts,
        **{
            k: control[k]
            for k in (
                "seed",
                "opt",
                "init",
                "data",
                "device",
                "torch",
                "validation",
                "archive",
                "extra",
            )
        },
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=train.OPTS)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--seeds", type=int, nargs="+", choices=train.SEEDS, default=train.SEEDS
    )
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    load(
        name="rtx_e32_capture",
        sources=[str(Path(__file__).with_name("situ_e32_capture.cpp"))],
        with_cuda=True,
        is_python_module=False,
    )
    train.job.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        for seed in args.seeds:
            path = args.out / f"training_{args.opt}{seed}.json"
            if path.exists():
                raise FileExistsError(path)
            result = run(args.opt, seed)
            with path.open("x") as f:
                json.dump(result, f, allow_nan=False)
            print("saved", path, flush=True)
            gc.collect()
