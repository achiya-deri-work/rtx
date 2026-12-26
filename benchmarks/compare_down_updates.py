"""Complete D512 updates with original versus reconstructed SiTU activation."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.utils.cpp_extension import load

from . import compare_masked_updates as timing
from . import masked_down_source as study
from . import report_partner_source as report

train = study.train
OPTIONS = ("mx", "nn", "z", "full")


def run(opt, root):
    ref = report.training(root, opt, 741, down=True)
    ref["mx"] = report.audit.phase.load_pair(report.audit.phase.DEFAULT, opt, 741)[
        "mm"
    ][1]
    archive = ref["mx"]
    assert archive["device"] == str(torch.cuda.get_device_properties(0).uuid)
    assert archive["torch"] == str(torch.__version__)
    ref["mx"] = {"history": archive["history"]["A"]}
    a = SimpleNamespace(
        opt=opt,
        seed=741,
        batch=16,
        seq=512,
        steps=1500,
        masked_bytes=True,
        inline_phases=True,
        plans=json.loads((study.trace.phase.ROOT / "d512" / "plans.json").read_bytes()),
        group_dense_muon=opt == "muon",
    )
    ids, _ = train.batches(train.DATA, a)
    held = ids[a.steps :]
    assert train.job.digest(ids[: a.steps].split(64)) == archive["data"]
    assert train.job.digest([held]) == archive["validation"]

    def create(key):
        a.grad = key
        arm = train.DecoderArm(
            a,
            "mx" if key == "mx" else "publish",
            ids,
            model_factory=train.build if key == "mx" else study.parent.build,
        )
        assert arm.init == archive["init"]
        return arm

    def check(arms):
        for key, arm in arms.items():
            train.verify(arm, opt)
            assert arm.history == ref[key]["history"][: arm.cursor], (arm.cursor, key)
            if key != "mx":
                assert torch.equal(arm.rng, arms["nn"].rng)
            if arm.cursor == 12 + 16 * timing.REPEATS:
                assert torch.stack([t.isfinite().all() for t in arm.opt.state()]).all()
        return {k: t.check(held) for k, t in arms.items()}

    result = timing.interleave(OPTIONS, opt == "adamw", create, check)
    result.update(
        opt=opt,
        seed=741,
        device=archive["device"],
        torch=archive["torch"],
        init=archive["init"],
        data=archive["data"],
        source={
            **study.hashes(),
            **{
                p.name: sha256(p.read_bytes()).hexdigest()
                for p in map(Path, (__file__, timing.__file__))
            },
        },
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=train.OPTS)
    p.add_argument("root", type=Path)
    p.add_argument("path", type=Path)
    args = p.parse_args()
    load(
        name="rtx_e32_capture",
        sources=[str(Path(__file__).with_name("situ_e32_capture.cpp"))],
        with_cuda=True,
        is_python_module=False,
    )
    train.job.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
        study.src.study(),
        patch.object(study.parent, "source", study.src),
    ):
        data = run(args.opt, args.root)
    with args.path.open("x") as f:
        json.dump(data, f, allow_nan=False)
