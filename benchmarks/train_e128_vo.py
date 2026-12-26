"""E128 fixed-token O/V weight-gradient factorial on the archived masked-byte task."""

import argparse
import gc
import json
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

from . import report_projection_dy as prior
from . import trace_masked_e128 as probe
from .e32_masked import score
from .masked_precision_tail import additional_holdout

train, job, packed = probe.train, probe.job, probe.packed
RULES = {
    "o_dw": (False, True, False),
    "v_dw": (False, False, True),
    "ov_dw": (False, True, True),
}


def run(board, seed, out, keys):
    a, ids, ref, meta = probe.archive.inputs(board, seed)
    path = prior.ROOT / f"{a.opt}{seed}.json"
    control = json.loads(path.read_bytes())
    prior.verify(control, "E128", a.opt, seed, ref)
    assert control["archive"] == meta["log_sha256"]
    held = ids[a.steps :]
    extra, window = additional_holdout(a)
    assert window == control["extra"]
    source = {
        p.name: prior.digest(p)
        for p in map(Path, (__file__, probe.__file__, train.__file__))
    }
    with packed.test.setup(a.opt):
        target = job.build(a, "mx")
        assert job.digest(target.parameters()) == meta["init"]
        evaluate = job.objective(target, score)
        for key in keys:
            dest = out / f"{a.opt}{seed}_{key}.json"
            if dest.exists():
                raise FileExistsError(dest)
            flags = RULES[key]

            def build(args, mode, flags=flags):
                model = probe.build(args, mode)
                model.switch.copy_(torch.tensor(flags, device="cuda"))
                return model

            print("starting", a.opt, seed, key, flush=True)
            with patch.object(job, "build", build):
                arm = packed.create(a, ids, "grouped")
            assert arm.init == ref["init"] and arm.replay.graph is not None
            assert arm.history[0][:2] == ref["history"]["B"][0][:2]
            assert arm.history[0][2] != ref["history"]["B"][0][2]
            checks = []
            for step in prior.STEPS:
                while arm.cursor < step:
                    arm.advance(min(93, step - arm.cursor))
                    train.audit.check(arm)
                train.audit.check(arm)
                assert tuple(arm.model.switch.tolist()) == flags
                native = train.audit.measure(arm.fn, held)
                packed.previous.copy_model(arm, target)
                common = train.audit.measure(evaluate, held)
                checks.append({"step": step, "native": native, "common": common})
                print(a.opt, seed, key, step, native, common, flush=True)
            assert arm.cursor == a.steps == 1500 and not arm.opt.repaired
            assert all(
                t.isfinite().all() for t in packed.test.state.named(arm).values()
            )
            final = {
                "native": train.audit.measure(arm.fn, extra),
                "common": train.audit.measure(evaluate, extra),
            }
            assert torch.equal(arm.rng, torch.cuda.get_rng_state())
            rng = sha256(arm.rng.numpy()).hexdigest()
            assert rng == control["final"]["nv"]["rng"]
            result = {
                "meta": meta,
                "control": prior.digest(path),
                "extra": window,
                "key": key,
                "flags": flags,
                "source": source,
                "history": arm.history,
                "checks": checks,
                "final": final,
                "rng": rng,
                "repairs": arm.opt.repaired,
            }
            with dest.open("x") as stream:
                json.dump(result, stream, allow_nan=False)
            print("final", a.opt, seed, key, final, flush=True)
            del arm
            gc.collect()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    p.add_argument("out", type=Path)
    p.add_argument(
        "--seeds", type=int, nargs="+", choices=train.SEEDS, default=train.SEEDS
    )
    p.add_argument("--keys", nargs="+", choices=RULES, default=list(RULES))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    train.control.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        for seed in args.seeds:
            run(args.board, seed, args.out, args.keys)
