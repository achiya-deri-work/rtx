"""Train E32 backward interventions from scratch under the archived byte masks."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from . import masked_e32_gradients as study
from .masked_precision_tail import additional_holdout

KEYS = ("mx", "nv", "all", "routed_dw", "dw", "dx", "out_dx", "route")


@torch.no_grad()
def reset_mx(mx, a, ids, ref):
    initial = study.job.build(a, "mx")
    mx.rng = torch.cuda.get_rng_state()
    mx.init = study.job.digest(initial.parameters())
    assert mx.init == ref["init"]
    mx.model.load_state_dict(initial.state_dict(), strict=True)
    study.job.equal(initial.parameters(), mx.model.parameters())
    opt = mx.opt
    opt.step.zero_()
    for t in opt.tensors:
        t.zero_()
    for p, m in opt.ordinary:
        m.copy_(p)
        for buf in opt.adam.state[m].values():
            buf.zero_()
    for p, m, *_ in (*opt.embedded, *opt.banks):
        m.copy_(p)
    mx.cursor = 0
    mx.ids = ids
    mx.history.clear()


def common(mx, nv, batches):
    # No other graph uses the training state while the MX readout is borrowed.
    names = dict(mx.model.named_parameters())
    other = dict(nv.model.named_parameters())
    assert names.keys() == other.keys()
    old = {name: w.detach().clone() for name, w in names.items()}
    try:
        with torch.no_grad():
            for name, p in names.items():
                p.copy_(other[name])
        return mx.check(batches)
    finally:
        with torch.no_grad():
            for name, p in names.items():
                p.copy_(old[name])
        study.job.equal(names.values(), old.values())


def train(mx, nv, a, ids, ref, key, trace, extra):
    arm = mx if key == "mx" else nv
    if key == "mx":
        reset_mx(mx, a, ids, ref)
    else:
        study.reset(nv, a, ids, ref)
        study.select(nv, key)
    history = []
    held = ids[a.steps :]
    for checkpoint in ref["checks"]:
        step = checkpoint["step"]
        while arm.cursor < step:
            arm.advance(min(93, step - arm.cursor))
        if key != "mx":
            assert arm.history[0] == trace["logs"][0][key], key
        if key in ("mx", "nv"):
            assert arm.history == ref["history"][arm.key][:step], (key, step)
        score = arm.check(held)
        mxscore = score if key == "mx" else common(mx, arm, held)
        if key in ("mx", "nv"):
            assert score == checkpoint["validation"][arm.key]
            assert mxscore == checkpoint["common_mx"][arm.key]
        history.append({"step": step, "native": score, "common": mxscore})
    assert arm.cursor == 1500 and torch.isfinite(torch.tensor(arm.history)).all()
    assert torch.stack([t.isfinite().all() for t in arm.opt.state()]).all()
    native = arm.check(extra)
    other = native if key == "mx" else common(mx, arm, extra)
    assert torch.isfinite(torch.tensor([native, other])).all()
    print("eval", a.opt, a.seed, key, native, other, flush=True)
    return {
        "history": arm.history.copy(),
        "checks": history,
        "native": native,
        "common": other,
        "rng": sha256(arm.rng.numpy()).hexdigest(),
    }


def run(board, root, seeds, keys):
    mx = nv = None
    for seed in seeds:
        a, ids, ref, meta = study.archive.inputs(board, seed)
        extra, window = additional_holdout(a)
        tracefile = root / f"{a.opt}{seed}.npz"
        with np.load(tracefile, allow_pickle=False) as f:
            trace = json.loads(f["metadata"].item())
        assert trace["meta"] == meta
        if mx is None:
            mx = study.archive.experiment.DecoderArm(a, "mx", ids)
            assert mx.history == ref["history"]["mx"][:12]
            nv = study.make(a, ids, ref)
        expected = None
        for key in keys:
            path = root / f"learning_{a.opt}{seed}_{key}.json"
            if path.exists():
                raise FileExistsError(path)
            result = train(mx, nv, a, ids, ref, key, trace, extra)
            if key != "mx":
                if expected is None:
                    expected = result["rng"]
                assert result["rng"] == expected
            result.update(
                meta=meta,
                extra=window,
                key=key,
                replay=sha256(tracefile.read_bytes()).hexdigest(),
                source={
                    p.name: sha256(p.read_bytes()).hexdigest()
                    for p in map(Path, (__file__, study.__file__))
                },
            )
            with path.open("x") as stream:
                json.dump(result, stream, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    p.add_argument("root", type=Path)
    p.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        choices=study.archive.SEEDS,
        default=study.archive.SEEDS,
    )
    p.add_argument("--keys", choices=KEYS, nargs="+", default=KEYS)
    args = p.parse_args()
    study.setup()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args.board, args.root, args.seeds, args.keys)
