"""Train isolated QKV and O backward interventions and verify the first update."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import torch

from . import learn_masked_e32_gradients as prior
from . import masked_e32_periods as periods

study = prior.study
KEYS = ("qkv", "out")


def flags(key):
    if key not in KEYS:
        raise ValueError(key)
    return [s in (key + "_dx", key + "_dw") for s in study.SITES]


def single(mx, nv, a, ids, ref, key, extra, base):
    study.reset(nv, a, ids, ref)
    nv.model.switch.copy_(torch.tensor(flags(key), device="cuda"))
    held = ids[a.steps :]
    scores = []
    for checkpoint in ref["checks"]:
        step = checkpoint["step"]
        while nv.cursor < step:
            nv.advance(min(step - nv.cursor, 93))
        assert nv.history[0][:2] == base["history"][0][:2]
        scores.append(
            {
                "step": step,
                "native": nv.check(held),
                "common": prior.common(mx, nv, held),
            }
        )
    assert nv.cursor == 1500 and torch.tensor(nv.history).isfinite().all()
    assert torch.stack([t.isfinite().all() for t in study.state(nv)]).all()
    native = nv.check(extra)
    common = prior.common(mx, nv, extra)
    rng = sha256(nv.rng.numpy()).hexdigest()
    assert rng == base["rng"]
    print(a.opt, a.seed, key, native, common, flush=True)
    return {
        "history": nv.history.copy(),
        "checks": scores,
        "native": native,
        "common": common,
        "rng": rng,
        "flags": flags(key),
    }


def run(board, out):
    out.mkdir(exist_ok=True, parents=True)
    nv = None
    for seed in study.archive.SEEDS:
        a, ids, ref, meta = study.archive.inputs(board, seed)
        extra, window = prior.additional_holdout(a)
        base = json.loads(
            (periods.ROOT / f"learning_{a.opt}{seed}_nv.json").read_bytes()
        )
        assert base["meta"] == meta and base["extra"] == window
        if nv is None:
            mx = study.archive.experiment.DecoderArm(a, "mx", ids)
            nv = study.make(a, ids, ref)
        for key in KEYS:
            dest = out / f"{a.opt}{seed}_{key}.json"
            if dest.exists():
                raise FileExistsError(dest)
            data = single(mx, nv, a, ids, ref, key, extra, base)
            data.update(
                key=key,
                meta=meta,
                extra=window,
                source={
                    p.name: sha256(p.read_bytes()).hexdigest()
                    for p in map(Path, (__file__, study.__file__, prior.__file__))
                },
            )
            with dest.open("x") as f:
                json.dump(data, f, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    p.add_argument("out", type=Path)
    args = p.parse_args()
    study.setup()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args.board, args.out)
