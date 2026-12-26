"""Isolate early and continuing E32 backward differences under identical byte masks."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import torch

from . import learn_masked_e32_gradients as prior

study = prior.study
ROOT = study.archive.CONTROL.parent / "gradients"
SPLIT = 64
KEYS = ("early", "late", "experts", "attention", "early_out_dx", "early_routed_dw")
EXPERTS = {"routed_dw", "shared_dw", "routed_dx", "shared_dx", "route"}


def flags(key, step):
    if not 1 <= step <= 1500 or key not in KEYS:
        raise ValueError((key, step))
    if key in ("experts", "attention"):
        return [(s in EXPERTS) == (key == "experts") for s in study.SITES]
    if key == "late":
        return study.mask("all" if step > SPLIT else "nv")
    start = "all" if key == "early" else key.removeprefix("early_")
    return study.mask(start if step <= SPLIT else "nv")


def prefix(key):
    return {
        "early": "all",
        "late": "nv",
        "early_out_dx": "out_dx",
        "early_routed_dw": "routed_dw",
    }.get(key)


def run(board, out):
    out.mkdir(exist_ok=True, parents=True)
    nv = None
    for seed in study.archive.SEEDS:
        a, ids, ref, meta = study.archive.inputs(board, seed)
        extra, window = prior.additional_holdout(a)
        held = ids[a.steps :]
        if nv is None:
            mx = study.archive.experiment.DecoderArm(a, "mx", ids)
            nv = study.make(a, ids, ref)
        controls = {
            k: json.loads((ROOT / f"learning_{a.opt}{seed}_{k}.json").read_bytes())
            for k in ("all", "nv", "out_dx", "routed_dw")
        }
        assert all(
            d["meta"] == meta and d["extra"] == window for d in controls.values()
        )
        for key in KEYS:
            dest = out / f"{a.opt}{seed}_{key}.json"
            if dest.exists():
                raise FileExistsError(dest)
            study.reset(nv, a, ids, ref)
            checks = []
            for c in ref["checks"]:
                while nv.cursor < c["step"]:
                    end = min(c["step"], nv.cursor + 93)
                    if nv.cursor < SPLIT:
                        end = min(end, SPLIT)
                    nv.model.switch.copy_(
                        torch.tensor(flags(key, nv.cursor + 1), device="cuda")
                    )
                    nv.advance(end - nv.cursor)
                    if prefix(key) and nv.cursor == SPLIT:
                        assert nv.history == controls[prefix(key)]["history"][:SPLIT]
                checks.append(
                    {
                        "step": nv.cursor,
                        "native": nv.check(held),
                        "common": prior.common(mx, nv, held),
                    }
                )
            native = nv.check(extra)
            common = prior.common(mx, nv, extra)
            assert (
                nv.cursor == 1500
                and torch.tensor(nv.history + [native + [0], common + [0]])
                .isfinite()
                .all()
            )
            assert torch.stack([t.isfinite().all() for t in study.state(nv)]).all()
            rng = sha256(nv.rng.numpy()).hexdigest()
            assert rng == controls["nv"]["rng"]
            assert nv.history[0][:2] == controls["nv"]["history"][0][:2]
            with dest.open("x") as f:
                json.dump(
                    {
                        "meta": meta,
                        "extra": window,
                        "key": key,
                        "checks": checks,
                        "native": native,
                        "common": common,
                        "history": nv.history,
                        "rng": rng,
                        "split": SPLIT,
                        "source": {
                            p.name: sha256(p.read_bytes()).hexdigest()
                            for p in map(
                                Path, (__file__, study.__file__, prior.__file__)
                            )
                        },
                    },
                    f,
                    allow_nan=False,
                )
            print(a.opt, seed, key, native, common, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    p.add_argument("out", type=Path)
    args = p.parse_args()
    study.setup()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args.board, args.out)
