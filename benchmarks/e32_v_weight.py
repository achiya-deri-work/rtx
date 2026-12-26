"""Separate QK, V and O weight gradients on the same E32 states and during training."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from types import MethodType
from unittest.mock import patch

import numpy as np
import torch

from . import learn_masked_e32_gradients as prior
from . import report_masked_e32_gradients as archive
from . import trace_masked_e32_gradients as probe

study = prior.study
# Bit zero selects the Q and K rows, bit one V and bit two O.
KEYS = ("nv", "qk", "v", "qkv", "o", "qko", "vo", "qkvo")
CONTROLS = {"nv": "nv", "qkv": "qkv_dw", "o": "out_dw"}
NEW = tuple(k for k in KEYS if k not in CONTROLS)


def flags(key):
    i = KEYS.index(key)
    return [bool(i & bit) for bit in (1, 1, 2, 4)]


def _qkv(self, x):
    x, alt = study.Fork.apply(x.contiguous(), self.switch[self.x_index])
    w, other = study.Fork.apply(self.weight, self.row_mask)
    f, dx, dw, order = self.plan
    nv = study.job.direct_projection(x, w, fwd=f, dx=dx, dw=dw, parallel=order)
    mx = study.mxfp8_linear(
        alt, other, autotune=False, dynamic_config=self.f, backward_config=self.b
    )
    return study._Value.apply(nv, mx)


original = study.build


def build(a, key):
    model = original(a, key)
    model.rows = torch.zeros((1536, 1), dtype=torch.bool, device="cuda")
    for layer in model.layers:
        qkv = layer.self_attn.qkv_proj
        assert qkv.weight.shape == (1536, 512)
        qkv.row_mask = model.rows
        qkv.forward = MethodType(_qkv, qkv)
    return model


def select(arm, key):
    if key == "all":
        study.select(arm, "all")
        arm.model.rows.fill_(True)
        return
    bits = flags(key)
    study.select(arm, "out_dw" if bits[3] else "nv")
    arm.model.rows.copy_(
        torch.tensor(bits[:3], device="cuda").repeat_interleave(512).view(-1, 1)
    )


def sources():
    return {
        p.name: sha256(p.read_bytes()).hexdigest()
        for p in map(
            Path,
            (
                __file__,
                study.__file__,
                prior.__file__,
                probe.__file__,
                study.archive.__file__,
            ),
        )
    }


def replay(arm, a, ids, ref, meta):
    old, fields, info = archive.read(archive.ROOT, a.opt, a.seed)
    assert info["meta"] == meta
    study.reset(arm, a, ids, ref)
    select(arm, "nv")
    logs, records = [], []
    for i, step in enumerate(archive.STEPS):
        while arm.cursor < step - 1:
            arm.advance(min(93, step - 1 - arm.cursor))
        assert arm.history == ref["history"]["publish"][: step - 1]
        rng = arm.rng.clone()
        saved = [v.detach().clone() for v in study.state(arm)]
        results = {}
        log = {}
        for k in ("all", "nv", "qkvo", "qk", "v", "qkv", "o", "qko", "vo", "nv"):
            study.restore(arm, saved, step - 1, rng)
            select(arm, k)
            arm.advance(1)
            r = probe.measure(arm, saved)
            if k == "all":
                assert arm.history[-1] == info["logs"][i]["all"]
                target = r
                assignments = probe.verify_routes(arm)
                next_rng = arm.rng.clone()
                continue
            study.job.equal(assignments, study.routes(arm))
            assert torch.equal(arm.rng, next_rng)
            assert arm.history[-1][:2] == info["logs"][i]["nv"][:2]
            log[k] = arm.history[-1]
            stat = (
                torch.stack([probe.stats(target[f], r[f]) for f in fields])
                .cpu()
                .numpy()
            )
            if k in CONTROLS:
                key = CONTROLS[k]
                assert log[k] == info["logs"][i][key]
                np.testing.assert_array_equal(stat, old[i, archive.KEYS.index(key)])
            if k == "nv":
                if k in results:
                    np.testing.assert_array_equal(stat, results[k])
                native = r["raw"]
            elif k == "qkvo":
                switched = r["raw"]
                study.job.equal(native[2:], switched[2:])
                for u, v in zip(native[:2], switched[:2], strict=True):
                    assert not torch.equal(u, v)
            else:
                expect = [
                    switched[0][:, 8 * j : 8 * (j + 1)]
                    if b
                    else native[0][:, 8 * j : 8 * (j + 1)]
                    for j, b in enumerate(flags(k)[:3])
                ]
                study.job.equal(
                    (
                        torch.cat(expect, 1),
                        switched[1] if flags(k)[3] else native[1],
                        *native[2:],
                    ),
                    r["raw"],
                )
            results[k] = stat
        records.append(np.stack([results[k] for k in KEYS]))
        logs.append(log)
        del saved, target, native, switched, r
    assert arm.history == ref["history"]["publish"]
    assert arm.check(ids[a.steps :]) == ref["checks"][-1]["validation"]["publish"]
    return np.stack(records), {
        "meta": meta,
        "logs": logs,
        "fields": fields,
        "keys": KEYS,
        "steps": archive.STEPS,
        "source": sources(),
    }


def run(board, out, seeds):
    out.mkdir(parents=True, exist_ok=True)
    nv = None
    for seed in seeds:
        a, ids, ref, meta = study.archive.inputs(board, seed)
        stem = f"{a.opt}{seed}"
        path = out / (stem + ".npz")
        extra, window = prior.additional_holdout(a)
        base = json.loads((archive.ROOT / f"learning_{stem}_nv.json").read_bytes())
        assert base["extra"] == window and base["meta"] == meta
        if nv is None:
            mx = study.archive.experiment.DecoderArm(a, "mx", ids)
            assert mx.history == ref["history"]["mx"][:12]
            with patch.object(study, "build", build):
                nv = study.make(a, ids, ref)
            print("captured", stem, flush=True)
        if path.exists():
            with np.load(path, allow_pickle=False) as f:
                info = json.loads(f["metadata"].item())
            assert info["source"] == sources() and info["meta"] == meta
        else:
            data, info = replay(nv, a, ids, ref, meta)
            with path.open("xb") as f:
                np.savez_compressed(
                    f, data=data, metadata=json.dumps(info, allow_nan=False)
                )
            print("matched", stem, flush=True)
        for k in NEW:
            dest = out / f"{stem}_{k}.json"
            digest = sha256(path.read_bytes()).hexdigest()
            if dest.exists():
                prev = json.loads(dest.read_bytes())
                assert (
                    prev["source"] == sources()
                    and prev["replay"] == digest
                    and prev["key"] == k
                )
                continue
            study.reset(nv, a, ids, ref)
            select(nv, k)
            checks = []
            for c in ref["checks"]:
                while nv.cursor < c["step"]:
                    nv.advance(min(93, c["step"] - nv.cursor))
                assert nv.history[0] == info["logs"][0][k]
                checks.append(
                    {
                        "step": nv.cursor,
                        "native": nv.check(ids[a.steps :]),
                        "common": prior.common(mx, nv, ids[a.steps :]),
                    }
                )
            assert nv.cursor == 1500 and torch.isfinite(torch.tensor(nv.history)).all()
            assert torch.stack([t.isfinite().all() for t in study.state(nv)]).all()
            native = nv.check(extra)
            common = prior.common(mx, nv, extra)
            assert (
                nv.check(extra) == native
                and sha256(nv.rng.numpy()).hexdigest() == base["rng"]
            )
            doc = {
                "meta": meta,
                "key": k,
                "flags": flags(k),
                "extra": window,
                "history": nv.history,
                "checks": checks,
                "native": native,
                "common": common,
                "rng": base["rng"],
                "source": sources(),
                "replay": digest,
            }
            with dest.open("x") as f:
                json.dump(doc, f, allow_nan=False)
            print(stem, k, native, common, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=[0, 1])
    p.add_argument("out", type=Path)
    p.add_argument(
        "--seeds", type=int, nargs="+", choices=archive.SEEDS, default=archive.SEEDS
    )
    args = p.parse_args()
    study.setup()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args.board, args.out, args.seeds)
