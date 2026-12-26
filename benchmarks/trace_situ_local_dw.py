"""Replay block-specific weight derivatives and NVFP4 scale policies at fixed states."""

import argparse
import gc
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.cpp_extension import load

from . import clock_situ_tokens as clock
from . import masked_situ_local_dw as local
from . import masked_situ_round_axes as axes
from . import report_situ_local_dw as audit

train = local.train
study = local.protocol
trace = study.source.trace
tail = study.source.tail
digest = audit.prior.angle.digest
TRIALS = {"local": local, "axes": axes}


def compare_gradients(raw):
    # A weight-only switch must leave all upstream paths exactly intact.
    ref = raw["16"]
    for key in ("first", "middle", "last", "all", "dw", "first_dw", "last_dw"):
        for i in (0, 1):
            assert torch.equal(raw[key][i], ref[i]), (i, key)
        regions = local.layers(key.removesuffix("_dw")) if key != "dw" else range(6)
        all_layers = "all" if key in local.KEYS else "dw"
        for i in (2, 3):
            for block in range(6):
                expected = raw[all_layers] if block in regions else ref
                assert torch.equal(raw[key][i][block], expected[i][block]), (
                    key,
                    i,
                    block,
                )
                if block in regions:
                    assert not torch.equal(raw[key][i][block], ref[i][block])
    # The two dX policies supply identical gradients to every attention layer.
    for i in (0, 1):
        assert torch.equal(raw["dx"][i], raw["both"][i])
    # Down dW of the last block has neither downstream SiTU nor local dX in its inputs.
    assert torch.equal(raw["dx"][3][-1], ref[3][-1])
    assert torch.equal(raw["both"][3][-1], raw["dw"][3][-1])


def run(root, opt, seed):
    records = {name: audit.validate(root, opt, seed, name)[0] for name in TRIALS}
    baseline = records["local"]
    assert baseline["device"] == str(torch.cuda.get_device_properties(0).uuid)
    assert baseline["torch"] == str(torch.__version__)
    a = study.source.config(opt, seed)
    ids, _ = train.batches(train.DATA, a)
    assert train.job.digest(ids[: a.steps].split(64)) == baseline["data"]
    nv = trace.Arm(a, "publish", ids, model_factory=train.build)
    shadow = trace.Arm(a, "publish", ids, model_factory=trace.phase.build)
    arms = {"16": nv}
    expected = {"16": baseline["history"]["16"][0]}
    a.plans["situ"]["nv"]["adjoint_path"] = "paired_evict"
    for name, module in TRIALS.items():
        for key in module.KEYS[2:]:
            assert key not in arms
            arm, counts = module.capture(a, key, ids)
            assert counts == records[name]["counts"][key]
            assert arm.history == records[name]["history"][key][:12]
            # Capture requires twelve ordinary updates. Reset parameters, master
            # weights and optimizer moments before the first fixed-state replay.
            src = [*nv.opt.params, *nv.opt.tensors, nv.opt.step]
            rest = list(arm.opt.state())[len(src) :]
            tail.copy_state(arm, [*src, *map(torch.zeros_like, rest)])
            arm.cursor = 0
            arm.rng = nv.rng.clone()
            arm.history.clear()
            arms[key] = arm
            expected[key] = records[name]["history"][key][0]
    for arm in (shadow, *arms.values()):
        assert arm.init == baseline["init"] and tail.names(arm) == tail.names(nv)
    fields = [k for k in trace.FIELDS if opt == "muon" or k not in ("look", "solve")]
    out = []
    for step in trace.STEPS:
        while nv.cursor < step - 1:
            nv.advance(min(93, step - 1 - nv.cursor))
        for arm in (shadow, *list(arms.values())[1:]):
            if step > 1:
                tail.copy_state(arm, list(nv.opt.state()))
            arm.cursor = step - 1
            arm.rng = nv.rng.clone()
        ref = trace.step(shadow)
        row = []
        raw = {}
        for key, arm in arms.items():
            st = trace.step(arm)
            assert arm.history[-1][:2] == shadow.history[-1][:2]
            if step == 1:
                assert arm.history[-1] == expected[key], key
            assert torch.equal(arm.rng, nv.rng)
            row.append(torch.stack([trace.stats(ref[f], st[f]) for f in fields]))
            raw[key] = st["raw"]
            del st
        assert nv.history == baseline["history"]["16"][:step]
        compare_gradients(raw)
        data = torch.stack(row)
        assert torch.isfinite(data).all() and not data[:, 0, :, :, 2].any()
        out.append(data.cpu().numpy())
        del data, raw, ref
        if step in (1, 64, 384, 1500):
            print("paired", opt, seed, step, flush=True)
    return np.stack(out), {
        "opt": opt,
        "seed": seed,
        "fields": fields,
        "steps": trace.STEPS,
        "keys": list(arms),
        "runs": {
            name: digest(root / name / f"tokens_{opt}{seed}.json") for name in TRIALS
        },
        "source": {
            p.name: digest(p)
            for p in map(Path, (__file__, trace.__file__, tail.__file__))
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=train.OPTS)
    p.add_argument("root", type=Path)
    p.add_argument(
        "--seeds", nargs="+", type=int, choices=train.SEEDS, default=train.SEEDS
    )
    a = p.parse_args()
    load(
        name="rtx_e32_capture",
        sources=[str(Path(__file__).with_name("situ_e32_capture.cpp"))],
        with_cuda=True,
        is_python_module=False,
    )
    train.job.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=160),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        for seed in a.seeds:
            dest = a.root / f"{a.opt}{seed}.npz"
            if dest.exists():
                raise FileExistsError(dest)
            data, meta = run(a.root, a.opt, seed)
            with dest.open("xb") as f:
                np.savez_compressed(f, data=data, metadata=json.dumps(meta))
            gc.collect()
            # The timing experiment retains the same MX trajectory for every
            # matched-time comparison. Evaluate all its target steps in one replay.
            trial, _ = audit.validate(a.root, a.opt, seed, "axes")
            clock_path = a.root / "axes" / f"clock_{a.opt}{seed}.json"
            with patch.multiple(
                audit.prior, KEYS=axes.KEYS, load=lambda *_args, trial=trial: trial
            ):
                item = clock.run(a.opt, seed, a.root / "axes")
            with clock_path.open("x") as f:
                json.dump(item, f, allow_nan=False)
            gc.collect()
