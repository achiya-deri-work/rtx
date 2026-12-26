"""Matched 32K-token H128 decoder learning with ordered and shuffled windows."""

import argparse
import gc
import hashlib
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .report_situ_h128_dx import ROOT, load, verify
from .situ_h128_muon import Schedule
from .train_situ_h128_learning import (
    LIMIT,
    SEEDS,
    STEPS,
    TOKENS,
    Training,
    digest,
    frozen,
    make_ids,
    settings,
    write,
)

STUDY = ROOT / "learning"


def permutation(seed, batch):
    if seed not in SEEDS:
        raise ValueError("Unexpected seed")
    order = np.arange(LIMIT * batch, dtype=np.int64)
    if seed != 711:
        rng = np.random.Generator(np.random.PCG64(seed))
        rng.shuffle(order[: STEPS * batch])
        rng.shuffle(order[STEPS * batch :])
    return order


def stream(a, seed):
    ids = make_ids(a, TOKENS, False)
    if seed != 711:
        index = torch.as_tensor(permutation(seed, a.batch), device=ids.device)
        x = ids[:LIMIT].flatten(0, 1)
        x.copy_(x.index_select(0, index))
    return ids


def configure(a):
    e = a.experts
    ref = load(ROOT / f"hdxorder{e}.json")
    verify(
        ref,
        load(ROOT.parent / "prenorm" / f"hpr{e}head.json"),
        load(ROOT / f"hdx{e}.json"),
        cast=True,
        stripe=True,
    )
    assert ref["device"] == str(torch.cuda.get_device_properties(0).uuid)
    assert ref["torch"] == str(torch.__version__)
    a.large_reference = ref
    a.study = STUDY
    a.batch, a.seq, a.steps, a.depth = 64, 512, LIMIT, 4
    a.front, a.tuning = ref["front"], ref["selected"]
    a.wide = a.scale_pool = a.align_head = a.paired_core = True
    a.graph_cast = a.token_stripe = True
    a.attention_plan, a.core = None, "packed"
    a.down_panel = a.dx_panel = 128
    a.out.mkdir(exist_ok=True, parents=True)


def run(a, arm, ids, control):
    gc.collect()
    torch.cuda.empty_cache()
    print("start", a.experts, a.opt, arm, a.seed, flush=True)
    trainer = Training(a, arm, ids, control)
    for layer in trainer.live.model.layers:
        bank = layer.mlp
        assert bank.capacity == a.large_reference["bank"][1]
        assert bank.publish == (arm == "publish")
        assert asdict(bank.plan) == {"half_panel": False, **a.large_reference["nv"]}
        assert bank.graph_cast
    result = trainer.run()
    result["reference"] = hashlib.sha256(
        (ROOT / f"hdxorder{a.experts}.json").read_bytes()
    ).hexdigest()
    result["permutation"] = hashlib.sha256(
        permutation(a.seed, a.batch).tobytes()
    ).hexdigest()
    return result


def cohort(a):
    folder = a.out / f"e{a.experts}_{a.opt}"
    folder.mkdir(exist_ok=True)
    controls = []
    for arm in ("mx", "publish"):
        for i, seed in enumerate(SEEDS):
            a.seed = seed
            dest = folder / f"{arm}{seed}.json"
            ids = stream(a, seed)
            control = controls[i] if arm == "publish" else None
            if dest.exists():
                record = load(dest)
            else:
                record = run(a, arm, ids, control)
            assert (
                record["seed"] == seed
                and record["arm"] == arm
                and record["opt"] == a.opt
            )
            assert (
                record["experts"] == a.experts
                and record["device"] == a.large_reference["device"]
            )
            assert record["torch"] == a.large_reference["torch"]
            assert (
                record["reference"]
                == hashlib.sha256(
                    (ROOT / f"hdxorder{a.experts}.json").read_bytes()
                ).hexdigest()
            )
            assert (
                record["protocol"]
                == hashlib.sha256((STUDY / "protocol.md").read_bytes()).hexdigest()
            )
            assert (
                record["data"] == digest([ids[:STEPS]])
                and record["validation"] == a.large_reference["validation"]
            )
            assert record["consumed"] == digest([ids[: record["step"]]])
            if control is not None:
                from .report_situ_h128_learning import match

                match(control, record)
            else:
                controls.append(record)
            if not dest.exists():
                write(dest, record)
            del ids
        if arm == "mx":
            margins = frozen(controls)
            dest = folder / "margins.json"
            if dest.exists():
                assert load(dest) == margins
            else:
                write(dest, margins)
            print("frozen", a.experts, a.opt, margins, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("experts", type=int, choices=(64, 128))
    p.add_argument("--out", type=Path, default=STUDY)
    p.add_argument(
        "--optimizers", nargs="+", choices=("muon", "adamw"), default=["muon", "adamw"]
    )
    a = p.parse_args()
    settings()
    configure(a)
    with (
        torch._dynamo.config.patch(recompile_limit=32),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        for opt in a.optimizers:
            a.opt = opt
            a.schedules = (
                (Schedule(**a.large_reference["schedule"]),) * 2
                if opt == "muon"
                else None
            )
            cohort(a)
    print("complete", a.experts, flush=True)


if __name__ == "__main__":
    main()
