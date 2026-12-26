"""Interleaved timings of the last attention intervention with fixed histories."""

import argparse
import copy
from contextlib import contextmanager
from pathlib import Path
from statistics import median

import torch
from torch._inductor import config

from . import compare_situ_published_model as job
from . import train_situ_last_forward as train
from .score_nvfp4_goal import quantile

control = train.control


@contextmanager
def exchanged(left, right):
    """Swap parameters and published maxima in place, keeping graph pointers."""

    def tensors(model):
        return dict([*model.named_parameters(), *model.named_buffers()])

    a, b = tensors(left), tensors(right)
    assert a.keys() == b.keys()
    pairs = [(a[k], b[k]) for k in a]
    assert all(x.shape == y.shape and x.dtype == y.dtype for x, y in pairs)

    @torch.no_grad()
    def swap():
        for x, y in pairs:
            tmp = x.clone()
            x.copy_(y)
            y.copy_(tmp)

    swap()
    try:
        yield
    finally:
        swap()


def crossover(arms, records, a):
    """Diagnostic only. Extend the timing pair to the original late readouts."""
    a.steps = control.LIMIT
    batches = control.stream(a, 711)
    held = batches[control.LIMIT :]
    assert job.digest([held]) == records["inline"]["validation"]
    assert job.digest([batches[:3000]]) == records["inline"]["data"]
    for arm in arms.values():
        arm.ids = batches
    base, candidate = arms["inline"], arms["publish"]
    output = []
    for end in range(2600, 3100, 100):
        for k, arm in arms.items():
            while arm.cursor < end:
                arm.advance(min(100, end - arm.cursor))
            assert arm.history == records[k]["history"][:end]
        assert torch.equal(base.rng, candidate.rng)
        native = {key: arm.check(held) for key, arm in arms.items()}
        with exchanged(base.model, candidate.model):
            changed = {key: arm.check(held) for key, arm in arms.items()}
        assert all(arm.check(held) == native[k] for k, arm in arms.items())
        output.append({"step": end, "native": native, "exchanged": changed})
        print("cross", output[-1], flush=True)
    return output


def verify(pair, records):
    ref = control.study.load(control.REFERENCE)
    base = pair["control"]
    assert base in ("inline", "mx")
    assert pair["study"] == control.signature(train.ROOT / "protocol.md")
    assert pair["reference"] == control.signature(control.REFERENCE)
    assert pair["steps"] == 524 and pair["seed"] == 711
    assert pair["data"] == ref["data"] and pair["repeats"] == 32 and pair["gap_s"] == 4
    assert pair["reverse"] == (pair["opt"] == "muon")
    assert pair["orders"] == [
        s.translate(str.maketrans("AB", "BA")) if pair["reverse"] else s
        for s in job.ORDERS
    ]
    assert [p["step"] for p in pair["checks"]] == [12, 140, 268, 396, 524]
    assert len(pair["groups"]) == 4
    assert pair["counts"]["publish"] == records["publish"]["compiled"]
    assert pair["history"][base][0] != pair["history"]["publish"][0]
    for key in (base, "publish"):
        record = records[key]
        assert all(
            record[k] == pair[k]
            for k in (
                "device",
                "seed",
                "opt",
                "experts",
                "params",
                "tokens",
                "validation",
                "init",
                "torch",
            )
        )
        assert pair["history"][key] == record["history"][:524]
        assert all(len(g[key]) == 4 and min(g[key]) > 0 for g in pair["groups"])
        assert len(pair["phase_ms"][key]) == 16 and all(
            len(t) == 3 and min(t) > 0 for t in pair["phase_ms"][key]
        )
        counts = pair["counts"][key]
        assert all(counts.get(k, 0) == (0 if key == "mx" else 4) for k in train.ROLES)
        assert counts.get("bytes", 0) == (0 if key == "mx" else train.REMOVED)
    assert records[base]["data"] == records["publish"]["data"]
    if base == "inline":
        if "saved_cross" in pair:
            path = train.ROOT / f"cross_{pair['opt']}.json"
            assert control.signature(path) == pair["saved_cross"]
            saved = control.study.load(path)
            assert saved["cross"] == pair["cross"] and saved["checks"] == pair["checks"]
            assert saved["ratios"] == pair["prior_ratios"]
        assert [p["step"] for p in pair["cross"]] == list(range(2600, 3100, 100))
        for p in pair["cross"]:
            for k in (base, "publish"):
                original = records[k]["fixed"][p["step"] // 100 - 1]
                assert p["native"][k] == original["native"]
                loss, acc = p["exchanged"][k]
                assert 0 < loss < float("inf") and 0 <= acc <= 1
    else:
        assert "cross" not in pair


def summary(pair):
    base = pair["control"]
    out = {"opt": pair["opt"], "base": base}
    for k, label in [(base, "control"), ("publish", "last")]:
        samples = [v for g in pair["groups"] for v in g[k]]
        for p in (50, 95, 99):
            out[f"{label}_p{p}_ms"] = quantile(samples, p / 100)
        for i, phase in enumerate(("forward", "backward", "optimizer")):
            out[f"{label}_{phase}_ms"] = median(t[i] for t in pair["phase_ms"][k])
    out["speed"] = out["control_p50_ms"] / out["last_p50_ms"]
    for i, g in enumerate(pair["groups"], 1):
        out[f"group{i}"] = median(g[base]) / median(g["publish"])
    return out


def snapshot_timing(pair):
    # Arm.advance appends to these lists. The timing record ends at step 524.
    for key in ("history", "phase_ms"):
        pair[key] = {name: list(values) for name, values in pair[key].items()}


def run(opt, base, folder, saved_cross=None):
    dest = folder / f"pair_{base}_{opt}.json"
    assert not dest.exists()
    root = train.INLINE if base == "inline" else control.ROOT
    records = {
        base: control.study.load(root / opt / f"{base}711.json"),
        "publish": control.study.load(folder / opt / "last711.json"),
    }
    ref = control.study.load(control.REFERENCE)
    a = control.configuration(opt, ref)
    a.steps = 524
    a.control = base
    a.reverse = opt == "muon"
    a.last_mx_forward = True
    a.inline_phases = True
    assert records[base]["device"] == str(torch.cuda.get_device_properties(0).uuid)
    ids = job.make_ids(a, control.study.scale.CORPUS, False)
    counts = {}
    arms = {}

    def arm(args, key, batches):
        torch._dynamo.reset()
        local = copy.copy(args)
        local.last_mx_forward = key == "publish"
        rewrite = (
            train.MixedGraph(train.ROLES)
            if local.last_mx_forward
            else train.TrainingSeeds(train.ROLES if key == "inline" else ())
        )
        with config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False):
            model = job.Arm(local, "mx" if key == "mx" else "publish", batches)
        counts[key] = dict(rewrite.counts)
        arms[key] = model
        return model

    assert config.post_grad_custom_pre_pass is None
    with control.study.scale.wide_repair_plans():
        pair = job.compare(a, ids, arm_factory=arm)
        snapshot_timing(pair)
        if base == "inline":
            if saved_cross is not None:
                saved = control.study.load(saved_cross)
                assert saved["opt"] == opt and saved["seed"] == pair["seed"]
                assert saved["checks"] == pair["checks"]
                pair["cross"] = saved["cross"]
                pair["prior_ratios"] = saved["ratios"]
                pair["saved_cross"] = control.signature(saved_cross)
            else:
                pair["cross"] = crossover(arms, records, a)
    pair.update(
        counts=counts,
        study=control.signature(train.ROOT / "protocol.md"),
        reference=control.signature(control.REFERENCE),
        repeats=a.repeats,
        gap_s=4,
    )
    verify(pair, records)
    control.write(dest, pair)
    print(summary(pair), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=("muon", "adamw"))
    p.add_argument("base", choices=("inline", "mx"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--saved-cross", type=Path, help="Reuse the five checked late weight exchanges"
    )
    args = p.parse_args()
    if args.saved_cross and args.base != "inline":
        p.error("Weight exchange requires the inline NVFP4 control")
    control.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=48),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        run(args.opt, args.base, args.out, args.saved_cross)
