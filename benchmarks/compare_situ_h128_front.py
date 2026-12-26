"""Interleave MXFP8 and NVFP4 with and without the sparse decoder changes."""

import argparse
import json
import time
from pathlib import Path

import torch

from .compare_situ_published_model import (
    ROOT,
    Arm,
    digest,
    equal,
    make_ids,
    profile,
    settings,
)
from .situ_h128_muon import Schedule


def orders(keys, reverse):
    # Projecting onto ANY pair yields ABBABAAB, BAABABBA, BAABABBA, ABBABAAB.
    for flip in (False, True, True, False):
        x = keys[::-1] if flip ^ reverse else keys
        yield x + x[::-1] + x[::-1] + x


def bench(a):
    ref = json.loads((ROOT / "model" / "muon" / f"hmuon{a.experts}mx.json").read_text())
    a.batch, a.seq = ref["tokens"] // 512, 512
    a.depth, a.seed, a.opt = ref["depth"], ref["seed"], ref["opt"]
    a.wide, a.steps = True, ref["steps"]
    a.schedules = (Schedule(**ref["schedule"]),) * 2
    ids = make_ids(
        a, Path("training_data/tinystories-train-00000.byte_tokens.npy"), False
    )
    hold = ids[a.steps :]
    assert (
        digest([ids[: a.steps]]) == ref["data"] and digest([hold]) == ref["validation"]
    )
    assert str(torch.cuda.get_device_properties(0).uuid) == ref["device"]
    exact = bool(a.screen and a.variant == "ordered_fp32")
    keys = ["mx", "publish", "mx_new", "publish_new"]
    if exact:
        keys[2:2] = ["mx_ordered", "publish_ordered"]
    results = {
        k: ref[k]
        for k in (
            "data",
            "init",
            "seed",
            "validation",
            "device",
            "experts",
            "torch",
            "router",
            "schedule",
            "tokens",
            "reverse",
            "opt",
            "depth",
            "steps",
            "params",
        )
    }
    assert results["torch"] == str(torch.__version__)
    results["front"] = a.variant
    if a.screen:
        from .report_situ_h128_front import select

        assert a.variant == "both" or exact
        results["selected"] = select(json.loads(a.screen.read_text()))
        if not exact:
            prior = json.loads(
                (a.screen.parent / f"hfront{a.experts}both.json").read_text()
            )
    arms = {}
    results["arms"] = {}
    for k in keys[::-1] if ref["reverse"] else keys:
        a.front = a.variant if "_" in k or (a.screen and not exact) else None
        a.tuning = results.get("selected") if k.endswith("_new") else None
        torch.cuda.synchronize()
        start = time.monotonic()
        before = torch.cuda.memory_allocated()
        arm = Arm(a, k.split("_")[0], ids)
        assert arm.init == ref["init"] and len(arm.history) == 12
        arms[k] = arm
        results["arms"][k] = {
            "setup_s": time.monotonic() - start,
            "resident_bytes": arm.memory - before,
            "checks": [],
            "ms": [],
            "history": arm.history,
        }

    def check(index):
        for k, arm in arms.items():
            y = arm.check(hold)
            d = results["arms"][k]
            d["checks"].append([arm.cursor, *y])
            assert torch.isfinite(torch.tensor(arm.history + [[*y, 0]])).all()
            if exact:
                assert arm.history == ref["history"][arm.key][: arm.cursor], (
                    k,
                    arm.cursor,
                )
                assert y == ref["checks"][index]["validation"][arm.key]
                if "_" in k:
                    original = arms[arm.key]
                    equal(arm.opt.state(), original.opt.state())
                    assert torch.equal(arm.rng, original.rng)
            elif a.screen:
                prev = prior["arms"][arm.key + "_new"]
                assert arm.history == prev["history"][: arm.cursor], (k, arm.cursor)
                assert d["checks"][-1] == prev["checks"][index]
            elif not k.endswith("_new") or a.variant == "ordered":
                assert arm.history == ref["history"][arm.key][: arm.cursor]
                assert y == ref["checks"][index]["validation"][arm.key]
            assert arm.cursor == ref["checks"][index]["step"]
        for k in ("mx", "publish"):
            assert torch.equal(arms[k].rng, arms[k + "_new"].rng)
        print(
            "checked",
            arm.cursor,
            {k: round(d["checks"][-1][1], 5) for k, d in results["arms"].items()},
            flush=True,
        )

    check(0)
    if exact:
        results["state_checks"] = [12]
    results["orders"] = list(orders(keys, ref["reverse"]))
    for i, order in enumerate(results["orders"]):
        if i:
            time.sleep(4)
        for d in results["arms"].values():
            d["ms"].append([])
        for k in order:
            results["arms"][k]["ms"][-1].append(arms[k].advance(32))
        check(i + 1)
        if exact:
            results["state_checks"].append(arms["mx"].cursor)
    for k, arm in arms.items():
        results["arms"][k]["phase"] = profile(arm)
    with a.output.open("x") as f:
        json.dump(results, f, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--experts", type=int, required=True, choices=(64, 128))
    parser.add_argument("--screen", type=Path)
    parser.add_argument(
        "--variant",
        choices=("ordered", "paired", "both", "ordered_fp32"),
        default="both",
    )
    args = parser.parse_args()
    if args.variant == "ordered_fp32" and not args.screen:
        parser.error("ordered_fp32 requires --screen for the six-arm comparison")
    if args.screen and args.variant not in ("both", "ordered_fp32"):
        parser.error("--screen requires both or ordered_fp32")
    if args.output.exists():
        parser.error("Use a fresh output path")
    settings()
    with (
        torch.cuda.stream(torch.cuda.Stream()),
        torch._dynamo.config.patch(recompile_limit=16),
    ):
        bench(args)
