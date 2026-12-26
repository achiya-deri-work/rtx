"""Scale the H128 decoder's balanced pool while keeping sequence length and schedules fixed."""

import argparse
import json
from pathlib import Path

import torch

from .compare_situ_published_model import ROOT, compare, make_ids, settings
from .report_situ_h128_front import select
from .situ_h128_muon import Schedule


def bench(a):
    base = ROOT / "model"
    ref = json.loads((base / "muon" / f"hmuon{a.experts}mx.json").read_text())
    assert str(torch.cuda.get_device_properties(0).uuid) == ref["device"]
    assert str(torch.__version__) == ref["torch"]
    a.schedules = (Schedule(**ref["schedule"]),) * 2
    a.seq, a.batch = 512, a.tokens // 512
    a.opt, a.control, a.front = "muon", "mx", "ordered_fp32"
    a.tuning = select(
        json.loads((base / "front" / f"hopt{a.experts}.json").read_text())
    )
    a.wide = a.profile = a.scale_pool = True
    # The original E128 run requested wide but fell back to the narrow
    # implementation above 8192 rows. Pin that implementation for replays.
    if a.experts == 128 and not (a.byte or a.striped):
        a.qb_backend = "native_warp"
    if not a.striped:
        a.flat_row_backend = "warp"
    if a.panels:
        from .report_situ_h128_batch import panel_width

        a.down_panel = panel_width(
            json.loads(a.panels.read_text()), json.loads(a.striped.read_text())
        )
    a.depth, a.seed, a.reverse = ref["depth"], ref["seed"], ref["reverse"]
    a.repeats = 32
    a.steps = 12 + 16 * a.repeats
    ids = make_ids(
        a, Path("training_data/tinystories-train-00000.byte_tokens.npy"), False
    )
    r = compare(a, ids)
    assert r["init"] == ref["init"] and r["params"] == ref["params"]
    if a.byte or a.striped:
        source = a.byte or a.striped
        baseline = json.loads(source.read_text())
        for name in (
            "data",
            "validation",
            "init",
            "device",
            "params",
            "tokens",
            "history",
            "checks",
        ):
            assert r[name] == baseline[name], name
        assert baseline["selected"] == a.tuning and baseline["front"] == a.front
        r["matched_narrow" if a.byte else "matched_streaming"] = source.name
    bank = json.loads((ROOT / f"reg{a.experts}0.json").read_text())
    if a.panels:
        bank["nv"]["down_panel"] = a.down_panel
        r["panels"] = a.panels.name
    e, _, k, d, h = bank["shape"]
    r.update(
        schedule=ref["schedule"],
        router="wide",
        selected=a.tuning,
        front=a.front,
        bank=[e, a.tokens * k // e, k, d, h],
        nv=bank["nv"],
        mx_variant=2,
        seq=a.seq,
        gap_s=4,
        repeats=a.repeats,
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),
    )
    with a.out.open("x") as f:
        json.dump(r, f, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experts", type=int, choices=(64, 128))
    parser.add_argument("tokens", type=int, choices=(16384, 32768))
    parser.add_argument("out", type=Path)
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument(
        "--byte", type=Path, help="Check E128 wide selection against a narrow baseline"
    )
    variant.add_argument(
        "--striped", type=Path, help="Check striped Sinkhorn against the original run"
    )
    parser.add_argument(
        "--panels", type=Path, help="Use the independently screened expert panel width"
    )
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh output")
    if args.byte and args.experts != 128:
        parser.error("The E64 baseline already uses byte selection")
    if args.panels and not args.striped:
        parser.error("--panels requires --striped")
    settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        bench(args)
