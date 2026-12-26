"""Compare the E32 projection and SiTU precision switches at identical data."""

import argparse
import json
from pathlib import Path
from statistics import mean, median, stdev

from .report_e32_masked import OPTS, SEEDS, measurements, verify_corpus, write
from .report_masked_stabilization import CONTROL

SCOPES = ("projections", "ffn", "all")


def paired(base, trial, scope, screen, board, seed):
    assert scope in SCOPES
    if scope != "all":
        assert trial["qk_norm"] == "rms" and trial["nv_scope"] == scope
        for field in (
            "init",
            "data",
            "validation",
            "task",
            "preparation",
            "router",
            "stack",
            "orders",
            "device",
            "torch",
            "shape",
            "screen_hash",
            "mx",
        ):
            assert trial[field] == base[field], field
        assert all(
            k not in trial for k in ("embedding", "shared_adjoint", "stabilization")
        )
        if scope == "ffn":
            assert trial["plans"] == base["plans"] and trial["counts"] == base["counts"]
        else:
            assert trial["plans"]["publish"] == base["plans"]["mx"]
            assert not trial["counts"]
        assert trial["history"]["mx"] == base["history"]["mx"], "MX training mismatch"
        for t, b in zip(trial["checks"], base["checks"], strict=True):
            assert t["step"] == b["step"]
            assert t["validation"]["mx"] == b["validation"]["mx"]
            assert t["common_mx"]["mx"] == b["common_mx"]["mx"]
    else:
        assert trial is base and base.get("nv_scope", "all") == "all"
    update, scores = measurements(trial, screen, board, seed, sample=True, scope=scope)
    return {"scope": scope, **update}, [{"scope": scope, **r} for r in scores]


def cohort(root, board, seed):
    ref = json.loads((CONTROL / f"mlm{seed}{OPTS[board]}{board}.json").read_text())
    screen = (
        CONTROL.parent / "maskstack0.json"
        if board == 0
        else CONTROL.parents[1] / "quant_prep/e32_decoder/stack/stack1.json"
    ).read_bytes()
    times, scores = [], []
    for scope in SCOPES:
        trial = (
            ref
            if scope == "all"
            else json.loads((root / f"{scope}{seed}-gpu{board}.json").read_text())
        )
        row, curves = paired(ref, trial, scope, screen, board, seed)
        times.append(row)
        scores.extend(curves)
    return (
        times,
        scores,
        tuple(ref[k] for k in ("init", "data", "validation", "params", "task")),
    )


def report(root, corpus=None):
    times, curves, summary, interactions = [], [], [], []
    streams = {}
    for i, opt in enumerate(OPTS):
        for seed in SEEDS:
            timing, scores, stream = cohort(root, i, seed)
            assert streams.setdefault(seed, stream) == stream
            times.extend(timing)
            curves.extend(scores)
            for mode in ("validation", "common_mx"):
                values = {
                    r["scope"]: r["delta_loss"]
                    for r in scores
                    if r["step"] == 1500 and r["mode"] == mode
                }
                interactions.append(
                    {
                        "optimizer": opt,
                        "seed": seed,
                        "mode": mode,
                        **values,
                        "extra_projection_loss_on_nv_ffn": values["all"]
                        - values["ffn"],
                        "extra_ffn_loss_on_nv_projection": values["all"]
                        - values["projections"],
                        "interaction": values["all"]
                        - values["projections"]
                        - values["ffn"],
                    }
                )
        for scope in SCOPES:
            samples = [
                r for r in times if r["optimizer"] == opt and r["scope"] == scope
            ]
            for mode in ("validation", "common_mx"):
                rows = [
                    r
                    for r in curves
                    if r["optimizer"] == opt
                    and r["mode"] == mode
                    and r["scope"] == scope
                    and r["step"] == 1500
                ]
                assert [r["seed"] for r in rows] == list(SEEDS)
                summary.append(
                    {
                        "optimizer": opt,
                        "scope": scope,
                        "mode": mode,
                        **{
                            k: mean(r[k] for r in rows)
                            for k in (
                                "mx_loss",
                                "nv_loss",
                                "delta_loss",
                                "mx_acc",
                                "nv_acc",
                                "delta_pp",
                            )
                        },
                        "sd_delta_loss": stdev(r["delta_loss"] for r in rows),
                        "seeds_higher_loss": sum(r["delta_loss"] > 0 for r in rows),
                        "median_paired_speed": median(r["paired"] for r in samples),
                    }
                )
    if corpus is not None:
        verify_corpus(corpus, streams)
    for key, rows in (
        ("updates", times),
        ("curves", curves),
        ("interactions", interactions),
        ("summary", summary),
    ):
        write(root / f"{key}.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--corpus", type=Path)
    args = p.parse_args()
    report(args.root, args.corpus)
