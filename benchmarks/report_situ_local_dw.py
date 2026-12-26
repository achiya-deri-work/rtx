"""Compare D512 gradient interventions with identical controls, schedules and batches."""

import argparse
import json
from pathlib import Path
from statistics import mean, median, stdev
from unittest.mock import patch

import numpy as np

from . import report_masked_gradient_trace as trace
from . import report_situ_tokens as prior
from .report_e32_masked import OPTS, SEEDS, write
from .report_e32_stack import distribution, ratio

ROOT = trace.DEFAULT.parent / "local_dw"
BLOCKS = {
    "mx": [],
    "16": [],
    "first": [0, 1],
    "middle": [2, 3],
    "last": [4, 5],
    "all": list(range(6)),
}
AXES = {
    "mx": (),
    "16": (),
    "dw": ("dw",),
    "dx": ("dx",),
    "both": ("dx", "dw"),
    "first_dw": ("dw",),
    "last_dw": ("dw",),
}
TABLES = (
    "seeds",
    "groups",
    "summary",
    "curves",
    "effects",
    "replay",
    "spikes",
    "clock",
)


def validate(root, opt, seed, study):
    r = json.loads((root / study / f"tokens_{opt}{seed}.json").read_bytes())
    ctrl = prior.load(prior.DEFAULT, opt, seed)
    keys = tuple(BLOCKS if study == "local" else AXES)
    for k in (
        "seed",
        "opt",
        "init",
        "data",
        "device",
        "torch",
        "validation",
        "archive",
        "extra",
    ):
        assert r[k] == ctrl[k]
    assert r["final"]["rng"] == ctrl["final"]["rng"]
    prior.angle.sources(
        r,
        "masked_situ_local_dw.py" if study == "local" else "masked_situ_round_axes.py",
    )
    for k in ("mx", "16"):
        assert r["history"][k] == ctrl["history"][k]
        for field in ("native", "common"):
            assert r["final"][field][k] == ctrl["final"][field][k]
        assert [(c["step"], c["scores"][k]) for c in r["checks"]] == [
            (c["step"], c["scores"][k]) for c in ctrl["checks"]
        ]
    if study == "local":
        assert r["blocks"] == BLOCKS
        if opt == "muon":
            old = json.loads((ROOT.parent / f"roles/g1_{seed}_situ.json").read_bytes())
            assert old["history"] == r["history"]["all"]
            for field in ("native", "common"):
                assert old["additional"][field] == r["final"][field]["all"]
    else:
        assert r["masks"] == {
            k: [
                [
                    side in settings
                    and (k != "first_dw" or i < 2)
                    and (k != "last_dw" or i >= 4)
                    for side in ("dx", "dw")
                ]
                for i in range(6)
            ]
            for k, settings in AXES.items()
        }
        old = json.loads(
            (ROOT.parent / f"streams/{opt}{seed}_nearest.json").read_bytes()
        )
        assert r["history"]["both"] == old["history"]
        for field in ("native", "common"):
            assert old["additional"][field] == r["final"][field]["both"]
    assert set(r["history"]) == set(keys) and len(r["rows"]) == 16 * len(keys)
    for k in keys:
        h = np.asarray(r["history"][k])
        assert h.shape == (1500, 3) and np.isfinite(h).all() and h[:, 2].min() > 0
        assert r["setup"][k]["peak"] >= r["setup"][k]["resident"] > 0
        assert r["counts"][k] == r["counts"]["16"] or k == "mx"
        if k != "mx":
            assert r["counts"][k]["situ"] == 6 and r["counts"][k]["projections"] == 12
            assert r["history"][k][0][:2] == r["history"]["16"][0][:2]
        for loss, acc in [r["final"][f][k] for f in ("native", "common")] + [
            c["scores"][k] for c in r["checks"]
        ]:
            assert np.isfinite(loss) and loss > 0 and 0 <= acc <= 1
    with patch.object(prior, "KEYS", keys):
        groups = list(prior.groups(r))
    for group in groups:
        k, g = group.pop("span"), group["group"]
        group.update(study=study, mode=k)
        phase = np.array(
            [
                row["phase_ms"]
                for row in r["rows"]
                if row["group"] == g and row["key"] == k
            ]
        )
        assert phase.shape == (4, 3) and np.isfinite(phase).all() and phase.min() > 0
        for field, v in zip(("fwd", "bwd", "optimizer"), phase.T, strict=True):
            group[field] = median(v)
    return r, groups


def stage_metrics(opt, steps, fields, values, keys, parts):
    regions = {
        "all": slice(None),
        "first_two": slice(2),
        "middle_two": slice(2, 4),
        "last_two": slice(4, None),
    }
    for window, mask in (("early", steps <= 64), ("late", steps >= 384)):
        for i, stage in enumerate(fields[1:], 1):
            x = values[:, mask, :, i]
            for region, layers in regions.items():
                for role, cols in parts.items():
                    pooled = x[..., layers, cols, :3].sum(axis=(-3, -2))
                    a, b, d = np.moveaxis(pooled, -1, 0)
                    assert a.min() > 0 and b.min() > 0 and d[..., 0].min() > 0
                    norm, error, cosine = trace.ratios(pooled)
                    # ||v-u||² = (||v||-||u||)² + 2||u|| ||v|| (1-cos).
                    magnitude = (np.sqrt(b) - np.sqrt(a)) ** 2
                    assert (magnitude <= d + 1e-6 * a).all()
                    for j, key in enumerate(keys):
                        pair = np.sqrt(d[..., j] / d[..., 0])
                        yield {
                            "opt": opt,
                            "window": window,
                            "phase": stage,
                            "blocks": region,
                            "role": role,
                            "mode": key,
                            "relative": np.median(error[..., j]),
                            "norm_ratio": np.median(norm[..., j]),
                            "cosine": np.median(cosine[..., j]),
                            "norm_share": magnitude[..., j].sum() / d[..., j].sum()
                            if d[..., j].any()
                            else None,
                            "vs_control": np.median(pair),
                            "closer": int((pair < 1).sum()),
                            "samples": pair.size,
                        }


def matched(root, opt):
    from . import report_situ_channels as channels

    keys = tuple(BLOCKS)[1:] + tuple(AXES)[2:]
    traces = []
    for seed in SEEDS:
        with np.load(root / f"{opt}{seed}.npz", allow_pickle=False) as f:
            data = f["data"].astype(float)
            meta = json.loads(f["metadata"].item())
        prior.angle.sources(meta, "trace_situ_local_dw.py")
        m, ctrl = trace.read(trace.DEFAULT, opt, seed)
        assert meta["runs"] == {
            k: prior.angle.digest(root / k / f"tokens_{opt}{seed}.json")
            for k in ("axes", "local")
        }
        assert (meta["opt"], meta["seed"], tuple(meta["keys"])) == (opt, seed, keys)
        assert meta["steps"] == m["steps"] and meta["fields"] == m["fields"]
        assert data.shape == (25, len(keys), len(m["fields"]), 6, 28, 6)
        assert np.isfinite(data).all() and data.min() >= 0
        assert not data[:, :, 0, :, :, 2].any()
        np.testing.assert_array_equal(data[:, 0], ctrl[:, 0])
        fields = m["fields"]
        raw = data[:, :, fields.index("raw")]
        for k in tuple(BLOCKS)[1:]:
            # At fixed state the input derivatives are unchanged. The selected raw dW
            # rows must equal the archived MXFP8 local path. Clipping is global.
            expected = ctrl[:, 0, fields.index("raw")].copy()
            for block in BLOCKS[k]:
                expected[:, block, 25:] = ctrl[:, 2, fields.index("raw"), block, 25:]
            np.testing.assert_array_equal(raw[:, keys.index(k)], expected)
        for k in ("dw", "first_dw", "last_dw"):
            np.testing.assert_array_equal(
                raw[:, keys.index(k), :, :25], raw[:, 0, :, :25]
            )
        for k, region in (("first_dw", slice(2)), ("last_dw", slice(4, None))):
            expected = raw[:, 0].copy()
            expected[:, region, 25:] = raw[:, keys.index("dw"), region, 25:]
            np.testing.assert_array_equal(raw[:, keys.index(k)], expected)
        np.testing.assert_array_equal(
            raw[:, keys.index("both"), :, :25], raw[:, keys.index("dx"), :, :25]
        )
        traces.append(data)
    values = np.stack(traces)
    steps = np.array(m["steps"])
    replay = list(stage_metrics(opt, steps, fields, values, keys, channels.PARTS))
    with patch.object(channels, "PLANS", keys):
        return replay, list(channels.spikes(opt, steps, fields, values))


def report(root):
    rows = {k: [] for k in TABLES}
    for opt in OPTS:
        replay, spikes = matched(root, opt)
        rows["replay"].extend(replay)
        rows["spikes"].extend(spikes)
        for study, keys in (("local", BLOCKS), ("axes", AXES)):
            for seed in SEEDS:
                r, groups = validate(root, opt, seed, study)
                rows["groups"].extend(groups)
                if study == "axes":
                    with patch.object(prior, "KEYS", tuple(AXES)):
                        rows["clock"].extend(prior.clock(root / "axes", r))
                for readout in ("native", "common"):
                    a = {k: v[0] for k, v in r["final"][readout].items()}
                    separate = (
                        ("first", "middle", "last")
                        if study == "local"
                        else ("dw", "dx")
                    )
                    both = "all" if study == "local" else "both"
                    observed = a[both] - a["16"]
                    additive = sum(a[k] - a["16"] for k in separate)
                    rows["effects"].append(
                        {
                            "opt": opt,
                            "study": study,
                            "seed": seed,
                            "readout": readout,
                            "joint": observed,
                            "sum_separate": additive,
                            "interaction": observed - additive,
                        }
                    )
                for k in keys:
                    info = {"opt": opt, "study": study, "seed": seed, "mode": k}
                    loss, acc = r["final"]["native"][k]
                    common = r["final"]["common"][k][0]
                    norms = np.asarray(r["history"][k])[:, 2]
                    samples = [v for v in r["rows"] if v["key"] == k]
                    wall = distribution([v["wall_ms"] for v in samples], "wall_ms")
                    gpu = distribution([v["gpu_ms"] for v in samples], "gpu_ms")
                    rows["seeds"].append(
                        {
                            **info,
                            "loss": loss,
                            "accuracy": acc,
                            "common": common,
                            "delta": loss - r["final"]["native"]["16"][0],
                            "common_delta": common - r["final"]["common"]["16"][0],
                            "gap": loss - r["final"]["native"]["mx"][0],
                            "median_norm": median(norms),
                            "p95_norm": np.quantile(norms, 0.95),
                            "peak_norm": norms.max(),
                            "peak_step": int(norms.argmax() + 1),
                            "clipped": np.mean(norms > 1),
                            **wall,
                            **gpu,
                            "peak_mib": r["setup"][k]["peak"] / 2**20,
                        }
                    )
                    for c in r["checks"]:
                        rows["curves"].append(
                            {
                                **info,
                                "step": c["step"],
                                "loss": c["scores"][k][0],
                                "accuracy": c["scores"][k][1],
                            }
                        )
            for k in keys:
                info = {"opt": opt, "study": study, "mode": k}

                def where(table, info=info):
                    return [
                        s
                        for s in rows[table]
                        if all(s[c] == v for c, v in info.items())
                    ]

                s, t = where("seeds"), where("groups")
                assert len(s) == 3 and len(t) == 12
                rows["summary"].append(
                    {
                        **info,
                        **{
                            c: mean(v[c] for v in s)
                            for c in (
                                "loss",
                                "accuracy",
                                "common",
                                "delta",
                                "common_delta",
                                "gap",
                                "median_norm",
                                "p95_norm",
                                "clipped",
                            )
                        },
                        "sd": stdev(v["delta"] for v in s),
                        "wins": sum(v["delta"] < 0 for v in s),
                        "common_wins": sum(v["common_delta"] < 0 for v in s),
                        "peak_mib": max(v["peak_mib"] for v in s),
                        "peak_norm": max(v["peak_norm"] for v in s),
                        **{
                            c: median(v[c] for v in t)
                            for c in ("wall_ms", "fwd", "bwd", "optimizer")
                        },
                        "vs_mx": ratio([v["vs_mx"] for v in t]),
                        "vs_nv": ratio([v["vs_16"] for v in t]),
                        "passes": sum(v["vs_mx"] >= 1.3 for v in t),
                    }
                )
    template = Path(__file__).with_name("plot_situ_local_dw.html").read_text()
    data = {k: rows[k] for k in ("summary", "seeds", "replay")}
    payload = json.dumps(data, allow_nan=False, separators=(",", ":"))
    assert template.count("__DATA__") == 1 and "<" not in payload
    (root / "index.html").write_text(template.replace("__DATA__", payload))
    for name, table in rows.items():
        write(root / (name + ".csv"), table)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    report(p.parse_args().root)
