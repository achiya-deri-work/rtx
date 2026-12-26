"""Audit E32 common-state gradient switches and summarize matrix discrepancies."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from .report_e32_masked import OPTS, SEEDS, write
from .report_masked_stabilization import CONTROL

ROOT = CONTROL.parent / "gradients"
KEYS = (
    "nv",
    "dw",
    "dx",
    "routed_dw",
    "shared_dw",
    "qkv_dw",
    "out_dw",
    "routed_dx",
    "route",
    "shared_dx",
    "qkv_dx",
    "out_dx",
)
STEPS = (
    1,
    2,
    4,
    8,
    12,
    16,
    24,
    32,
    48,
    64,
    96,
    128,
    192,
    256,
    384,
    512,
    640,
    756,
    896,
    1024,
    1128,
    1221,
    1314,
    1407,
    1500,
)
SLICES = {
    "hidden": slice(124),
    "attention": slice(25),
    "q": slice(8),
    "k": slice(8, 16),
    "v": slice(16, 24),
    "o": slice(24, 25),
    "shared": slice(25, 28),
    "shared_gate": slice(25, 26),
    "shared_up": slice(26, 27),
    "shared_down": slice(27, 28),
    "routed": slice(28, 124),
    "routed_gate": slice(28, 92, 2),
    "routed_up": slice(29, 92, 2),
    "routed_down": slice(92, 124),
    "router": slice(124, 126),
    "router_proj": slice(124, 125),
    "expert_tokens": slice(125, 126),
}
W_SLICES = {
    "qkv_dw": slice(24),
    "out_dw": SLICES["o"],
    "shared_dw": SLICES["shared"],
    "routed_dw": SLICES["routed"],
}


def check_switches(data):
    raw = data[:, :, 0]
    np.testing.assert_array_equal(
        raw[..., 0], np.broadcast_to(raw[:, :1, ..., 0], raw[..., 0].shape)
    )
    # At fixed inputs, selecting only local weight gradients gives a splice
    # of native and dW. The global clip is applied after this point.
    base = raw[:, KEYS.index("nv")]
    dw = raw[:, KEYS.index("dw")]
    np.testing.assert_array_equal(base[:, :, 124:], dw[:, :, 124:])
    for k, s in W_SLICES.items():
        expected = base.copy()
        expected[:, :, s] = dw[:, :, s]
        np.testing.assert_array_equal(raw[:, KEYS.index(k)], expected)
        assert np.any(base[:, :, s] != dw[:, :, s])
    # The arriving derivatives use the full reference when all dX and route
    # derivatives switch. Router raw gradients must then equal the reference.
    assert not raw[:, KEYS.index("dx"), :, 124:, 2].any()
    for key in ("routed_dx", "shared_dx"):
        np.testing.assert_array_equal(
            raw[:, KEYS.index(key), -1, 25:], base[:, -1, 25:]
        )
    np.testing.assert_array_equal(
        raw[:, KEYS.index("route"), -1, 25:124], base[:, -1, 25:124]
    )
    np.testing.assert_array_equal(
        raw[:, KEYS.index("route"), -1, 124:], raw[:, KEYS.index("dx"), -1, 124:]
    )


def read(root, opt, seed):
    path = CONTROL / f"mlm{seed}{opt}{OPTS.index(opt)}.json"
    archive = path.read_bytes()
    target = json.loads(archive)
    with np.load(root / f"{opt}{seed}.npz", allow_pickle=False) as f:
        data = f["data"].astype(float)
        info = json.loads(f["metadata"].item())
    meta = info["meta"]
    assert meta["log_sha256"] == sha256(archive).hexdigest()
    for k in (
        "seed",
        "opt",
        "init",
        "torch",
        "device",
        "data",
        "validation",
        "steps",
        "router",
        "params",
    ):
        assert meta[k] == target[k]
    assert (
        meta["router"]["sinkhorn_tokens"] == 512 and meta["router"]["qb_tokens"] == 8192
    )
    assert info["source"] == {
        file: sha256(Path(__file__).with_name(file).read_bytes()).hexdigest()
        for file in ("masked_e32_gradients.py", "trace_masked_e32_gradients.py")
    }
    assert tuple(info["steps"]) == STEPS and tuple(info["keys"]) == KEYS
    fields = (
        ["raw", "clip", "moment"]
        + (["look"] if opt == "muon" else [])
        + ["update", "visible"]
    )
    assert info["fields"] == fields and data.shape == (
        25,
        len(KEYS),
        len(fields),
        6,
        126,
        3,
    )
    assert np.isfinite(data).all() and data.min() >= 0
    for t, logs in zip(STEPS, info["logs"], strict=True):
        assert logs["nv"] == target["history"]["publish"][t - 1]
        assert set(logs) == set(KEYS) | {"all"}
        for values in logs.values():
            assert (
                values[:2] == logs["nv"][:2]
                and np.isfinite(values).all()
                and values[2] > 0
            )
    check_switches(data)
    return data, fields, info


def metrics(x):
    a, b, d = np.moveaxis(x, -1, 0)
    assert a.min() > 0 and b.min() > 0
    err = np.sqrt(d / a)
    cosine = (a + b - d) / (2 * np.sqrt(a * b))
    assert abs(cosine).max() < 1 + 1e-5
    return {
        "relative": np.median(err),
        "p95": np.quantile(err, 0.95),
        "norm": np.median(np.sqrt(b / a)),
        "cosine": np.median(cosine.clip(-1, 1)),
    }


def tables(opt, x, fields):
    stages, spikes, local, experts = [], [], [], []
    t = np.array(STEPS)
    for window, sel in (("first", t == 1), ("early", t <= 64), ("late", t >= 384)):
        for fi, phase in enumerate(fields):
            samples = x[:, sel, :, fi]
            total = samples[:, :, :, :, :124, 2].sum(axis=(-1, -2))
            ref_total = samples[:, :, 0, :, :124, 0].sum(axis=(-1, -2))
            for role, s in SLICES.items():
                router = role.startswith("router") or role == "expert_tokens"
                if phase == "look" and router:
                    continue
                matrix = samples[:, :, :, :, s].sum(axis=(-3, -2))
                for j, key in enumerate(KEYS):
                    row = {
                        "opt": opt,
                        "window": window,
                        "stage": phase,
                        "role": role,
                        "key": key,
                    }
                    ratio = np.sqrt(matrix[:, :, j, 2] / matrix[:, :, 0, 2])
                    stages.append(
                        {
                            **row,
                            **metrics(matrix[:, :, j]),
                            "share": None
                            if router
                            else np.mean(matrix[:, :, j, 2] / total[:, :, j]),
                            "ref_share": None
                            if router
                            else np.mean(matrix[:, :, j, 0] / ref_total),
                            "vs_nv": np.median(ratio),
                            "closer": int((ratio < 1).sum()),
                            "states": ratio.size,
                        }
                    )
                if phase in ("raw", "update") and role in (
                    "routed_gate",
                    "routed_up",
                    "routed_down",
                ):
                    expert = samples[:, :, 0, :, s]
                    assert expert.shape[-2] == 32
                    a, b, d = np.moveaxis(expert, -1, 0)
                    active = a > 0
                    np.testing.assert_array_equal(active, b > 0)
                    assert active[:, :, :-1].all() and (d.sum(axis=-1) > 0).all()
                    ratio = np.sqrt(b[active] / a[active])
                    energy = d / d.sum(axis=-1, keepdims=True)
                    experts.append(
                        {
                            "opt": opt,
                            "window": window,
                            "stage": phase,
                            "role": role,
                            **metrics(expert[active]),
                            "zero_last_block": int((~active).sum()),
                            "last_block_observations": active[:, :, -1].size,
                            "p05_norm": np.quantile(ratio, 0.05),
                            "p95_norm": np.quantile(ratio, 0.95),
                            "top1": np.median(energy.max(axis=-1)),
                            "top4": np.median(
                                np.sort(energy, axis=-1)[..., -4:].sum(axis=-1)
                            ),
                            "effective_count": np.median(1 / (energy**2).sum(axis=-1)),
                            "matrices": a.size,
                        }
                    )
                if phase in ("raw", "update"):
                    for i in range(6):
                        values = samples[:, :, 0, i, s].sum(axis=-2)
                        local.append(
                            {
                                "opt": opt,
                                "window": window,
                                "stage": phase,
                                "block": i + 1,
                                "role": role,
                                **metrics(values),
                                "share": None
                                if router
                                else np.mean(values[..., 2] / total[:, :, 0]),
                            }
                        )
    for ti, step in enumerate(STEPS):
        for j, key in enumerate(KEYS):
            y = x[:, ti, j, 0, :, 16:24]
            assert y[..., 0].min() > 0
            ratio = np.sqrt(y[..., 1] / y[..., 0])
            spikes.append(
                {
                    "opt": opt,
                    "step": step,
                    "key": key,
                    "heads": ratio.size,
                    "over_110": int((ratio > 1.1).sum()),
                    "max": ratio.max(),
                    "median": np.median(ratio),
                }
            )
    timeline = []
    for phase in fields:
        for role in ("hidden", "attention", "shared", "routed", "v", "o", "router"):
            if phase == "look" and role == "router":
                continue
            h = x[:, :, 0, fields.index(phase), :, SLICES[role]].sum(axis=(-3, -2))
            for ti, step in enumerate(STEPS):
                v = h[:, ti]
                timeline.append(
                    {
                        "opt": opt,
                        "stage": phase,
                        "role": role,
                        "step": step,
                        **metrics(v),
                        "reference_l2": np.median(np.sqrt(v[:, 0])),
                        "nv_l2": np.median(np.sqrt(v[:, 1])),
                        "difference_l2": np.median(np.sqrt(v[:, 2])),
                    }
                )
    return stages, spikes, local, experts, timeline


def report(root):
    files = ("stages", "spikes", "blocks", "experts", "timeline")
    rows = {f: [] for f in files}
    for opt in OPTS:
        samples, fields, _ = zip(*(read(root, opt, s) for s in SEEDS), strict=True)
        for f, table in zip(
            files, tables(opt, np.stack(samples), fields[0]), strict=True
        ):
            rows[f].extend(table)
    for name, table in rows.items():
        write(root / (name + ".csv"), table)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    report(p.parse_args().root)
