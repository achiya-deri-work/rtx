"""Check SiTU spectral energy against the full gradient trace and report Muon stages."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import report_masked_gradient_trace as prior
from .report_e32_masked import OPTS, SEEDS, write

DEFAULT = prior.DEFAULT.parent / "spectrum"
RANKS = (8, 32, 128, 256)


def read(root, opt, seed):
    parent, history = prior.read(prior.DEFAULT, opt, seed)
    digest = sha256((prior.DEFAULT / f"{opt}{seed}.npz").read_bytes()).hexdigest()
    with np.load(root / f"spectrum_{opt}{seed}.npz", allow_pickle=False) as f:
        meta = json.loads(f["metadata"].item())
        x = f["data"].astype(float)
        e = f["edits"].astype(float)
    assert meta["opt"] == opt and meta["seed"] == seed and meta["archive"] == digest
    for name, h in meta["source"].items():
        assert sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() == h
    fields = meta["fields"]
    assert fields == [
        s for s in parent["fields"] if s not in ("clip", "weight", "visible")
    ]
    assert meta["roles"] == list(prior.ROLES[-3:])
    assert meta["cuts"] == [0, 1, 8, 32, 64, 128, 256, 384, 512]
    assert meta["steps"] == [1, 32, 64, 128, 256, *parent["steps"][-11:]]
    assert x.shape == (16, 2, len(fields), 5, 18, 8)
    assert e.shape == ((16, 2, 4, 2, 18) if opt == "muon" else (16, 0))
    assert np.isfinite(x).all() and (x >= 0).all()
    assert np.isfinite(e).all() and (e >= 0).all()
    h = history[[parent["steps"].index(t) for t in meta["steps"]], :3]
    h = h[:, :, [parent["fields"].index(s) for s in fields], :, 25:].reshape(
        16, 3, len(fields), 18, 6
    )
    expected = np.concatenate(
        [h[:, 0, :, :, :3].swapaxes(-1, -2), h[:, 1:, :, :, 2].swapaxes(1, 2)], axis=2
    )
    for j in range(2):
        np.testing.assert_allclose(x[:, j].sum(-1), expected, rtol=1e-5, atol=1e-24)
    it = None
    if opt == "muon":
        with np.load(root / f"iterations_muon{seed}.npz", allow_pickle=False) as f:
            info = json.loads(f["metadata"].item())
            it = f["data"].astype(float)
        assert (
            info["seed"] == seed
            and info["archive"] == digest
            and info["steps"] == parent["steps"]
        )
        assert (
            info["source"]
            == sha256(
                Path(__file__).with_name("trace_muon_iterations.py").read_bytes()
            ).hexdigest()
        )
        assert info["pairs"] == ["bf16", "fp32", "round_mx", "round_nv"]
        assert (
            it.shape == (25, 6, 4, 6, 28, 3) and np.isfinite(it).all() and it.min() >= 0
        )
        np.testing.assert_allclose(
            it[:, -1, 0],
            history[:, 0, parent["fields"].index("solve"), :, :, :3],
            rtol=1e-5,
            atol=1e-24,
        )
        for j in (0, 1):
            np.testing.assert_array_equal(it[:, :, j + 2, ..., 0], it[:, :, 1, ..., j])
            np.testing.assert_array_equal(it[:, :, j + 2, ..., 1], it[:, :, 0, ..., j])
    return meta, x, e, it


def stages(it):
    rows = []
    groups = {"all": slice(None), "situ": slice(25, None)}
    start = 0
    for role, n in zip(prior.ROLES, prior.WIDTHS, strict=True):
        groups[role] = slice(start, start + n)
        start += n
    for role, s in groups.items():
        z = it[..., s, :].sum(axis=(-2, -3))
        for window, t in (("first", slice(0, 1)), ("late", slice(-11, None))):
            for i in range(6):
                m = z[:, t, i]
                rel = np.median(np.sqrt(m[..., 2] / m[..., 0]), axis=(0, 1))
                rows.append(
                    {
                        "window": window,
                        "role": role,
                        "iteration": i,
                        "bf16": rel[0],
                        "fp32": rel[1],
                        "round_mx": rel[2],
                        "round_nv": rel[3],
                        "bf16_ratio": np.median(np.sqrt(m[:, :, 0, 1] / m[:, :, 0, 0])),
                    }
                )
    return rows


def report(root):
    rows, edits = [], []
    for opt in OPTS:
        samples = [read(root, opt, s) for s in SEEDS]
        meta = samples[0][0]
        x = np.concatenate([s[1][-11:] for s in samples])
        if opt == "muon":
            e = np.concatenate([s[2][-11:] for s in samples])
            it = np.stack([s[3] for s in samples])
            write(root / "iterations.csv", stages(it))
        for j, basis in enumerate(("mx", "nv")):
            for role, sel in (
                ("situ", slice(None)),
                ("gate", slice(0, None, 3)),
                ("up", slice(1, None, 3)),
                ("down", slice(2, None, 3)),
            ):
                vals = x[:, j, :, :, sel, :].sum(-2)
                for i, f in enumerate(meta["fields"]):
                    y = vals[:, i]
                    a, b, d, local, prop = y.sum(-1).T
                    for rank in RANKS:
                        top = y[:, :, : meta["cuts"].index(rank)].sum(-1)
                        rows.append(
                            {
                                "opt": opt,
                                "basis": basis,
                                "role": role,
                                "field": f,
                                "rank": rank,
                                "ref_top": np.median(top[:, 0] / a),
                                "nv_top": np.median(top[:, 1] / b),
                                "diff_top": np.median(top[:, 2] / d),
                                "relative": np.median(np.sqrt(d / a)),
                                "local_sq_over_diff": np.median(local / d),
                                "prop_sq_over_diff": np.median(prop / d),
                            }
                        )
                if opt == "muon":
                    denom = vals[:, meta["fields"].index("solve"), 2].sum(-1)
                    for k, rank in enumerate(RANKS):
                        err = np.sqrt(e[:, j, k, :, sel].sum(-1) / denom[:, None])
                        edits.append(
                            {
                                "basis": basis,
                                "role": role,
                                "rank": rank,
                                "keep_top": np.median(err[:, 0]),
                                "keep_rest": np.median(err[:, 1]),
                            }
                        )
    write(root / "spectrum.csv", rows)
    write(root / "edits.csv", edits)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT)
    report(p.parse_args().root)
