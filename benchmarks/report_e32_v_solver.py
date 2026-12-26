"""Verify the same-state Muon dX/dW crossover and the subspace intervention."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import report_masked_e32_periods as periods
from .report_e32_masked import OPTS, SEEDS, write

trace = periods.trace
ROOT = trace.ROOT.parent / "v_weight"
STEPS = tuple(s for s in trace.STEPS if s in (1, 16, 32, 64) or s >= 384)
KEYS = ("dw", "dx", "nv")
SOURCES = (
    "e32_v_solver",
    "masked_e32_spectrum",
    "masked_e32_gradients",
    "trace_masked_e32_gradients",
)


def changes(rows):
    # Same reference denominator across interventions. Positive values
    # indicate smaller squared error from replacing that set of derivatives.
    dw, dx, nv = rows
    return {
        "nv": np.median(nv),
        "dw": np.median(dw),
        "dx": np.median(dx),
        "dw_drop": np.median(1 - (dw / nv) ** 2),
        "dx_drop": np.median(1 - (dx / nv) ** 2),
        "dw_closer": int(np.sum(dw < dx)),
        "dx_closer": int(np.sum(dx < dw)),
        "states": nv.size,
    }


def compare(x, fields, opt, *, block=None):
    for window, sel in (
        ("early", np.array(trace.STEPS) <= 64),
        ("late", np.array(trace.STEPS) >= 384),
    ):
        for j, stage in enumerate(fields):
            for role in ("q", "k", "v", "o", "attention", "shared", "routed"):
                if block is not None and role not in ("q", "k", "v", "o"):
                    continue
                span = slice(None) if block is None else slice(block, block + 1)
                z = x[:, sel, :, j, span, trace.SLICES[role]].sum(axis=(-3, -2))
                err = [
                    np.sqrt(
                        z[:, :, trace.KEYS.index(k), 2]
                        / z[:, :, trace.KEYS.index(k), 0]
                    )
                    for k in KEYS
                ]
                yield {
                    "opt": opt,
                    "window": window,
                    "stage": stage,
                    "role": role,
                    **changes(err),
                }


def verify(name, z, test, ref, old, fields):
    size = {"v": 48, "o": 6}[name]
    assert z.shape == (len(STEPS), 3, 8, size, 9) and test.shape == (
        len(STEPS),
        3,
        size,
        6,
    )
    assert (
        np.isfinite(z).all()
        and z.min() >= 0
        and np.isfinite(test).all()
        and test.min() >= 0
    )
    assert (z[..., 7] == 1).all() and (z[..., 3] <= z[..., 2] * 1.001 + 1e-15).all()
    assert (z[:, :, 0, :, 4] <= 0.01001 * z[:, :, 0, :, 0] + 1e-15).all()
    assert (z[..., 5] <= z[..., 2] * 1.0001 + 1e-15).all()
    for i in (0, 4, 6, 7):
        np.testing.assert_array_equal(
            z[..., i], np.broadcast_to(z[:, :1, :, :, i], z[..., i].shape)
        )
    np.testing.assert_allclose(
        test[..., 0] + test[..., 1], z[:, :, 0, :, 2], rtol=2e-5, atol=1e-18
    )
    np.testing.assert_allclose(test[..., 1], z[:, :, 0, :, 5], rtol=2e-5, atol=1e-18)
    for i, t in enumerate(STEPS):
        for j, k in enumerate(KEYS):
            x = old[
                trace.STEPS.index(t),
                trace.KEYS.index(k),
                fields.index("look"),
                :,
                trace.SLICES[name],
            ]
            np.testing.assert_allclose(
                z[i, j, 0, :, :3], x.reshape(-1, 3), rtol=1e-5, atol=1e-18
            )
        if t in periods.SPECTRUM:
            # Identical FP32 reference and production step on overlapping states.
            p = periods.SPECTRUM.index(t)
            np.testing.assert_allclose(z[i, 2], ref[name][p], rtol=2e-5, atol=1e-15)
            np.testing.assert_allclose(
                test[i, 2, :, 4:],
                ref[name + "_error"][p, :, ::-1],
                rtol=2e-5,
                atol=1e-15,
            )


def load(root, seed, old, fields, info):
    result = {}
    with (
        np.load(root / f"paths{seed}.npz", allow_pickle=False) as f,
        np.load(periods.ROOT / f"spectrum{seed}.npz", allow_pickle=False) as ref,
    ):
        header = json.loads(f["metadata"].item())
        periods.check_source(header, SOURCES)
        assert header["meta"] == info["meta"]
        assert tuple(header["keys"]) == KEYS and tuple(header["steps"]) == STEPS
        assert tuple(header["stages"]) == periods.STAGES
        assert json.loads(ref["metadata"].item())["meta"] == info["meta"]
        for name in ("v", "o"):
            z = f[name].astype(float)
            test = f[name + "_split"].astype(float)
            verify(name, z, test, ref, old, fields)
            result[name] = (z.sum(-2), test.sum(-2))
    return result


def report(root=ROOT):
    stages, solver, subspaces, states = [], [], [], []
    blocks = []
    solutions = []
    for opt in OPTS:
        xs = []
        for seed in SEEDS:
            old, fields, info = trace.read(trace.ROOT, opt, seed)
            xs.append(old[:, :3])
            if opt == "muon":
                solutions.append(load(root, seed, old, fields, info))
        assert trace.KEYS[:3] == ("nv", "dw", "dx")
        samples = np.stack(xs)
        stages.extend(compare(samples, fields, opt))
        for block in range(6):
            blocks.extend(
                {"block": block + 1, **row}
                for row in compare(samples, fields, opt, block=block)
            )
    for role in ("v", "o"):
        z, test = (
            np.stack(part) for part in zip(*(s[role] for s in solutions), strict=True)
        )
        for window, sel in (
            ("early", np.array(STEPS) <= 64),
            ("late", np.array(STEPS) >= 384),
        ):
            for j, stage in enumerate(periods.STAGES):
                y = z[:, sel][:, :, :, j]
                errs = np.sqrt(y[..., 2] / y[..., 0])
                solver.append(
                    {
                        "role": role,
                        "window": window,
                        "stage": stage,
                        **changes(np.moveaxis(errs, -1, 0)),
                    }
                )
                for seed, values in zip(SEEDS, errs, strict=True):
                    for step, sample in zip(np.array(STEPS)[sel], values, strict=True):
                        states.append(
                            {
                                "role": role,
                                "seed": seed,
                                "step": step,
                                "stage": stage,
                                **dict(zip(KEYS, sample, strict=True)),
                            }
                        )
            for j, k in enumerate(KEYS):
                y = z[:, sel][:, :, j]
                s = test[:, sel][:, :, j]
                base = y[:, :, -2, 2]
                assert base.min() > 0
                subspaces.append(
                    {
                        "role": role,
                        "window": window,
                        "key": k,
                        "low_in": np.median(s[:, :, 1] / y[:, :, 0, 2]),
                        "low_out": np.median(y[:, :, -2, 5] / base),
                        "leading_only": np.median(s[:, :, 2] / base),
                        "low_only": np.median(s[:, :, 3] / base),
                        "leading_only_wins": int((s[:, :, 2] < s[:, :, 3]).sum()),
                        "actual_vs_fp32": np.median(
                            np.sqrt(s[:, :, 4] / y[:, :, -1, 1])
                        ),
                        "states": base.size,
                    }
                )
    return {
        "depth": blocks,
        "paths": stages,
        "solver": solver,
        "subspaces": subspaces,
        "states": states,
    }


def render(tables):
    template = Path(__file__).with_name("plot_e32_v_solver.html").read_text()
    return template.replace(
        "__E32_SOLVER__",
        json.dumps(
            {k: tables[k] for k in ("solver", "paths", "subspaces", "depth")},
            allow_nan=False,
            separators=(",", ":"),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    root = p.parse_args().root
    tables = report(root)
    for name, rows in tables.items():
        write(root / f"{name}.csv", rows)
    (root / "solver.html").write_text(render(tables))
