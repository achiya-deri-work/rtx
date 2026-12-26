"""Enforce the sustained precision replay gates on synthetic CPU records."""

import copy

import pytest

from benchmarks.train_situ_projection_rng import REMOVED, ROLES, ROOT, control, verify


def records():
    steps = [2600, 2700, 2800, 2900, 3000]
    base = {
        "torch": "2.15.0+cu132",
        "seed": 713,
        "opt": "muon",
        "params": 165584904,
        "device": "gpu1",
        "experts": 128,
        "tokens": 32768,
        "zero": [13.0, 0.01],
        "init": "hash",
        "data": "stream",
        "validation": "test",
        "reference": "ref",
        "protocol": "frozen",
        "independent_norms": True,
        "recipe": "nv",
        "step": 3800,
        "history": [[float(i), 0.5, 1] for i in range(3800)],
        "fixed": [
            {"step": i, "ms": float(i), "native": [0.62, 0.80], "bf16": [0.61, 0.81]}
            for i in steps
        ],
        "budget": [{"refstep": i, "ms": float(i)} for i in steps],
    }
    inline = copy.deepcopy(base)
    inline.update(
        inlined=dict.fromkeys(ROLES, 4),
        removed_uniform_bytes=REMOVED,
        study=control.signature(ROOT / "protocol.md"),
    )
    return inline, base, dict(base, recipe="mx")


def test_compare_to_shorter_common_prefix():
    run, base, mx = records()
    run["step"] += 1
    run["history"].append([1, 0.5, 1])
    assert verify(run, base, mx) == 3800
    assert REMOVED == 511713280


@pytest.mark.parametrize(
    "field", ["history", "bf16", "native", "stream", "pass", "timing"]
)
def test_verify_catches_changes(field):
    run, base, mx = records()
    if field == "history":
        run["history"][524][2] += 1e-5
    elif field in ("native", "bf16"):
        run["fixed"][-1][field][0] += 1e-6
    elif field == "stream":
        run["data"] = "other"
    elif field == "pass":
        run["inlined"]["routed"] -= 1
    else:
        run["budget"][0]["ms"] *= 1.01
    with pytest.raises(AssertionError):
        verify(run, base, mx)
