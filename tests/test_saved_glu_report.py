"""Paired comparisons require matched training streams, recipes and validation totals."""
import math

import pytest

from benchmarks.report_saved_glu import report


def run(arm, seed, bits):
    score = dict(bits=bits, targets=2, accuracy=0.5, batches=[[2 * bits * math.log(2), 2, 1]])
    return dict(meta=dict(task="bidi", activation="silu", seed=seed, steps=1),
                arm=arm, policy=arm, initial=str(seed), stream=str(seed), parameters=42,
                curve=[dict(step=1, digest=str(seed), bits=bits)], native=score, common=score,
                history=[[bits, 0.5]])


def test_paired_delta():
    group = report([run("saved", 2, 3), run("bf16", 1, 1), run("bf16", 2, 4), run("saved", 1, 2)])
    result = group["bidi_silu_encoder"]["results"]["saved"]["common"]
    assert result["by_seed"] == pytest.approx([1, -1])
    assert result["delta"] == pytest.approx(0)


@pytest.mark.parametrize("issue", ["stream", "initial", "duplicate", "nonfinite", "target", "missing"])
def test_reject_invalid_comparison(issue):
    b = run("saved", 1, 1.2)
    inputs = [run("bf16", 1, 1.1), b]
    if issue == "stream":
        b["stream"] = b["curve"][0]["digest"] = "different"
    elif issue == "initial":
        b["initial"] = "different"
    elif issue == "duplicate":
        inputs.append(b)
    elif issue == "nonfinite":
        b["history"][0][1] = math.inf
    elif issue == "target":
        b["common"]["targets"] += 1
    else:
        inputs.append(run("bf16", 2, 1.1))
    with pytest.raises(ValueError):
        report(inputs)
