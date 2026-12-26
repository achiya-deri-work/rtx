"""Both GPU orderings must compare equivalent overlap timing samples."""

import pytest

from benchmarks.probe_situ_h128_overlap import audit, model


@pytest.mark.parametrize("reverse", [True, False])
def test_overlap_ratios(reverse):
    groups = []
    for order in model.ORDERS:
        groups.append(
            [
                ("parallel", 1, 2, 3)
                if (letter == "B") ^ reverse
                else ("serial", 2, 2, 4)
                for letter in order
            ]
        )
    measured = {
        "groups": groups,
        "replays_per_sample": 12,
        "ms": {"serial": [2, 2, 4], "parallel": [1, 2, 3]},
    }
    assert audit(measured, reverse) == [[2, 1, 4 / 3]] * 4
    with pytest.raises(ValueError, match="order"):
        audit(measured, not reverse)
    groups[-1][0] = (groups[-1][0][0], 1, 2, 5)
    with pytest.raises(ValueError, match="event"):
        audit(measured, reverse)
