"""Check timing label reversal, shape restrictions, and the small-slot comparison."""

import pytest

from benchmarks.compare_situ_mx import mx_experts
from benchmarks.report_trained_moe_prefill import paired, study
from rtx._moe_execution import layout
from rtx.moe import _config_key


@pytest.mark.parametrize("slots", [16, 64, 1024])
def test_mx_layout(slots):
    shape = (slots * 8, 768, 32, slots, 4, 128)
    for v in [0, 1]:
        cfg = mx_experts(v, slots)
        layout(shape, _config_key(cfg), "situ_frozen_forward")
        if slots < 32:
            cfg = study.replace(
                cfg, prepared=study.replace(cfg.prepared, capacity_multiple=32)
            )
        layout(shape, _config_key(cfg), "situ_product_forward")


@pytest.mark.parametrize("reverse", [True, False])
def test_measurement_order(reverse):
    rows = []
    for g, order in enumerate(study.prof.ORDERS):
        for s in order:
            other = (s == "B") ^ reverse
            rows.append(
                {
                    "group": g,
                    "arm": "mx" if other else "nv",
                    "us": 15.0 if other else 10.0,
                }
            )
    rec = {
        "tokens": 8192,
        "other": "mx",
        "samples": rows,
        "nv_speedup": 1.5,
        "groups": [1.5] * 4,
        "nv_us": study.prof.stats([10.0] * 16),
        "other_us": study.prof.stats([15.0] * 16),
    }
    assert paired(rec, reverse)["min"] == 1.5
    with pytest.raises(ValueError, match="order"):
        paired(rec, not reverse)
    rows.pop()
    with pytest.raises(ValueError, match="timing"):
        paired(rec, reverse)


def test_quota_threshold_is_the_only_change():
    from benchmarks.report_trained_quota import check_configs

    def config(threshold, threads=256):
        return {
            "autotune": "off",
            "config": {
                "segmented_quotas": True,
                "quota_threshold": threshold,
                "quota_threads": threads,
            },
        }

    check_configs({"direct": config(1024), "segmented": config(512)})
    for bad in (config(513), config(512, 128)):
        with pytest.raises(ValueError, match="router settings"):
            check_configs({"direct": config(1024), "segmented": bad})
