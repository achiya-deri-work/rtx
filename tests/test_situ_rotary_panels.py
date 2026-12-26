"""Contracts for paired projection forward panel screens."""

import json

import pytest
import torch

from benchmarks.report_situ_rotary_panels import screen
from benchmarks.screen_situ_rotary_panels import candidates
from benchmarks.situ_rotary_panels import panels


@pytest.mark.parametrize("m", [32768, 65536])
def test_rotary_panel_meta(m):
    def meta(*shape, dtype=torch.bfloat16):
        return torch.empty(*shape, dtype=dtype, device="meta")

    angle = meta(512, 32, dtype=torch.float32)
    proj, qk = panels(
        meta(m, 768),
        meta(2304, 768),
        meta(2, 64),
        angle,
        angle,
        8192,
        "plain",
        "stream",
    )
    assert proj.shape == (m // 512, 512, 2304)
    assert qk.shape == (2, m // 512, 512, 12, 64)
    assert qk.stride(0) == m * 768
    assert qk.is_contiguous() and proj.is_contiguous()


@pytest.mark.parametrize("mx", [False, True])
def test_separate_projection_controls(tmp_path, mx):
    plans = list(candidates("n2" if mx else "plain", mx))
    rows = [{"plan": None, "us": [300.0] * 10}]
    rows.extend({"plan": p, "us": [250.0] * 10} for p in plans)
    ref = {"device": "gpu", "tokens": 32768, "torch": "v"}
    record = {
        "gpu": "gpu",
        "tokens": 32768,
        "torch": "v",
        "attention": False,
        "mx": mx,
        "samples": rows,
    }
    path = tmp_path / "measurements.json"
    path.write_text(json.dumps(record))
    out = list(screen(path, ref, mx, False))
    assert len(out) == 29 and out[1]["speed"] == 1.2 and out[1]["wins"] == 10
    for a, b in [(not mx, False), (mx, True)]:
        with pytest.raises(AssertionError):
            list(screen(path, ref, a, b))
    rows[-1] = rows[1]
    path.write_text(json.dumps(record))
    with pytest.raises(AssertionError):
        list(screen(path, ref, mx, False))
