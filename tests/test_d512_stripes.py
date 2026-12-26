"""Coverage of N stripes and held-out D512 reporting."""

from dataclasses import asdict

import pytest

from benchmarks import compare_d512_stripes as stripes
from benchmarks import report_d512_learning as learning
from rtx.configs.pingpong import pingpong_config


@pytest.mark.parametrize("width", stripes.STRIPES)
@pytest.mark.parametrize("k", [128, 256])
def test_schedule(width, k):
    cfg = stripes.Striped(**asdict(pingpong_config(fp4=True, swizzle=width, tile_k=k)))
    assert cfg.rejection(stripes.SHAPE) is None
    assert cfg.rejection(stripes.NVFP4Problem(8192, 1536, 512))
    m, n = 256, 12
    assert {
        (i // width % m, i // (m * width) * width + i % width) for i in range(m * n)
    } == {(r, c) for r in range(m) for c in range(n)}


@pytest.mark.parametrize("width", [True, 0, 5, 8, 24])
def test_bad_stripe(width):
    cfg = stripes.Striped(**asdict(pingpong_config(fp4=True, swizzle=width)))
    assert cfg.rejection(stripes.SHAPE)


def test_learning_view():
    html = learning.dashboard([])
    assert "D512 × 16" in html
    assert "AdamW" in html and "Paired mean" not in html
    assert 'value="m32"' in html and 'value="m16"' in html
    assert 'value="a32"' in html and 'value="a16"' in html


def test_joint_endpoint():
    series = [
        {
            "case": "D512",
            "budget": "matched",
            "step": 1200,
            "nv_step": 1200,
            "native_mx_loss": 1.0,
            "native_mx_acc": 76.0,
            "native_nv_loss": 1.1,
            "native_nv_acc": 76.1,
            "mx_s": 42,
            "nv_s": 32,
        }
    ]
    for i, acc in enumerate((76.1, 75.9, 76.0, 76.2)):
        series.append(
            {
                "budget": "time",
                "nv_step": 1300 + i * 50,
                "native_nv_acc": acc,
                "native_nv_loss": 0.99,
                "nv_s": 34 + i * 2,
            }
        )
    assert learning.endpoint(series, "native")["nv_step"] == 1400
    series[-1]["native_nv_loss"] = 1.01
    assert learning.endpoint(series, "native")["nv_step"] is None
