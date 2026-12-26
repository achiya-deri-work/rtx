"""Replay prior MXFP8 schedules against the same fresh NVFP4 snapshot."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import torch

import rtx
from rtx.autotune.first_hit import tune_first_hit
from rtx.experimental_eden_layers import EdenProjection
from rtx.fp8 import MXFP8PrequantConfig
from rtx.inference_autotune import (
    weight_prequant_config_from_dict,
    weight_prequant_config_id,
)

from .profile_eden_inference import linear, paired, record


def compare(cache, policies):
    torch.manual_seed(711)
    x = torch.randn(512, 768, device="cuda", dtype=torch.bfloat16)
    changed = torch.randn_like(x)
    raw = linear(768, 2304)
    raw.weight.normal_(std=0.02)
    ref = x.float() @ raw.weight.float().T
    src = EdenProjection(raw.weight)
    doc = {
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
        "shape": [512, 768, 2304],
        "mx": [],
    }
    policy = rtx.AutotunePolicy.preset("extensive", max_trials=4, max_seconds=60)
    with rtx.inference(cache_dir=cache, policy=policy) as session:
        nv = session.prepare(src)

        def verify_cache(*args, **kwargs):
            result = tune_first_hit(*args, **kwargs)
            if result.session_id != "cache" or result.evaluated_trials:
                raise ValueError("Unexpected retune")
            doc["nv_reuse_trials"] = result.evaluated_trials
            return result

        with patch("rtx.autotune.frozen_situ.tune_first_hit", verify_cache):
            b, doc["nv"] = record(nv, x, changed, ref)
        doc["nv_plan"] = asdict(nv._plans[x.device, 512])
        if not nv(x).equal(src(x)):
            raise ValueError("Changed NVFP4 output")
        expected = None
        for row in policies:
            cfg = weight_prequant_config_from_dict(row["config"])
            if row["config_id"] != weight_prequant_config_id(cfg):
                raise ValueError("Changed MXFP8 config")
            resolved = MXFP8PrequantConfig(
                quant=cfg.quant_x,
                weight_quant=cfg.weight_packing_quant(),
                gemm=cfg.gemm,
                quant_launches="separate",
                l2_fetch_granularity=cfg.l2_fetch_granularity,
            )
            mx = session.prepare(
                raw, config=rtx.MXFP8WeightOnlyConfig(dynamic_config=resolved)
            )
            a, stats = record(mx, x, changed, ref)
            if expected is None:
                expected = a[1].clone()
            else:
                torch.testing.assert_close(a[1], expected, rtol=0, atol=0)
            speed = paired(a[0], b[0])
            print(row["config_id"], speed["us"], speed["speedup"], flush=True)
            doc["mx"].append(
                {
                    "stats": stats,
                    "config_id": row["config_id"],
                    "config": row["config"],
                    **speed,
                }
            )
    return doc


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("policies", type=Path)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        result = compare(a.cache, json.loads(a.policies.read_text()))
    a.output.write_text(json.dumps(result, allow_nan=False) + "\n")
