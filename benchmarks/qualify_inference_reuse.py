"""Check packed setup, fresh-process cache reuse and graph replay on SM120."""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from statistics import median, quantiles
from unittest.mock import patch

import torch
from torch import nn

import rtx
from rtx.autotune.winners import list_runtime_winners
from rtx.ptq import _release_async_packing_sources, _selected_linears

from .compare_situ_experts import ORDERS
from .profile_inference_session import elapsed


def stats(ts):
    q = quantiles(ts, n=100, method="inclusive")
    return {"n": len(ts), "p50": median(ts), "p95": q[94], "p99": q[98]}


def linear(d, n):
    return nn.Linear(d, n, device="cuda", dtype=torch.bfloat16, bias=False)


@torch.inference_mode(False)
@torch.no_grad()
def serial(src, config, session):
    """Reproduce the original per-module conversion for ordinary linears."""
    cfg = replace(
        config,
        autotune="balanced",
        tuning_policy=session.policy,
        autotune_cache_dir=session.cache_dir,
    )
    memo = {
        id(m): rtx.quantize_(m, cfg)
        for m, _ in _selected_linears(src, None, require_cuda=True)
    }
    _release_async_packing_sources([t for p in memo.values() for t in p.buffers()])
    return deepcopy(src, memo).eval()


def check_setup(root):
    torch.manual_seed(711)
    src = nn.ModuleList([linear(768, 768) for _ in range(24)])
    rows = {}
    configs = {
        "MXFP8": rtx.MXFP8WeightOnlyConfig(),
        "NVFP4": rtx.NVFP4WeightOnlyConfig(),
    }
    with rtx.inference(cache_dir=root) as session:
        for fmt, config in configs.items():
            a = serial(src, config, session)
            b = session.prepare(src, config=config)
            ref, new = a.state_dict(), b.state_dict()
            assert ref.keys() == new.keys()
            for k, x in ref.items():
                torch.testing.assert_close(x, new[k], atol=0, rtol=0)
            assert not list(b.parameters())
            rows[fmt] = {
                "resident_bytes": sum(x.nbytes for x in b.buffers()),
                "groups_ms": [],
            }
            del a, b, ref, new
        for i, order in enumerate(ORDERS):
            if i:
                time.sleep(4)
            for fmt in list(configs)[:: 1 if i % 2 == 0 else -1]:
                cfg = configs[fmt]
                group = {"A": [], "B": [], "order": order}
                for key in order:
                    fn = serial if key == "A" else None
                    packed, seconds = elapsed(
                        lambda fn=fn, cfg=cfg: (
                            fn(src, cfg, session)
                            if fn
                            else session.prepare(src, config=cfg)
                        )
                    )
                    group[key].append(seconds * 1000)
                    del packed
                rows[fmt]["groups_ms"].append(group)
    for row in rows.values():
        gs = row["groups_ms"]
        row["ms"] = {k: stats([t for g in gs for t in g[k]]) for k in "AB"}
        row["speedup"] = 1 / median(median(g["B"]) / median(g["A"]) for g in gs)
        print(row["ms"], row["speedup"], flush=True)
    return {"layers": 24, "d": 768, "A": "serial", "B": "batched", "formats": rows}


def digest(x):
    return hashlib.sha256(
        x.contiguous().view(torch.uint8).cpu().numpy().tobytes()
    ).hexdigest()


def qualify(fmt, root, policy, replay):
    torch.manual_seed(711)
    cfg = getattr(rtx, fmt + "WeightOnlyConfig")()
    src = linear(768, 2304)
    x = torch.randn(512, 768, device="cuda", dtype=torch.bfloat16)
    ref = x.float() @ src.weight.detach().float().T
    scope = (
        patch(
            "rtx.autotune.runtime.run_runtime_config_tuner",
            side_effect=AssertionError("Unexpected retune"),
        )
        if replay
        else nullcontext()
    )
    with scope, rtx.inference(policy=policy, cache_dir=root) as session:
        packed, prep = elapsed(lambda: session.prepare(src, config=cfg))
        y, first = elapsed(lambda: packed(x))
        error = ((y.float() - ref).norm() / ref.norm()).item()
        assert error < 0.35 and y.isfinite().all()
        assert torch.equal(y, packed(x))
        fn = torch.compile(
            packed, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
        )
        assert torch.equal(y, fn(x))
        changed = torch.randn_like(x)
        z = packed(changed)
        assert not torch.equal(z, y)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            out = fn(x)
        graph.replay()
        assert torch.equal(out, y)
        x.copy_(changed)
        graph.replay()
        assert torch.equal(z, out)
        times = []
        start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        for _ in range(32):
            start.record()
            for _ in range(64):
                graph.replay()
            stop.record()
            stop.synchronize()
            times.append(1000 * start.elapsed_time(stop) / 64)
        winners = list_runtime_winners(root=root)
        assert len(winners) == 1 and winners[0]["valid"], [
            w.get("family") for w in winners
        ]
        w = winners[0]
        assert w["family"] == fmt.lower() + "_weight_prequant_fwd"
        print(fmt, replay, prep, first, stats(times), flush=True)
        return {
            "prepare_s": prep,
            "first_s": first,
            "relative_l2": error,
            "replay_us": stats(times),
            "block_us": times,
            "family": w["family"],
            "winner": w["config_id"],
            "file_sha256": hashlib.sha256(Path(w["path"]).read_bytes()).hexdigest(),
            "output_sha256": [digest(y), digest(z)],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--effort", default="extensive")
    parser.add_argument("--stage", choices=["setup", "build", "reuse"])
    args = parser.parse_args()
    if not args.stage:
        args.root.mkdir(parents=True, exist_ok=False)
        if args.out.exists():
            raise FileExistsError(args.out)
        for stage in ("setup", "build", "reuse"):
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "benchmarks.qualify_inference_reuse",
                    *sys.argv[1:],
                    "--stage",
                    stage,
                ],
                check=True,
            )
        return
    with torch.cuda.stream(torch.cuda.Stream()):
        if args.stage == "setup":
            report = {
                "gpu": torch.cuda.get_device_name(),
                "torch": torch.__version__,
                "effort": args.effort,
                "setup": check_setup(args.root),
                "projection_shape_mnk": [512, 2304, 768],
                "replays_per_block": 64,
            }
            args.out.write_text(json.dumps(report, allow_nan=False) + "\n")
            return
        report = json.loads(args.out.read_text())
        rows = report.setdefault(args.stage, {})
        reuse = args.stage == "reuse"
        for fmt in ("MXFP8", "NVFP4"):
            if fmt in rows:
                continue
            row = qualify(
                fmt, args.root / fmt, rtx.AutotunePolicy.preset(args.effort), reuse
            )
            if reuse:
                for key in ("output_sha256", "file_sha256", "winner"):
                    assert row[key] == report["build"][fmt][key], key
            rows[fmt] = row
            args.out.write_text(json.dumps(report, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
