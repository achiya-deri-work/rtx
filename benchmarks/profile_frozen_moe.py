"""Paired dynamic versus packed NVFP4 SiTU MoE including routing and one shared expert."""

import argparse
import json
import time
from pathlib import Path

import torch

import rtx
from rtx.routing import RoutingKernelConfig

from .compare_situ_inference import SHAPES, capture, measure


def layer(e, d, k, native=True, device="cuda"):
    options = {}
    if native:
        options["config"] = RoutingKernelConfig(
            qb_backend="native_warp",
            metadata_backend="cute",
            quota_cache_items=4,
            quota_threads=256,
            quota_early_exit=True,
            flat_row_backend="warp",
            flat_column_shards_forward=8,
            flat_column_shards_backward=8,
        )
    src = rtx.BalancedMoE(
        d,
        e,
        128,
        top_k=k,
        shared_hidden_features=512,
        num_shared_experts=1,
        backend="nvfp4_situ_eden",
        situ_route_gradient="hidden",
        situ_rotation_size=16,
        situ_square_weights=True,
        autotune="off",
        router_options=options,
        device=device,
    )
    with torch.no_grad():
        src.router.projection_weight.normal_(0, 0.02)
    return src


def size(m):
    # VirtualLayer exposes packed storage and the optimizer's aliases to it.
    stores = {
        (t.device, t.untyped_storage().data_ptr()): t.untyped_storage().nbytes()
        for t in (*m.parameters(), *m.buffers())
    }
    return sum(stores.values())


def stamp():
    torch.cuda.synchronize()
    return time.perf_counter()


def compare(shape, cache, native):
    torch.manual_seed(711)
    e, c, k, d, _ = shape
    src = layer(e, d, k, native)
    x = torch.randn(e * c // k, d, device="cuda", dtype=torch.bfloat16)
    start = stamp()
    with rtx.inference(src, cache_dir=cache) as frozen:
        packed = stamp()
        result = frozen(x)
        first = stamp()
        assert torch.equal(result, src(x))
        a, y = capture(src, (x,))
        b, z = capture(frozen, (x,))
        torch.testing.assert_close(z, y, rtol=0, atol=0)
        # Neither routes nor input scales may freeze at capture time.
        x.neg_()
        a.replay()
        b.replay()
        torch.testing.assert_close(z, y, rtol=0, atol=0)
        assert not torch.equal(result, z)
        x.neg_()
        timing = measure({"A": a, "B": b}, 32)
        return dict(
            shape=shape,
            plan=vars(next(iter(frozen._plans.values()))),
            source_bytes=size(src),
            packed_bytes=size(frozen),
            setup_s=packed - start,
            first_s=first - packed,
            **timing,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("indices", type=int, nargs="+")
    parser.add_argument("--default-router", action="store_true")
    args = parser.parse_args()
    report = {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "A": "dynamic_nv",
        "B": "packed_nv",
        "router": "default" if args.default_router else "native_warp",
        "rows": [],
    }
    with torch.cuda.stream(torch.cuda.Stream()):
        for i in args.indices:
            torch.compiler.reset()
            row = compare(SHAPES[i], args.cache, not args.default_router)
            report["rows"].append(row)
            print(i, row["ms"], row["speedup"], flush=True)
            args.output.write_text(json.dumps(report, allow_nan=False) + "\n")
