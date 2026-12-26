"""Compare first use of eight E128 routers with and without code reuse."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch

from rtx import _routing_hard as hard
from rtx.experimental_e128 import E128Router


def digest(groups):
    h = sha256()
    for group in groups:
        for tensor in group:
            h.update(tensor.contiguous().view(torch.uint8).cpu().numpy())
    return h.hexdigest()


@torch.inference_mode()
def evaluate(routers, x, share):
    hard._clear_runtime_caches()
    fn = hard._inference_key

    def key(*args):
        return fn(*args) if share else None

    built = []
    compile_body = hard._compile_body

    def track(*args):
        built.append(True)
        return compile_body(*args)

    with (
        patch.object(hard, "_inference_key", key),
        patch.object(hard, "_compile_body", track),
    ):
        torch.cuda.synchronize()
        start = perf_counter()
        first = [routers[0](x)]
        torch.cuda.synchronize()
        middle = perf_counter()
        first.extend(r(x) for r in routers[1:])
        torch.cuda.synchronize()
        end = perf_counter()
    assert len(built) == (3 if share else 24), len(built)
    graph = torch.cuda.CUDAGraph()
    buf = x.clone()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        outputs = [r(buf) for r in routers]
    expected = digest(first)
    assert len({digest([g]) for g in first}) == 8
    for value in (-x, x):
        buf.copy_(value)
        graph.replay()
        torch.cuda.synchronize()
        for r, g in zip(routers, outputs, strict=True):
            ref = r(value)
            assert all(torch.equal(a, b) for a, b in zip(ref, g, strict=True))
    assert digest(outputs) == expected
    return {
        "shared": share,
        "builds": len(built),
        "digest": expected,
        "first_s": middle - start,
        "next_seven_s": end - middle,
        "total_s": end - start,
    }


def run(board, path):
    torch.manual_seed(44)
    torch.use_deterministic_algorithms(True)
    d = {
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
        "board": board,
        "rows": [],
    }
    for b in (1, 64):
        routers = [E128Router(768, device="cuda").for_inference(b) for _ in range(8)]
        x = torch.randn(512 * b, 768, device="cuda", dtype=torch.bfloat16)
        # Both arms start after this shape's first Inductor and CuTe compilation.
        with torch.inference_mode():
            routers[0](x)
        order = (False, True, True, False)
        for share in order:
            row = evaluate(routers, x, share ^ bool(board))
            print(b, row, flush=True)
            d["rows"].append({"batch": b, **row})
        assert len({r["digest"] for r in d["rows"][-4:]}) == 1
    with path.open("x") as f:
        json.dump(d, f, allow_nan=False, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    p.add_argument("output", type=Path)
    args = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args.board, args.output)
