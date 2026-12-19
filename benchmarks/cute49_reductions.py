"""CuTe extension warp reductions for packed persistent Sinkhorn forward and backward."""

import json
import sys
from pathlib import Path

import cutlass
import torch
from cutlass import Float32, Int32, cute
from cutlass._mlir.dialects import arith
from cutlass.cute import experimental as ext

from benchmarks.cute49_trials import graph, measure
from rtx.kernels.routing_varlen import PersistentPoolSinkhorn, build, fake


class Extension(PersistentPoolSinkhorn):
    @cute.jit
    def warp_reduce(self, value, maximum: cutlass.Constexpr):
        src = cute.make_rmem_tensor((1,), Float32)
        dst = cute.make_rmem_tensor((1,), Float32)
        src[0] = value
        ext.warp_reduce(
            src,
            dst,
            cute.make_layout(32),
            ext.OperationTypeEnum.REDUCE_DOWN_SHUFFLE,
            arith.maxnumf if cutlass.const_expr(maximum) else arith.addf,
        )
        return dst[0]


def compare(b, e, k, length):
    steps = 4
    lengths = [length, length // 2, 0, length // 2] * (b // 4)
    n = sum(lengths)

    def f(size):
        return torch.empty(size, device="cuda")

    x, dy = f(n * e).normal_(), f(n * e).normal_()
    cu = torch.tensor([0, *lengths], device="cuda", dtype=torch.int32).cumsum(
        0, dtype=torch.int32
    )
    ids = torch.arange(n, device="cuda", dtype=torch.int32)
    spec = [fake(Float32, j) for j in (n * e, 2 * steps * n * e, n * e)]
    spec.extend([fake(Int32, b + 1), fake(Int32, n), fake(Float32, n * e)])
    runs, owners, errors = {}, [], []
    for name, cls in (("base", PersistentPoolSinkhorn), ("extension", Extension)):
        fw, bw = [
            build(cls(n, e, b, k, steps, length, 256, back), *spec)
            for back in (False, True)
        ]
        history, logp, prob, dx = f(2 * steps * n * e), f(n * e), f(n * e), f(n * e)

        def step(fw=fw, bw=bw, history=history, logp=logp, prob=prob, dx=dx):
            fw(x, history, logp, cu, ids, prob)
            bw(dy, history, dx, cu, ids, prob)

        owners.append((fw, bw, history, logp, prob, dx))
        runs[name] = graph(step)
        if name == "extension":
            for ref, t in zip(owners[0][2:], owners[1][2:], strict=True):
                torch.testing.assert_close(t, ref, atol=1e-5, rtol=1e-5)
                errors.append((ref - t).abs().max().item())
    result = measure(runs, 5, "--quick" in sys.argv)
    result["max_abs"] = errors
    return result


if __name__ == "__main__":
    torch.manual_seed(711)
    data = {}
    with torch.cuda.stream(torch.cuda.Stream()):
        for shape in [(16, 24, 4, 384), (64, 36, 6, 384), (128, 32, 4, 256)]:
            result = compare(*shape)
            data[str(shape)] = result
            print(shape, result["speedup"], result["max_abs"])
            Path(sys.argv[1]).write_text(json.dumps(data, indent=2) + "\n")
