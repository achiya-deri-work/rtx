"""Zero-workspace strided GEMMs for the 303M full Muon experiment.

cuBLASLt can use a separate residual and destination. torch.baddbmm copies
the residual to the output before GEMM. These private plans live with the
trainer, choose an algorithm before capture and retain no tensor addresses.
"""

import ctypes as ct
import statistics
import weakref
from contextlib import ExitStack
from itertools import pairwise

import torch
from cuda.pathfinder import load_nvidia_dynamic_lib

from benchmarks.sparse_muon import A, B, C
from rtx.kernels.expert_gram_sym import SymGram
from rtx.kernels.expert_muon_apply import BF16Apply
from rtx.kernels.mxfp8_saved import launch

_P, _I, _F, _ref = ct.c_void_p, ct.c_int, ct.c_float, ct.byref
_BF16, _FP16, _FP32, _COMPUTE_32F = 14, 2, 0, 68
_BATCH_COUNT, _BATCH_STRIDE = 5, 6
_TRANS_A, _TRANS_B = 3, 4


class _Result(ct.Structure):
    # cublasLtMatmulHeuristicResult_t from CUDA 13 cublasLt.h
    _fields_ = [
        ("algo", ct.c_uint64 * 8),
        ("workspace", ct.c_size_t),
        ("status", _I),
        ("waves", _F),
        ("reserved", _I * 4),
    ]


class _Plan:
    """Column-major interpretation of contiguous PyTorch storage."""

    def __init__(self, owner, a, b, alpha, beta, trans_a=False, trans_b=False):
        self.owner = weakref.proxy(owner)
        self.alpha, self.beta = _F(alpha), _F(beta)
        self.desc = owner.create("MatmulDesc", _COMPUTE_32F, _FP32)
        for key, flag in [(_TRANS_A, trans_a), (_TRANS_B, trans_b)]:
            owner.set_attr("MatmulDesc", self.desc, key, _I(flag))
        x = a.mT if trans_a else a
        y = b.mT if trans_b else b
        residual = torch.randn(
            (len(a), y.shape[1], x.shape[2]),
            device=a.device,
            dtype=a.dtype,
            generator=owner.generator,
        )
        self.layouts = tuple(owner.layout(t) for t in (a, b, residual))
        self.output = self.layouts[-1]
        results = (_Result * 12)()
        count = _I()
        owner.call(
            "MatmulAlgoGetHeuristic",
            owner.handle,
            self.desc,
            *self.layouts,
            self.output,
            owner.preference,
            len(results),
            results,
            _ref(count),
        )
        ref = torch.baddbmm(residual, y, x, alpha=alpha, beta=beta)
        out = torch.empty_like(ref)
        timings = {}
        for idx in range(count.value):
            candidate = results[idx]
            if candidate.workspace or candidate.status:
                continue
            self.algo = candidate.algo
            self.run(a, b, residual, out)
            if not torch.equal(out, ref):
                continue
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                self.run(a, b, residual, out)
            events = [torch.cuda.Event(enable_timing=True) for _ in range(10)]
            for event in events:
                event.record()
                graph.replay()
            events[-1].synchronize()
            timings[idx] = statistics.median(
                start.elapsed_time(end) for start, end in pairwise(events[1:])
            )
        if not timings:
            raise RuntimeError("No validated zero-workspace Muon GEMM")
        self.index = min(timings, key=timings.get)
        self.algo = results[self.index].algo

    def run(self, a, b, residual, out):
        la, lb, lc = self.layouts
        self.owner.call(
            "Matmul",
            self.owner.handle,
            self.desc,
            _ref(self.alpha),
            _P(a.data_ptr()),
            la,
            _P(b.data_ptr()),
            lb,
            _ref(self.beta),
            _P(residual.data_ptr()),
            lc,
            _P(out.data_ptr()),
            lc,
            _ref(self.algo),
            None,
            ct.c_size_t(0),
            _P(torch.cuda.current_stream().cuda_stream),
        )


class FullSolver:
    """Five Newton-Schulz steps for each independent logical projection.

    None selects the BF16 control. A tuple selects the FP16 path with FP32
    norms. Five singleton segments are its direct, precision-matched control.
    """

    def __init__(self, device, *, segments=None, symmetry=False):
        if segments not in (None, (3, 2), (2, 2, 1), (1,) * 5):
            raise ValueError("Unsupported full Muon restart schedule")
        self.segments = segments
        self.symmetry = symmetry
        # The profiler can capture the previous symmetric schedule as a control.
        self.tiled_bf16 = True
        self.dtype = torch.bfloat16 if segments is None else torch.float16
        self.device = torch.device(device)
        if self.device != torch.device("cuda", torch.cuda.current_device()):
            raise ValueError("Build on the active CUDA device")
        if (
            torch.cuda.is_current_stream_capturing()
            or torch.cuda.current_stream() == torch.cuda.default_stream()
        ):
            raise ValueError("Warm Muon on a non-default stream before capture")
        if symmetry and torch.cuda.get_device_capability(self.device) != (12, 0):
            raise ValueError("Symmetric Gram requires SM120")
        self.lib = ct.CDLL(load_nvidia_dynamic_lib("cublasLt").abs_path)
        self.generator = torch.Generator(device=self.device).manual_seed(841)
        self.resources = ExitStack()
        self.plans = {}
        with self.resources:
            self.handle = self.create("")
            self.preference = self.create("MatmulPreference")
            for down, n in ((False, 120), (True, 60)):

                def sample(r, c, n=n):
                    return (
                        torch.randn(
                            (n, r, c),
                            device=self.device,
                            dtype=self.dtype,
                            generator=self.generator,
                        )
                        * 0.03125
                    )

                x = sample(768, 256) if down else sample(256, 768)
                g = sample(256, 256)
                # Physical down is already column-major [256,768]. Gate/up
                # stores its transpose. Keep that orientation through all steps.
                gram = _Plan(self, x, x, 1.0, 0.0, not down, down)
                poly = _Plan(self, g, g, C, B)
                apply = _Plan(self, g, x, 1.0, A) if down else _Plan(self, x, g, 1.0, A)
                if segments in (None, (1,) * 5):
                    self.plans[x.shape] = (gram, poly, apply)
                else:
                    advance = _Plan(self, g, g, 1.0, 0.0)
                    product = (
                        _Plan(self, g, x, 1.0, 0.0)
                        if down
                        else _Plan(self, x, g, 1.0, 0.0)
                    )
                    self.plans[x.shape] = (gram, poly, apply, advance, product)
            self.resources = self.resources.pop_all()

    def __del__(self):
        if hasattr(self, "resources"):
            self.resources.close()

    def call(self, name, *args):
        status = getattr(self.lib, "cublasLt" + name)(*args)
        if status:
            raise RuntimeError(f"cuBLASLt {name} failed ({status})")

    def create(self, name, *args):
        ptr = _P()
        self.call(name + "Create", _ref(ptr), *args)
        self.resources.callback(getattr(self.lib, "cublasLt" + name + "Destroy"), ptr)
        return ptr

    def set_attr(self, name, ptr, key, value):
        self.call(
            name + "SetAttribute", ptr, key, _ref(value), ct.c_size_t(ct.sizeof(value))
        )

    def layout(self, t):
        n, cols, rows = t.shape
        layout = self.create(
            "MatrixLayout",
            _BF16 if t.dtype == torch.bfloat16 else _FP16,
            ct.c_uint64(rows),
            ct.c_uint64(cols),
            ct.c_int64(rows),
        )
        self.set_attr("MatrixLayout", layout, _BATCH_COUNT, _I(n))
        self.set_attr("MatrixLayout", layout, _BATCH_STRIDE, ct.c_int64(rows * cols))
        return layout

    def __call__(self, x):
        """Consume raw BF16 or pre-normalized FP16 directions as scratch."""
        if (
            x.shape not in self.plans
            or x.device != self.device
            or torch.cuda.current_device() != self.device.index
            or not x.is_contiguous()
            or x.dtype != self.dtype
            or x.data_ptr() % 256
            or x.requires_grad
        ):
            raise ValueError("Invalid physical Muon operand")
        if self.segments is None:
            x.div_(x.norm(dim=(1, 2), keepdim=True).clamp_min_(1e-7))
        elif self.segments != (1,) * 5:
            return self._recurrence(x)
        gram, poly, apply = self.plans[x.shape]
        g = x.new_empty((len(x), 256, 256))
        z = torch.empty_like(g)
        dst = torch.empty_like(x)
        for _ in range(5):
            self._gram(gram, x, g)
            self._poly(poly, g, z, symmetric=True, diagonal=False)
            if self.symmetry and self.tiled_bf16 and self.segments is None:
                self._apply(x, z, dst)
            elif x.shape[1] == 768:
                apply.run(z, x, x, dst)
            else:
                apply.run(x, z, x, dst)
            x, dst = dst, x
        return x

    @staticmethod
    def _apply(x, z, dst):
        down = x.size(1) == 768
        lhs, rhs = (x, z) if down else (z, x)
        launch(
            BF16Apply(down, columns=1 if down else 2),
            len(x),
            1,
            lhs.view(torch.int32),
            rhs.view(torch.int32),
            dst.view(torch.int32),
        )

    def _gram(self, plan, x, g):
        if not self.symmetry:
            plan.run(x, x, g, g)
            return
        down = x.size(1) == 768
        small = self.tiled_bf16 and self.segments is None
        op = SymGram(
            tall=down,
            stages=4 if small and down else 3,
            bf16=x.dtype == torch.bfloat16,
            k_step=32 if small else 64,
        )
        launch(op, len(x), 1, x.view(torch.int32), g.view(torch.int32))

    def _poly(self, plan, g, z, *, symmetric, diagonal):
        if not self.symmetry:
            plan.run(g, g, g, z)
            if diagonal:
                z.diagonal(dim1=1, dim2=2).add_(A)
            return
        op = SymGram(
            width=256,
            poly=True,
            bf16=g.dtype == torch.bfloat16,
            diagonal=diagonal,
            dense=not symmetric,
        )
        words = g.view(torch.int32)
        rhs = () if symmetric else (words,)
        launch(op, len(g), 1, words, z.view(torch.int32), *rhs)

    def _advance(self, plan, a, b, out):
        if not self.symmetry:
            plan.run(a, b, out, out)
            return
        # Lt's column-major product is b @ a in row-major storage.
        launch(
            SymGram(width=256, dense=True),
            len(a),
            1,
            b.view(torch.int32),
            out.view(torch.int32),
            a.view(torch.int32),
        )

    def _recurrence(self, x):
        gram, poly, apply, advance, product = self.plans[x.shape]
        g = x.new_empty((len(x), 256, 256))
        z, tmp, q, nxt = (torch.empty_like(g) for _ in range(4))
        dst = torch.empty_like(x)
        down = x.shape[1] == 768
        for steps in self.segments:
            self._gram(gram, x, g)
            for i in range(steps):
                # Rebuilding from X guarantees symmetry. The two rounded
                # products in S G S can differ across the diagonal.
                self._poly(poly, g, z, symmetric=i == 0, diagonal=steps > 1)
                if steps == 1:
                    break
                # Reuse S = A I + Z for both sides of G and the cumulative Q.
                if i + 1 < steps:
                    self._advance(advance, g, z, tmp)
                    self._advance(advance, z, tmp, g)
                if i == 0:
                    q, z = z, q
                else:
                    # Column-major down stores Q, gate/up stores Q.T.
                    if down:
                        self._advance(advance, z, q, nxt)
                    else:
                        self._advance(advance, q, z, nxt)
                    q, nxt = nxt, q
            op, transform, residual = (apply, z, x) if steps == 1 else (product, q, dst)
            if down:
                op.run(transform, x, residual, dst)
            else:
                op.run(x, transform, residual, dst)
            x, dst = dst, x
        return x
