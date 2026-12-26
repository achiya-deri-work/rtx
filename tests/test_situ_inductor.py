"""Graph-local SiTU scheduling and exact stochastic replay on E32."""

from dataclasses import replace

import pytest
import torch

from rtx.experimental_situ_inductor import E32SiTUBackward, e32_schedule
from rtx.experimental_situ_step import published_situ_experts

gpu = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (12, 0)
    or torch.__version__.split(".")[:2] != ["2", "15"],
    reason="SM120 and Torch 2.15 required",
)


def test_no_match():
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    # Same per-grid extents as an E32 4K layer but a caller-owned input.
    split = graph.call_function(
        torch.ops.aten.split_with_sizes.default,
        (x, [512, 524288, 131072, 262144, 262144]),
    )
    graph.output(split)
    before = str(graph)
    schedule = E32SiTUBackward()
    schedule(graph)
    assert str(graph) == before and not schedule.counts
    graph.lint()


@pytest.mark.skipif(
    torch.__version__.split(".")[:2] != ["2", "15"], reason="Torch 2.15"
)
@pytest.mark.parametrize("case", ("match", "off", "fp32", "extra", "strided"))
def test_reuse_gradient(case):
    from torch._subclasses.fake_tensor import FakeTensorMode

    from rtx.experimental_situ_eden import _dual_peaks
    from rtx.experimental_situ_moe import _parallel_dy

    graph = torch.fx.Graph()
    src = graph.placeholder("x")
    meta = graph.placeholder("meta")
    cast = torch.ops.prims.convert_element_type.default
    up = graph.call_function(cast, (src, torch.float32))
    down = graph.call_function(cast, (up, torch.bfloat16))
    dual = graph.call_function(_dual_peaks._opoverload, (down, meta, meta, True))
    pack = graph.call_function(_parallel_dy._opoverload, (up, meta, meta, meta))
    graph.output((dual, pack, up) if case == "extra" else (dual, pack))
    with FakeTensorMode():
        dtype = torch.float32 if case == "fp32" else torch.bfloat16
        shape = (8192, 512)
        stride = (1, 8192) if case == "strided" else (512, 1)
        src.meta["val"] = torch.empty_strided(shape, stride, dtype=dtype, device="cuda")
        up.meta["val"] = torch.empty(shape, dtype=torch.float32, device="cuda")
        down.meta["val"] = torch.empty(shape, dtype=torch.bfloat16, device="cuda")
    before = str(graph)
    schedule = E32SiTUBackward(reuse_dy=case != "off")
    assert E32SiTUBackward(reuse_dy=True).uuid() != E32SiTUBackward().uuid()
    schedule(graph)
    graph.lint()
    if case == "match":
        assert schedule.reused == 1
        assert dual.args[0] is pack.args[0] is src
        assert not any(n.target == cast for n in graph.nodes)
    else:
        assert not schedule.reused and str(graph) == before


@pytest.mark.parametrize("tokens", [1024, 8192.0, 12288, 65536])
def test_bad_pool(tokens):
    with pytest.raises(ValueError, match="local tokens"):
        e32_schedule(tokens)


@gpu
@pytest.mark.parametrize("tokens", [4096, 8192, 16384, 32768])
def test_replay(tokens):
    from benchmarks.compare_situ_experts import sample
    from benchmarks.compare_situ_publish import summaries

    torch.compiler.reset()
    with torch.cuda.stream(torch.cuda.Stream()):
        args, ids, inv, dy = sample(32, tokens // 8, 4, 512, 128)
        peaks = summaries(args[1:3])
        plan = e32_schedule(tokens)

        def model(x, g, w, v):
            return published_situ_experts(x, g, w, (ids, v, inv), peaks, schedule=plan)

        rewrite = E32SiTUBackward()

        def capture(backend):
            torch.compiler.reset()
            fn = torch.compile(
                model,
                fullgraph=True,
                dynamic=False,
                options={
                    "post_grad_custom_pre_pass": backend,
                    "fx_graph_cache": False,
                    "triton.cudagraphs": False,
                },
            )
            for _ in range(3):
                torch.autograd.grad(fn(*args), args, dy)
            stream = torch.cuda.current_stream()
            f, b = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
            with torch.cuda.graph(f, stream=stream):
                y = fn(*args)
            with torch.cuda.graph(b, stream=stream):
                grads = torch.autograd.grad(y, args, dy)
            return f, b, (y, *grads)

        control = capture(None)
        selected = capture(rewrite)
        assert rewrite.counts == {
            "routed": 1,
            "down": 1,
            "gate": 1,
            "bytes": 1152 * tokens,
        }
        for seed in (711, 712, 713):
            torch.manual_seed(seed)
            with torch.no_grad():
                args[0].normal_()
                args[1].normal_(std=0.02)
                args[2].normal_(std=0.02)
                dy.normal_()
                if seed == 712:
                    args[0][::7] = 0
                    dy[::3] = 0
                perm = torch.randperm(tokens, device="cuda")
                ids.copy_(perm[ids])
                inv.copy_(inv[perm.argsort()])
                for a, b in zip(peaks, summaries(args[1:3]), strict=True):
                    a.copy_(b)
            start = torch.cuda.get_rng_state()
            after = []
            for f, b, _ in (control, selected):
                torch.cuda.set_rng_state(start)
                f.replay()
                b.replay()
                after.append(torch.cuda.get_rng_state())
            assert torch.equal(*after) and not torch.equal(start, after[0])
            for a, b in zip(control[2], selected[2], strict=True):
                assert a.isfinite().all()
                assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
    torch.compiler.reset()


@gpu
@pytest.mark.parametrize("partial", [True, False])
def test_unmatched_backward(partial):
    from benchmarks.compare_situ_experts import sample
    from benchmarks.compare_situ_publish import summaries

    torch.compiler.reset()
    args, ids, inv, dy = sample(32, 512, 4, 512, 128)
    peaks = summaries(args[1:3])
    rewrite = E32SiTUBackward()
    plan = e32_schedule(4096)
    if partial:
        args[1].requires_grad_(False)
    else:
        plan = replace(plan, adjoint="paired_wide")

    def model(x, g, w, v):
        return published_situ_experts(x, g, w, (ids, v, inv), peaks, schedule=plan)

    fn = torch.compile(
        model,
        fullgraph=True,
        dynamic=False,
        options={"post_grad_custom_pre_pass": rewrite, "fx_graph_cache": False},
    )
    grads = torch.autograd.grad(fn(*args), [x for x in args if x.requires_grad], dy)
    assert not rewrite.counts
    assert all(g.isfinite().all() for g in grads)
    torch.compiler.reset()


def _check_op(op, args):
    # Torch 2.15 test_schema uses allclose, which invokes unsupported
    # float8_e4m3fn multiplication. Check mutation and aliasing by storage
    # and exact input bytes, including all packed E4M3 scales.
    inputs = [
        t for t in torch.utils._pytree.tree_leaves(args) if isinstance(t, torch.Tensor)
    ]

    def state(t):
        return (
            t.untyped_storage().data_ptr(),
            t.storage_offset(),
            t.shape,
            t.stride(),
            t.dtype,
            t._version,
        )

    initial = [(state(t), t.view(torch.uint8).clone()) for t in inputs]
    outputs = op(*args)
    used = {meta[0] for meta, _ in initial}
    for output in outputs:
        ptr = output.untyped_storage().data_ptr()
        assert ptr and ptr not in used
        used.add(ptr)
    for t, (meta, raw) in zip(inputs, initial, strict=True):
        assert state(t) == meta and torch.equal(raw, t.view(torch.uint8))
    torch.library.opcheck(
        op,
        args,
        test_utils=(
            "test_autograd_registration",
            "test_faketensor",
            "test_aot_dispatch_dynamic",
        ),
    )
    return outputs


@gpu
@pytest.mark.parametrize("gate", [True, False])
def test_compiler_ops(gate):
    from rtx.experimental_situ_inductor import _pack, _pair

    def zeros(*dims, dtype=torch.float32):
        return torch.zeros(dims, device="cuda", dtype=dtype)

    def data(m, k):
        return zeros(m, k // 2, dtype=torch.uint8), zeros(
            m, k // 16, dtype=torch.float8_e4m3fn
        )

    m, c = 16384, 512
    n, k = (256, 512) if gate else (512, 128)
    ids = torch.arange(m, device="cuda").view(32, c) % 4096
    inverse = torch.arange(m, device="cuda").view(4, -1).T.contiguous()
    left = [
        *data(m, k),
        zeros(1).fill_(1),
        zeros(128),
        zeros(32 * n, c // 16, dtype=torch.bfloat16),
        zeros(1),
    ]
    if not gate:
        left.append(zeros(m))
    tmp = (
        zeros(m, 16, dtype=torch.bfloat16)
        if gate
        else zeros(4096, 32, dtype=torch.bfloat16)
    )
    right = [tmp, zeros(1), zeros(1).fill_(1), zeros(m).fill_(1) if gate else inverse]
    args = (left, right, zeros(2, dtype=torch.int64), 1, gate, "64x32x128")
    q, s, sw, f, sa, g = _check_op(_pack, args)
    a, _ = data(32 * n, c)
    x, _ = data(m, n)
    b, sb = data(32 * k, n)
    w = [a, q, sw, s, f]
    aux = (
        [ids, zeros(32, c), inverse]
        if gate
        else [
            zeros(m),
            zeros(m, 256, dtype=torch.bfloat16),
            zeros(128),
            zeros(128),
            *data(m, 128),
        ]
    )
    mode = "row_restore" if gate else "adjoint_paired_fma"
    _check_op(_pair, (w, [x, b, sa, sb, g], aux, mode))
    with pytest.raises(ValueError, match="aligned E32"):
        _pack(left, right, args[2], 2, gate, args[-1])
