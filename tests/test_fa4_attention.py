"""Public RTX_FA4 contracts, including a materialized FP32 zero-value sink oracle."""

import itertools

import pytest
import torch

from rtx import flash_attention


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="RTX_FA4 qualification requires an SM120 GPU",
)


@pytest.fixture(autouse=True)
def fp32_oracle():
    old = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old


def _offsets(lengths):
    return torch.tensor(list(itertools.accumulate(lengths, initial=0)), dtype=torch.int32, device="cuda")


def _reference(q, k, v, lengths_q, lengths_k, causal, scale, sink):
    # Packed and dense use the same independent per-sequence matrix reference.
    slices = zip(q.split(lengths_q), k.split(lengths_k), v.split(lengths_k))
    outputs = []
    start = 0
    for qi, ki, vi in slices:
        nq, nk = qi.shape[0], ki.shape[0]
        group = qi.shape[1] // ki.shape[1]
        keys = ki.transpose(0, 1).repeat_interleave(group, dim=0)
        values = vi.transpose(0, 1).repeat_interleave(group, dim=0)
        logits = (qi.transpose(0, 1) @ keys.transpose(1, 2)) * scale
        if causal:
            visible = torch.ones(nq, nk, dtype=torch.bool, device=q.device).tril(nk - nq)
            logits = logits.masked_fill(~visible, -torch.inf)
        if sink is not None:
            if torch.is_tensor(sink):
                extra = sink[start:start + nq].T.unsqueeze(-1)
            else:
                extra = logits.new_zeros((qi.shape[1], nq, 1))
            logits = torch.cat((logits, extra), dim=-1)
            values = torch.cat((values, values.new_zeros((qi.shape[1], 1, vi.shape[-1]))), dim=1)
        valid = torch.isfinite(logits).any(-1, keepdim=True)
        weights = torch.where(valid, logits, 0.0).softmax(-1) * valid
        outputs.append((weights @ values).transpose(0, 1))
        start += nq
    return torch.cat(outputs)


def _compare(actual, expected):
    for a, r in zip(actual, expected, strict=True):
        assert a.shape == r.shape
        assert torch.isfinite(a).all()
        if r.numel():
            delta = a.detach().float() - r.detach()
            assert delta.norm() <= 0.025 * r.detach().norm() + 2e-5
            assert delta.abs().max() <= 0.06 * r.detach().abs().max() + 2e-5


def _case(lengths_q, lengths_k, hq, hkv, d, packed, causal, mode, *, compiled=False, scale=0.125, omit_bounds=False):
    torch.manual_seed(1935)
    def make(lengths, heads):
        shape = (sum(lengths), heads, d) if packed else (len(lengths), lengths[0], heads, d)
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16).requires_grad_()

    q, k, v = make(lengths_q, hq), make(lengths_k, hkv), make(lengths_k, hkv)
    sink = None
    if mode == "zero":
        sink = 0.0
    elif mode == "tensor":
        sink = torch.randn(q.shape[:-1], device=q.device)
        # Include very weak and very strong sinks within the same launch.
        sink[..., 0] = -torch.inf
        sink[..., 1] = 80.0
        sink.requires_grad_()
    options = dict(scale=scale, causal=causal)
    if packed:
        options.update(cu_seqlens_q=_offsets(lengths_q), cu_seqlens_k=_offsets(lengths_k))
        if not omit_bounds:
            options.update(max_seqlen_q=max(lengths_q), max_seqlen_k=max(lengths_k))
    def attend(q, k, v, sink):
        return flash_attention(q, k, v, sink_logit=sink, **options)
    if compiled:
        attend = torch.compile(attend, fullgraph=True)
    output = attend(q, k, v, sink)
    assert output.dtype == q.dtype
    do = torch.randn((*q.shape[:-1], 2 * d), device=q.device, dtype=q.dtype)[..., ::2]
    inputs = (q, k, v, sink) if torch.is_tensor(sink) else (q, k, v)
    assert output.shape == q.shape
    grads = torch.autograd.grad(output, inputs, do)
    ref_inputs = [t.detach().float().requires_grad_() for t in inputs]
    rq, rk, rv = [x.flatten(0, 1) if not packed else x for x in ref_inputs[:3]]
    rs = ref_inputs[3].reshape(-1, hq) if torch.is_tensor(sink) else sink
    ref = _reference(rq, rk, rv, lengths_q, lengths_k, causal, options["scale"], rs).reshape_as(q)
    ref_grads = torch.autograd.grad(ref, ref_inputs, do.float())
    _compare((output, *grads), (ref, *ref_grads))
    assert torch.all(output.detach()[ref.detach().abs().sum(-1) == 0] == 0)


@pytest.mark.parametrize(("lengths_q","lengths_k","hq","hkv","d","packed","causal","mode"), [
    ([33,33], [33,33], 4,4,64,False,False,"none"),
    ([260,260], [289,289], 8,8,64,False,False,"none"),
    ([101,300], [161,333], 8,8,64,True,False,"none"),
    ([33,33], [19,19], 8,2,128,False,True,"tensor"),
    ([7], [3], 4,4,64,False,True,"zero"),
    ([129,257], [129,257], 8,2,128,True,True,"none"),
    ([1,511], [1,511], 8,2,128,True,True,"zero"),
    ([128]*8, [128]*8, 8,2,128,True,True,"tensor"),
    ([0,37,29], [12,0,23], 4,4,64,True,False,"tensor"),
    ([1,1024], [1,1024], 8,2,128,True,True,"none"),
    ([5], [0], 4,4,64,True,True,"tensor"),
    ([0], [5], 4,2,64,True,False,"zero"),
])
def test_fa4_forward_and_all_gradients(lengths_q,lengths_k,hq,hkv,d,packed,causal,mode):
    _case(lengths_q,lengths_k,hq,hkv,d,packed,causal,mode)


def test_fa4_fullgraph_training():
    _case([35,29], [39,25], 4,2,64,True,True,"tensor",compiled=True)


@pytest.mark.parametrize(("with_sink", "batch", "kv_heads", "width"), [
    (False, 2, 2, 128), (True, 2, 2, 128), (False, 16, 2, 64),
    (False, 16, 8, 64), (False, 16, 8, 128),
])
def test_fa4_capture_replays_new_packed_offsets(with_sink, batch, kv_heads, width):
    torch.manual_seed(943)
    if batch == 16:
        # Exercise the 36-SM backward scheduler with different Q and KV order
        # at replay, including tied lengths, empty sequences and fully masked rows.
        lengths = [0,128,255,1024,896,512,640,385,640,641,513,401,768,0,767,802]
        replays = [(lengths[5:] + lengths[:5], lengths[::-1]),
                   (lengths[::-1], lengths[3:] + lengths[:3])]
        bound = 1024
    else:
        lengths = [129,127]
        replays = [([1,255],[64,192]),([128,128],[0,256])]
        bound = 256
    q,k,v = [torch.randn(sum(lengths),h,width,device="cuda",dtype=torch.bfloat16).requires_grad_()
             for h in (8,kv_heads,kv_heads)]
    sink = torch.randn(q.shape[:-1],device=q.device,requires_grad=True)
    cuq, cuk = _offsets(lengths), _offsets(lengths)
    do = torch.randn_like(q)
    inputs = (q, k, v, sink) if with_sink else (q, k, v)
    def step():
        out = flash_attention(q,k,v,cu_seqlens_q=cuq,cu_seqlens_k=cuk,
                              max_seqlen_q=bound,max_seqlen_k=bound,sink_logit=sink if with_sink else None,
                              causal=True,scale=0.125)
        return (out,*torch.autograd.grad(out,inputs,do))
    step()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = step()
    for lq,lk in replays:
        cuq.copy_(_offsets(lq))
        cuk.copy_(_offsets(lk))
        graph.replay()
        refs = [x.detach().float().requires_grad_() for x in inputs]
        ref = _reference(*refs[:3],lq,lk,True,0.125,refs[3] if with_sink else None)
        _compare(outputs,(ref,*torch.autograd.grad(ref,refs,do.float())))


@pytest.mark.parametrize("scale", [-0.125, 0.0])
def test_signed_scales_and_loose_packed_bounds(scale):
    _case([0, 3, 5, 9, 7, 64, 0, 8], [1, 7, 0, 5, 9, 67, 0, 2],
          4, 2, 64, True, True, "tensor", scale=scale, omit_bounds=True)


@pytest.mark.parametrize("sink_mode", [False, True])
def test_registered_forward_opcheck(sink_mode):
    q, k, v = [torch.randn(1, 17, h, 64, device="cuda", dtype=torch.bfloat16,
                           requires_grad=True) for h in (4, 2, 2)]
    args = (q, k, v, None, None, 17, 17, False, 0.125)
    if sink_mode:
        op = torch.ops.rtx.flash_attention_sink_forward.default
        args += (torch.zeros(q.shape[:-1], device=q.device, requires_grad=True),)
    else:
        op = torch.ops.rtx.flash_attention_forward.default
    torch.library.opcheck(op, args, atol=0.02, rtol=0.02)


@pytest.mark.parametrize("sink_mode", [None, 0.0])
def test_deterministic_backward_on_strided_inputs(sink_mode):
    torch.manual_seed(520)
    q = torch.randn(24, 8, 256, device="cuda", dtype=torch.bfloat16)[..., 1::2]
    k = torch.randn(24, 1, 128, device="cuda", dtype=torch.bfloat16).expand(-1, 2, -1)
    flat_v = torch.randn(24 * 2 * 128 + 1, device="cuda", dtype=torch.bfloat16)
    v = flat_v[1:].view(24, 2, 128)
    inputs = tuple(t.detach().requires_grad_() for t in (q, k, v))
    do = torch.randn_like(q)
    refs = [t.detach().float().requires_grad_() for t in inputs]
    ref = _reference(*refs, [3, 21], [3, 21], True, 0.125, sink_mode)
    expected = (ref, *torch.autograd.grad(ref, refs, do.float()))
    offsets = _offsets([3, 21])
    def step():
        out = flash_attention(*inputs, cu_seqlens_q=offsets, cu_seqlens_k=offsets,
                              causal=True, scale=0.125, sink_logit=sink_mode)
        return (out, *torch.autograd.grad(out, inputs, do))
    prev = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        first, second = step(), step()
    finally:
        torch.use_deterministic_algorithms(prev, warn_only=warn_only)
    _compare(first, expected)
    for a, b in zip(first, second, strict=True):
        assert torch.equal(a, b)


def test_short_packed_mha64_replays_live_batch_order(monkeypatch):
    from rtx._fa4.interface import _flash_attn_bwd
    from rtx._fa4.sm120.bwd_runtime import DKDV_KEY_FIELDS, _num_sms

    if _num_sms(torch.cuda.current_device()) != 36:
        pytest.skip("requires the 36-SM short packed backward scheduler")

    initial = ((96, 192), (127, 257))
    # Keep K at 384 total tokens so the same replay can have an empty K segment.
    layouts = (
        initial,
        ((192, 96), (127, 257)),
        ((192, 96), (257, 127)),
        ((0, 288), (65, 319)),
        ((95, 193), (384, 0)),
        initial,
    )
    rng = torch.Generator(device="cuda").manual_seed(943)
    inputs = tuple(
        torch.randn((sum(lengths), 8, 64), dtype=torch.bfloat16, device="cuda", generator=rng)
        .requires_grad_()
        for lengths in (initial[0], initial[1], initial[1])
    )
    q, _, _ = inputs
    dout = torch.randn(q.shape, dtype=q.dtype, device=q.device, generator=rng)
    cuq, cuk = map(_offsets, initial)
    scale = 0.125

    class BackwardCache(dict):
        def __getitem__(self, key):
            self.selected = key
            return super().__getitem__(key)

    cache = BackwardCache()
    monkeypatch.setattr(_flash_attn_bwd, "compile_cache", cache)

    def train():
        out = flash_attention(
            *inputs, cu_seqlens_q=cuq, cu_seqlens_k=cuk, max_seqlen_q=288,
            max_seqlen_k=384, causal=False, scale=scale,
        )
        return out, *torch.autograd.grad(out, inputs, dout)

    train()
    config = dict(zip(DKDV_KEY_FIELDS, cache.selected, strict=True))
    assert config["packed_two_batch"] is True

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out, dq, dk, dv = train()
    for lengths_q, lengths_k in layouts:
        cuq.copy_(_offsets(lengths_q))
        cuk.copy_(_offsets(lengths_k))
        for t in (out, dq, dk, dv):
            t.detach().fill_(float("nan"))
        graph.replay()

        refs = tuple(t.detach().float().requires_grad_() for t in inputs)
        expected = _reference(*refs, lengths_q, lengths_k, False, scale, None)
        _compare((out, dq, dk, dv), (expected, *torch.autograd.grad(expected, refs, dout.float())))

        if lengths_q[0] == 0:
            assert dk[:lengths_k[0]].count_nonzero().item() == 0
            assert dv[:lengths_k[0]].count_nonzero().item() == 0
        if lengths_k[1] == 0:
            assert out[lengths_q[0]:].count_nonzero().item() == 0
            assert dq[lengths_q[0]:].count_nonzero().item() == 0
