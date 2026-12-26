"""Select the local backward rule without changing E32 forward or assignments."""

from pathlib import Path
from types import MethodType

import torch
from torch._inductor import config
from torch.utils.cpp_extension import load

from rtx.experimental_mxfp8_glu import saved_situ, saved_situ_experts
from rtx.experimental_situ_inductor import E32SiTUBackward
from rtx.fp8 import mxfp8_linear

from . import snapshot_masked_e32 as archive
from .eden_gradient_split import _Value
from .tail_thorough import mx_linear

job = archive.job
SITES = (
    "routed_dw",
    "shared_dw",
    "qkv_dw",
    "out_dw",
    "routed_dx",
    "route",
    "shared_dx",
    "qkv_dx",
    "out_dx",
)


def mask(key):
    if key == "nv":
        return [False] * len(SITES)
    if key == "all":
        return [True] * len(SITES)
    if key in ("dw", "dx"):
        return [s.endswith("_" + key) or (key == "dx" and s == "route") for s in SITES]
    if key not in SITES:
        raise ValueError(key)
    return [s == key for s in SITES]


class Fork(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, flag):
        ctx.save_for_backward(flag)
        return x.view_as(x), x.view_as(x)

    @staticmethod
    def backward(ctx, nv, mx):
        (flag,) = ctx.saved_tensors
        return torch.where(flag, mx, nv), None


def _linear(self, x):
    x, alt = Fork.apply(x.contiguous(), self.switch[self.x_index])
    w, other = Fork.apply(self.weight, self.switch[self.w_index])
    f, dx, dw, order = self.plan
    nv = job.direct_projection(x, w, fwd=f, dx=dx, dw=dw, parallel=order)
    mx = mxfp8_linear(
        alt, other, autotune=False, dynamic_config=self.f, backward_config=self.b
    )
    return _Value.apply(nv, mx)


def _bank(self, x):
    z = x.flatten(0, 1)
    ids, scores, inverse = self.route(z)
    # Observe the exact forward decisions, including slot order and score bits.
    self.last_ids.copy_(ids.detach())
    self.last_scores.copy_(scores.detach())
    flags = self.switch
    a, b = Fork.apply(z, flags[4])
    g, gg = Fork.apply(self.gate_up, flags[0])
    d, dd = Fork.apply(self.down, flags[0])
    s, ss = Fork.apply(scores, flags[5])
    nv = job.published_situ_experts(
        a,
        g,
        d,
        (ids, s, inverse),
        (self.gu_peak, self.down_peak),
        schedule=self.plan,
        reverse=self.reverse,
        graph_cast=self.graph_cast,
        **self.preparation,
    )
    mx = saved_situ_experts(b, gg, dd, (ids, ss, inverse), config=self.cfg)
    routed = _Value.apply(nv, mx)
    a, b = Fork.apply(z, flags[6])
    g, gg = Fork.apply(self.shared_gate_up, flags[1])
    d, dd = Fork.apply(self.shared_down, flags[1])
    nv = job.situ_eden(a, g, d, schedule=self.shared_schedule, rotation_size=16)
    mx = saved_situ(b, gg, dd, gate_tile=self.shared_gate_tile)
    shared = _Value.apply(nv, mx)
    return (routed + shared.float()).bfloat16().view_as(x)


def build(a, key):
    assert key == "publish" and a.batch == 16 and a.seq == 512 and a.sample_sinkhorn
    model = job.build(a, key)
    model.switch = torch.zeros(len(SITES), device="cuda", dtype=torch.bool)
    for layer in model.layers:
        att = layer.self_attn
        assert not att.causal and att.qk_norm is not None
        for j, name in enumerate(("qkv", "out")):
            p = getattr(att, name + "_proj")
            p.switch = model.switch
            p.x_index, p.w_index = 7 + j, 2 + j
            p.f, p.b = mx_linear(a.tuning[name + "mx"], 8192, *p.weight.shape)
            p.forward = MethodType(_linear, p)
        bank = layer.mlp
        assert bank.sinkhorn_length == 512 and bank.capacity == 1024 and bank.publish
        bank.switch = model.switch
        bank.cfg = a.mx_routed
        bank.shared_gate_tile = a.tuning["sharedmx"]
        bank.last_ids = torch.empty((32, 1024), device="cuda", dtype=torch.long)
        bank.last_scores = torch.empty((32, 1024), device="cuda", dtype=torch.float32)
        bank.forward = MethodType(_bank, bank)
    return model


def setup():
    load(
        name="rtx_e32_capture",
        sources=[str(Path(__file__).with_name("situ_e32_capture.cpp"))],
        with_cuda=True,
        is_python_module=False,
    )
    job.settings()


def make(a, ids, ref):
    rewrite = E32SiTUBackward()
    torch.compiler.reset()
    with config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False):
        arm = archive.experiment.DecoderArm(a, "publish", ids, model_factory=build)
    assert arm.init == ref["init"]
    assert arm.replay.graph is not None
    assert dict(rewrite.counts) == ref["counts"]["publish"], rewrite.counts
    for i, row in enumerate(arm.history):
        target = ref["history"]["publish"][i]
        assert row == target, (i, row, target)
    return arm


def routes(arm):
    for layer in arm.model.layers:
        yield layer.mlp.last_ids
        yield layer.mlp.last_scores


def state(arm):
    yield from arm.opt.state()
    for layer in arm.model.layers:
        yield layer.mlp.gu_peak
        yield layer.mlp.down_peak


@torch.no_grad()
def restore(arm, saved, cursor, rng):
    for p, v in zip(state(arm), saved, strict=True):
        assert p.shape == v.shape and p.dtype == v.dtype
        p.copy_(v)
    arm.cursor = cursor
    arm.rng = rng
    del arm.history[cursor:]


def select(arm, key):
    arm.model.switch.copy_(torch.tensor(mask(key), device="cuda"))


def smoke(board):
    a, ids, ref, _ = archive.inputs(board, 741)
    arm = make(a, ids, ref)
    saved = [v.clone() for v in state(arm)]
    rng = arm.rng.clone()
    for key in ("nv", "all", *SITES, "nv"):
        restore(arm, saved, 12, rng)
        select(arm, key)
        arm.advance(1)
        print(key, arm.history[-1], flush=True)
        if key == "nv":
            assert arm.history[-1] == ref["history"]["publish"][12]
            first = [v.clone() for v in routes(arm)]
        else:
            assert arm.history[-1][:2] == ref["history"]["publish"][12][:2]
            job.equal(first, routes(arm))


@torch.no_grad()
def reset(arm, a, ids, ref):
    """Refresh weights, expert summaries, optimizer, batches and RNG in captured storage."""
    initial = job.build(a, "publish")
    rng = torch.cuda.get_rng_state()
    arm.init = job.digest(initial.parameters())
    assert arm.init == ref["init"]
    arm.model.load_state_dict(initial.state_dict(), strict=True)
    job.equal(initial.parameters(), arm.model.parameters())
    for layer, src in zip(arm.model.layers, initial.layers, strict=True):
        layer.mlp.gu_peak.copy_(src.mlp.gu_peak)
        layer.mlp.down_peak.copy_(src.mlp.down_peak)
    opt = arm.opt
    opt.step.zero_()
    for t in opt.tensors:
        t.zero_()
    for p, m in opt.ordinary:
        m.copy_(p)
        for buf in opt.adam.state[m].values():
            buf.zero_()
    for p, m, *_ in (*opt.embedded, *opt.banks):
        m.copy_(p)
    arm.cursor = 0
    arm.history.clear()
    arm.ids = ids
    arm.rng = rng
    select(arm, "nv")


if __name__ == "__main__":
    import sys

    setup()
    with torch.cuda.stream(torch.cuda.Stream()):
        smoke(int(sys.argv[1]))
