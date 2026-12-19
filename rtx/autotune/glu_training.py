"""Joint standalone gate training search with an independent STE reference."""
from dataclasses import asdict, replace
from pathlib import Path

import torch
import torch.nn.functional as F

from ._compiled_training import compiled_evaluator, source_identity
from .core import DiscreteKernelAdapter, stable_id
from .effort import effort_residual_root, make_effort_autotuner
from .execution_mix import MLPExecutionMix
from .store import ResidualTuningStore
from .._bwd_search import backward_structural_seeds, materialized_bwd_seed
from .._nvfp4_mlp_reference import quant8
from ..bwd_autotune import bwd_config_from_dict
from ..configs.glu import GLUTrainingConfig
from ..fp8_bwd import _default_bwd_config
from ..glu import mxfp8_glu
from ..kernels.mxfp8 import MXFP8Problem


@torch.no_grad()
def _reference(x, weight, dy, activation, fmt, state):
    def product(z):
        gate, up = z.chunk(2, -1)
        return getattr(F, activation)(gate) * up

    z = quant8(x) @ quant8(weight).T
    y = product(z)
    if fmt == "mxfp8":
        y = quant8(y)
    saved = z.bfloat16()
    if state == "mxfp8":
        saved = quant8(saved).bfloat16()
    with torch.enable_grad():
        gu = saved.float().requires_grad_()
        dp, = torch.autograd.grad(product(gu), gu, dy.float())
    dp = dp.bfloat16()
    dx = quant8(dp) @ quant8(weight.T).T
    dw = quant8(dp.T) @ quant8(x.T).T
    return y.bfloat16(), dx.bfloat16(), dw.bfloat16()


def _choices(problem):
    default = _default_bwd_config(problem)
    choices = [default]
    for parts in (4, 1, 8, 2, 16, 32):
        candidate = materialized_bwd_seed(problem, default, parts)
        if candidate is not None and candidate not in choices:
            choices.append(candidate)
    return tuple(dict.fromkeys([*choices, *backward_structural_seeds(problem, default)[:4]]))


def tune_training(base, x, weight, state, policy, output_dir, progress, started):
    workload = base.context.workload
    activation, fmt = workload["activation"], workload["output_format"]
    shape = workload["m"], workload["n"], workload["k"]
    m, n, k = shape
    choices = _choices(MXFP8Problem(*shape))
    initial = GLUTrainingConfig(base.initial_config, choices[0], shape)
    values = tuple(t.detach().clone().requires_grad_() for t in (x.view(m, k), weight))
    generator = torch.Generator(device=x.device).manual_seed(1729)
    dy = torch.randn(m, n//2, device=x.device, dtype=x.dtype, generator=generator)
    oracle = _reference(*values, dy, activation, fmt, state)

    def bind(c):
        def forward(a, w):
            y = mxfp8_glu(a, w, activation=activation, output_format=fmt, config=c, backward_state=state)
            return y.dequantize() if fmt == "mxfp8" else y
        return forward

    def update(c, name, value):
        if name == "backward":
            return replace(c, backward=bwd_config_from_dict(value))
        return replace(c, forward=base.update_fn(c.forward, name, value))

    def reject(c):
        if c.shape != shape or c.backward not in choices or type(c.forward) is not type(initial.forward):
            return "implementation_rejected", "incompatible saved GLU training schedule"
        return base.rejection(c.forward)

    context = replace(base.context, family=base.context.family.removesuffix("_fwd")+"_train",
                      workload={**workload, "backward_state":state},
                      tags={**base.context.tags, "source":source_identity(), "compile":"default_fullgraph_static",
                            "warmup":policy.warmup,"samples":policy.samples,"calls_per_sample":policy.calls_per_sample})
    adapter = DiscreteKernelAdapter(
        context=context, initial_config=initial,
        axes={**base.axes, "backward":tuple(map(asdict, choices))},
        config_id_fn=lambda c:stable_id(asdict(c)), serialize_fn=asdict,
        deserialize_fn=GLUTrainingConfig.from_dict, update_fn=update, rejection_fn=reject,
        evaluator=compiled_evaluator(bind, values, dy, oracle, MLPExecutionMix(), policy,
                                     limits=(.04 if fmt=="mxfp8" else .004, .025, .025)))
    store = ResidualTuningStore(effort_residual_root(Path(output_dir)/context.identifier, policy),
                                transfer_root=output_dir)
    seeds = [replace(initial, backward=b) for b in choices[1:]]
    from .runtime import tune_with_seed_validation
    tuner = make_effort_autotuner(adapter, store, policy, progress=progress,
                                  candidates=seeds, started_at=started)
    return tune_with_seed_validation(tuner, adapter, store)
