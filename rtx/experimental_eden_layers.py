"""Opt-in SM120 modules for the NVFP4 training recipe and inference snapshots.

Wrap existing BF16 parameters without copying or initializing them. Training
uses 128-row tiles. Prepared inference snapshots also accept shorter tails.
"""

from functools import partial
from math import prod

import torch
from torch import nn

from . import _eden_dx_fit
from .experimental_direct_projection import direct_projection
from .experimental_eden_projection import eden_projection
from .experimental_situ_eden import SiTUSchedule, _aligned, situ_eden


def _matrix(w):
    if not isinstance(w, nn.Parameter):
        raise TypeError("Expected an nn.Parameter")
    if w.ndim != 2 or not w.is_contiguous() or w.dtype != torch.bfloat16:
        raise ValueError("Expected a contiguous BF16 matrix")
    _aligned(*w.shape)


class _TrainingLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self._training_plans = {}

    def _apply(self, fn, recurse=True):
        self._training_plans.clear()
        return super()._apply(fn, recurse=recurse)

    def _key(self, x):
        return (x.device, prod(x.shape[:-1]))

    def tuning_result(self, x):
        """Return the bound training result for this device and row count, or None."""
        if not self._training_plans:
            return None
        return self._training_plans.get(self._key(x))

    def autotune_(
        self, x, *, effort=None, tuning_policy=None, output_dir=None, progress=None
    ):
        """Bind a measured full-training schedule and return self.

        Call eagerly before compilation or capture for each flattened row count.
        The default quick search allows eight trials. Untuned shapes keep the
        constructor schedule. The on-disk cache is independent of state_dict.
        """
        from .autotune.effort import AutotunePolicy

        if torch.compiler.is_compiling() or torch.is_inference_mode_enabled():
            raise RuntimeError("Tune eagerly outside compilation and inference mode")
        if (
            x.ndim < 2
            or not x.is_cuda
            or not x.is_contiguous()
            or x.dtype != torch.bfloat16
        ):
            raise ValueError("Expected a contiguous CUDA BF16 input")
        if effort is not None and tuning_policy is not None:
            raise ValueError("Choose effort or tuning_policy")
        if tuning_policy is None:
            tuning_policy = AutotunePolicy.preset("quick" if effort is None else effort)
        if not isinstance(tuning_policy, AutotunePolicy):
            raise TypeError("Expected an AutotunePolicy")
        options = {
            "max_trials": tuning_policy.max_trials,
            "time_budget_s": tuning_policy.max_seconds,
            "progress": progress,
        }
        if output_dir is not None:
            options["output_dir"] = output_dir
        result = self._tune(x, tuning_policy, options)
        self._training_plans[self._key(x)] = result
        return self


class EdenProjection(_TrainingLayer):
    """Bias-free QKV or output projection with fixed 4/6 scales.

    Input and weight outer factors are 2^-7 and 2^-10. Outliers can clip.
    RHT16 is the default. The experimental direct gradient policy packs from
    the original BF16 operands without rotations. The tuner stays within the
    selected numerical policy. compact_dw selects the untuned RHT16 schedule.
    For direct gradients, pipeline_search adds the SM120 K512 forward portfolio.
    prepack=None compares saved operands when the tuning budget allows. False
    keeps BF16 references and True prepares both gradient columns in forward.
    These options affect autotuning only.

    For direct gradients, dx_fit="qk" tries both 6 and 4 fits of the incoming
    gradient for the Q and K bands of contiguous [3D,D] projections. Use
    "all" for the output projection. Only the input derivative uses this
    fit. The default "standard" retains the original gradient arithmetic.
    """

    def __init__(
        self,
        weight: nn.Parameter,
        *,
        compact_dw: bool = False,
        gradient_policy: str = "rht16",
        dx_fit: str = "standard",
        pipeline_search: bool = False,
        prepack: bool | None = None,
    ):
        super().__init__()
        _matrix(weight)
        if type(compact_dw) is not bool:
            raise TypeError("Expected a boolean compact_dw")
        if gradient_policy not in ("rht16", "direct"):
            raise ValueError("Expected gradient_policy='rht16' or 'direct'")
        if compact_dw and gradient_policy != "rht16":
            raise ValueError("compact_dw applies only to RHT16")
        _eden_dx_fit.check_policy(dx_fit, weight)
        if dx_fit != "standard" and gradient_policy != "direct":
            raise ValueError("Two-choice dx_fit requires direct gradients")
        if type(pipeline_search) is not bool:
            raise TypeError("Expected a boolean pipeline_search")
        if prepack is not None and type(prepack) is not bool:
            raise TypeError("Expected a boolean prepack or None")
        if gradient_policy != "direct" and (pipeline_search or prepack is not None):
            raise ValueError("pipeline_search and prepack require direct gradients")
        if pipeline_search and (weight.shape[1] != 512 or prepack is True):
            raise ValueError(
                "pipeline_search requires K512 and BF16 saves as an option"
            )
        self.weight = weight
        self.compact_dw = compact_dw
        self.gradient_policy = gradient_policy
        self.dx_fit = dx_fit
        self.pipeline_search = pipeline_search
        self.prepack = prepack

    def _key(self, x):
        return (
            *super()._key(x),
            self.gradient_policy,
            self.pipeline_search,
            self.prepack,
            self.dx_fit,
        )

    def _tune(self, x, policy, options):
        from .autotune.eden_projection import (
            tune_direct_projection,
            tune_eden_projection,
        )

        options["refine"] = policy.cache_behavior == "refine"
        if self.gradient_policy == "direct":
            if self.dx_fit != "standard":
                options["dx_fit"] = self.dx_fit
            return tune_direct_projection(
                x,
                self.weight,
                prepack=self.prepack,
                pipeline_search=self.pipeline_search,
                **options,
            )
        return tune_eden_projection(x, self.weight, packing="fixed", **options)

    def forward(self, x):
        if hasattr(self, '_rtx_owned'):
            return self._rtx_owned(x)
        result = self.tuning_result(x)
        if self.gradient_policy == "direct":
            project = direct_projection
            if self.dx_fit != "standard":
                project = partial(_eden_dx_fit.project, dx_fit=self.dx_fit)
            if result is None:
                return project(x, self.weight)
            p = result.config
            return project(
                x,
                self.weight,
                prepack=p.prepack,
                fwd=p.fwd,
                dx=p.dx,
                dw=p.dw,
                parallel=p.parallel,
            )
        if result is not None:
            p = result.config
            return eden_projection(
                x,
                self.weight,
                packing="fixed",
                joint_dy=p.joint_dy,
                k128=p.k128,
                dw_tile=p.dw_tile,
                join=p.join,
                fused_peaks=p.fused_peaks,
                wide_store=p.wide_store,
            )
        return eden_projection(
            x,
            self.weight,
            packing="fixed",
            joint_dy=True,
            k128=True,
            dw_tile="64x128" if self.compact_dw else "",
            join=self.compact_dw,
            fused_peaks=self.compact_dw,
        )


class EdenSiTU(_TrainingLayer):
    """Dense SiTU-GLU with 1x16 scales, row equalization and RHT16.

    allow_split_k lets autotune_ try FP32 partial weight gradients.
    This can change BF16 rounding and adds temporary storage in backward.
    """

    def __init__(
        self,
        gate_up_weight: nn.Parameter,
        down_weight: nn.Parameter,
        *,
        allow_split_k: bool = False,
    ):
        super().__init__()
        if type(allow_split_k) is not bool:
            raise ValueError("Expected bool allow_split_k")
        self.allow_split_k = allow_split_k
        _matrix(gate_up_weight)
        _matrix(down_weight)
        d, h = down_weight.shape
        if (
            gate_up_weight.shape != (2 * h, d)
            or gate_up_weight.device != down_weight.device
        ):
            raise ValueError("Expected gate_up [2H,D] and down [D,H] on one device")
        self.gate_up_weight = gate_up_weight
        self.down_weight = down_weight
        self.schedule = SiTUSchedule(
            batch_draws=True,
            joint_round=True,
            pack_scales=True,
            joint_dy=True,
            joint_peaks=True,
            gate_path="tma",
            gate_stripe=True,
            gate_staged=True,
            linear_pack=True,
            adjoint_path="paired",
            down_dw_tile="64x128",
            z_tile="32x16",
            down_tile="16x16",
            gu_tile="16x16",
            x_tile="32x16",
        )

    def _tune(self, x, policy, options):
        from .autotune.situ_eden import tune_situ_eden

        return tune_situ_eden(
            x,
            self.gate_up_weight,
            self.down_weight,
            batch_draws=True,
            rotation_size=16,
            allow_split_k=self.allow_split_k,
            reuse_cached=policy.cache_behavior == "reuse",
            **options,
        )

    def forward(self, x):
        if hasattr(self, '_rtx_owned'):
            return self._rtx_owned(x)
        result = self.tuning_result(x)
        return situ_eden(
            x,
            self.gate_up_weight,
            self.down_weight,
            schedule=self.schedule if result is None else result.config,
            rotation_size=16,
        )
