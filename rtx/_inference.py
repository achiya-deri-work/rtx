"""Explicit setup for packed inference snapshots. No global mode overrides."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from copy import copy, deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._prepared_attention import PreparedMXFP8Attention

import torch
from torch import nn

from .autotune.effort import AutotunePolicy
from .ptq import (
    MXFP8WeightOnlyConfig,
    NVFP4WeightOnlyConfig,
    _pack_selected_linears,
    _release_async_packing_sources,
    _selected_linears,
)

Config = MXFP8WeightOnlyConfig | NVFP4WeightOnlyConfig


@dataclass(frozen=True)
class Inference:
    policy: AutotunePolicy
    cache_dir: Path | str | None
    tune_shared_input: bool = False
    tune_inline_situ: bool = False

    @torch.inference_mode(False)
    @torch.no_grad()
    def prepare_linear(self, layer: nn.Module, example: torch.Tensor) -> nn.Module:
        """Calibrate a fixed-shape SM120 projection against its dynamic no-grad path.

        Returns an eval snapshot. Inspect snapshot.choice for the four paired
        ratios. Keep dynamic weights unless packing clears 1.05x in every group.
        The source layer owns its dynamic autotune settings.
        """
        from ._inference_linear import prepare_linear

        return prepare_linear(layer, example, self.policy)

    @torch.inference_mode(False)
    @torch.no_grad()
    def prepare(
        self,
        model: nn.Module,
        *,
        config: Config | None = None,
        filter_fn: Callable[[nn.Module, str], bool] | None = None,
    ) -> nn.Module | PreparedMXFP8Attention:
        """Take an independent eval snapshot. Prepare once outside torch.compile.

        RTX projection formats are preserved. Pass an explicit weight-only
        policy to include ordinary no-bias BF16 nn.Linear layers. The optional
        filter selects those ordinary layers. Shared objects stay shared.
        """
        from .experimental_eden_layers import EdenProjection, EdenSiTU
        from .fp4 import NVFP4Linear
        from .fp8 import MXFP8Linear
        from .moe import BalancedMoE
        from .self_attention import MXFP8Attention

        if not isinstance(model, nn.Module):
            raise TypeError("Expected a torch.nn.Module")
        if config is not None and not isinstance(
            config, (MXFP8WeightOnlyConfig, NVFP4WeightOnlyConfig)
        ):
            raise TypeError("Expected a weight-only config")
        if filter_fn is not None and config is None:
            raise ValueError("Selecting ordinary linears requires a weight-only config")
        if torch.compiler.is_compiling():
            raise RuntimeError("Prepare inference snapshots outside torch.compile")
        devices = {
            t.device
            for tensors in (model.parameters(), model.buffers())
            for t in tensors
            if t.is_cuda
        }
        for device in devices:
            with torch.cuda.device(device):
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError(
                        "Prepare inference snapshots outside CUDA graph capture"
                    )
        if isinstance(model, MXFP8Attention):
            if config is not None:
                raise ValueError("Attention uses its own projection policy")
            source = copy(model)
            source.training = False
            return source.prepare_inference()
        # These parents consume raw child weights through their functional
        # paths. Preserve the complete subtrees, including shared children.
        protected = {
            id(child)
            for owner in model.modules()
            if isinstance(owner, (MXFP8Attention, BalancedMoE, nn.MultiheadAttention))
            for child in owner.modules()
        }
        memo = {}
        packing_outputs = []

        def options(layer):
            return {
                "autotune": "balanced",
                "tuning_policy": self.policy,
                "autotune_cache_dir": self.cache_dir
                if self.cache_dir is not None
                else layer.autotune_cache_dir,
            }

        if config is not None:

            def eligible(module, name):
                if id(module) in protected:
                    return False
                return (
                    isinstance(module, nn.Linear)
                    if filter_fn is None
                    else filter_fn(module, name)
                )

            selected = _selected_linears(model, eligible, require_cuda=True)
            packed_config = replace(config, **options(config))
            memo, packing_outputs = _pack_selected_linears(selected, packed_config)
        for layer in model.modules():
            if id(layer) not in protected and type(layer) in (EdenProjection, EdenSiTU):
                from ._frozen_eden import FrozenEden

                memo[id(layer)] = FrozenEden(layer, self.policy, self.cache_dir)
                packing_outputs.extend(memo[id(layer)].buffers())
                continue
            if (
                type(layer) is BalancedMoE
                and layer.backend == "nvfp4_situ_eden"
                and layer.expert_hidden_features in (128, 256)
            ):
                from ._frozen_situ import FrozenSiTUMoE

                memo[id(layer)] = FrozenSiTUMoE(
                    layer,
                    self.policy,
                    self.cache_dir,
                    tune_shared_input=self.tune_shared_input,
                    tune_inline_situ=self.tune_inline_situ,
                )
                packing_outputs.extend(memo[id(layer)].buffers())
                continue
            if id(layer) in protected or type(layer) not in (MXFP8Linear, NVFP4Linear):
                continue
            if layer.weight_mode == "dynamic":
                if layer.weight.device.type != "cuda":
                    raise ValueError("Expected RTX weights on CUDA")
                packed = layer.to_quantized_weight()
            else:
                packed = deepcopy(layer)
            common = {
                "bias": False,
                "device": packed.weight_data.device,
                "packed_weight": packed.packed_weight,
                "backend": packed.backend,
                "backward_config": packed.backward_config,
                **options(layer),
            }
            if isinstance(layer, MXFP8Linear):
                new = MXFP8Linear(
                    layer.in_features,
                    layer.out_features,
                    config=layer.config,
                    prequant_config=layer.prequant_config,
                    **common,
                )
            else:
                new = NVFP4Linear(
                    layer.in_features,
                    layer.out_features,
                    scaling=packed.scaling,
                    scale_config=layer.scale_config,
                    dynamic_config=layer.dynamic_config,
                    weight_prequant_config=layer.weight_prequant_config,
                    fully_prequant_config=layer.fully_prequant_config,
                    **common,
                )
            memo[id(layer)] = new
            packing_outputs.extend(new.buffers())
        if not memo:
            raise ValueError(
                "No RTX linears found. Pass a weight-only config to convert ordinary BF16 linears."
            )
        _release_async_packing_sources(packing_outputs)
        return deepcopy(model, memo).eval()


@contextmanager
def inference(
    model: nn.Module | None = None,
    *,
    config: Config | None = None,
    filter_fn: Callable[[nn.Module, str], bool] | None = None,
    policy: AutotunePolicy | None = None,
    cache_dir: Path | str | None = None,
    tune_shared_input: bool = False,
    tune_inline_situ: bool = False,
) -> Iterator[Inference | nn.Module | PreparedMXFP8Attention]:
    """Prepare packed linears and tune their inference graphs on the first call.

    With no model, yields a setup object with prepare(model, config=...).
    With a model, yields its eval snapshot with existing RTX linears packed.
    Pass config to also pack ordinary BF16 linears selected by filter_fn.
    Set tune_shared_input=True to compare separate and shared input
    preparation for frozen NVFP4 SiTU mixtures with shared experts.
    Set tune_inline_situ=True to also time on-chip activation packing
    for small square-weight H128 expert pools.
    Default effort is extensive. Reuse the snapshot across calls. Explicit
    packed-kernel configs retain precedence. The source stays unchanged.
    """
    if model is None and (config is not None or filter_fn is not None):
        raise ValueError("Pass config and filter_fn with a model or to session.prepare")
    if policy is None:
        policy = AutotunePolicy.preset("extensive")
    if not isinstance(policy, AutotunePolicy):
        raise TypeError("Expected an AutotunePolicy")
    if type(tune_shared_input) is not bool:
        raise TypeError("Expected bool tune_shared_input")
    if type(tune_inline_situ) is not bool:
        raise TypeError("Expected bool tune_inline_situ")
    session = Inference(policy, cache_dir, tune_shared_input, tune_inline_situ)
    with torch.inference_mode():
        if model is None:
            yield session
        else:
            yield session.prepare(model, config=config, filter_fn=filter_fn)
