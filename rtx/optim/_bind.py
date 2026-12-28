"""Plan all replacements before changing the first parameter."""

from collections import Counter
from fnmatch import fnmatchcase

import torch
from torch import nn

from ..experimental_eden_layers import EdenProjection, EdenSiTU
from ..fp4 import NVFP4Linear
from ..fp4_mlp import NVFP4MLP
from ..fp8 import MXFP8Linear
from ..glu import MXFP8GLU
from ..mlp import MXFP8MLP
from ..moe import BalancedMoE
from ..self_attention import MXFP8Attention
from ..virtual import VirtualLayer
from ._experts import Pair
from ._layers import Attention, Bank, Dense, Gated, Projection, Slot
from ._linear import Matrix


def join(name, key):
    return name + "." + key if name else key


class Bindings:
    def __init__(self, model, exclude, tuning, storage):
        if not isinstance(model, nn.Module):
            raise TypeError("Pass the model to rtx.optim so projections can be bound by name")
        if any(
            p.requires_grad and p.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            for p in model.parameters()
        ):
            raise ValueError("FP32 optimizer state requires FP16, BF16 or FP32 trainable parameters")
        if isinstance(exclude, str):
            exclude = (exclude,)
        self.exclude = tuple(exclude)
        self.tuning = tuning
        self.storage = storage
        self.slots = {}
        self.units = []
        self.pending = []
        self.seen = Counter(id(p) for _, p in model.named_parameters(remove_duplicate=False))
        if any(hasattr(m, "_rtx_owned") or hasattr(m, "_rtx_routed") for m in model.modules()):
            raise ValueError("An RTX optimizer already owns this model")
        for name, module in model.named_modules():
            if not self.skip(name):
                self.layer(name, module)
        if not self.slots:
            raise ValueError("No eligible trainable RTX weights")
        if len({s.edge.device for s in self.slots.values()}) != 1:
            raise ValueError("Use one RTX optimizer per device")

    def skip(self, name):
        parts = name.split(".")
        return any(
            fnmatchcase(".".join(parts[:i]), g) for g in self.exclude for i in range(1, len(parts) + 1)
        )

    def slot(self, name, module, key="weight", split=False):
        path = join(name, key)
        bank = isinstance(module, VirtualLayer)
        params = tuple(module.parameters()) if bank else (getattr(module, key),)
        if (
            self.skip(path)
            or self.skip(name)
            or not any(p is not None and p.requires_grad for p in params)
        ):
            return None
        for p in params:
            if (
                p.grad is not None
                or not p.requires_grad
                or self.seen[id(p)] != 1
                or p.dtype != torch.bfloat16
                or not p.is_cuda
                or not p.is_contiguous()
                or p.numel() >= 2**31
            ):
                raise ValueError(
                    f"{path} needs unique trainable contiguous BF16 CUDA weights with no pending gradients"
                )
            if torch.cuda.get_device_capability(p.device) != (12, 0):
                raise ValueError("Packed training requires SM120")
            if any(n % 128 for n in p.shape):
                raise ValueError(f"{path} requires dimensions divisible by 128, or exclude it")
        s = Slot(path, Bank(module) if bank else module, key, split=split, bank=module if bank else None)
        self.slots[s.edge] = s
        return s

    def product(self, s, kind, ordinary=None):
        if s is None:
            return ordinary
        if self.storage != "auto":
            kind = {"nvfp4": "direct", "nvfp4_mxfp8": "nvfp4", "mxfp8": "mxfp8"}[self.storage]
        unit = Matrix(s.edge, kind, self.tuning)
        unit.edges = (s.edge,)
        self.units.append(unit)
        return unit

    def pair(self, g, w, kind):
        if g is None or w is None:
            if g is not w:
                raise ValueError("Exclude both weights of a gated layer together")
            return None
        p = Pair(g.edge, w.edge, kind)
        self.units.append(p)
        return p

    def layer(self, name, m):
        if isinstance(m, (MXFP8Linear, NVFP4Linear)) and m.weight_mode != "dynamic":
            return
        if isinstance(m, MXFP8MLP) and m.precision != "mxfp8":
            return
        if isinstance(m, (MXFP8Linear, NVFP4Linear, EdenProjection, MXFP8GLU)):
            s = self.slot(name, m, split=isinstance(m, MXFP8GLU))
            if s is None:
                return
            kind = "mxfp8"
            if isinstance(m, NVFP4Linear):
                if m.scaling not in ("current", "jit_row_region"):
                    raise ValueError(f"Exclude {name} to keep {m.scaling} scaling")
                kind = "nvfp4"
            elif isinstance(m, EdenProjection):
                if m.dx_fit != "standard":
                    raise ValueError("Packed updates require standard dX")
                kind = m.gradient_policy
            obj = self.product(s, kind)
            if isinstance(m, NVFP4Linear) and obj.kind == "nvfp4" and m.scaling == "jit_row_region":
                obj.region = m._forward_config_key
            if isinstance(m, MXFP8GLU):
                if m.output_format != "bf16":
                    raise ValueError("Packed training requires a differentiable BF16 GLU output")
                obj = Gated(obj, None, m.activation)
            self.pending.append((m, "_rtx_owned", obj))
        elif isinstance(m, (MXFP8MLP, NVFP4MLP, EdenSiTU)):
            a = self.slot(name, m, "gate_up_weight", True)
            b = self.slot(name, m, "down_weight")
            if a is None and b is None:
                return
            if a is None or b is None:
                raise ValueError("Exclude both MLP weights together")
            if isinstance(m, EdenSiTU):
                obj = Dense(self.pair(a, b, "dense_eden"), m.schedule)
            else:
                kind = "nvfp4" if isinstance(m, NVFP4MLP) else "mxfp8"
                gate, down = self.product(a, kind), self.product(b, kind)
                if isinstance(m, NVFP4MLP) and gate.kind == "nvfp4":
                    from .. import fp4

                    for u, c in [(gate, m.config.gate_up), (down, m.config.down)]:
                        u.region = fp4._intern_forward_config(
                            fp4.NVFP4ForwardConfig.from_materialized(c)
                        )
                    gate.gate = m._config_key
                obj = Gated(gate, down, m.activation, getattr(m, "config", None))
            self.pending.append((m, "_rtx_owned", obj))
        elif isinstance(m, MXFP8Attention):
            from ..self_attention import MXFP8CrossAttention
            from ._linear import Part, Stack

            keys = ("q_proj", "k_proj", "v_proj", "out_proj")
            slots = [self.slot(join(name, key), getattr(m, key)) for key in keys]
            for s in slots[:3]:
                if s is not None:
                    s.attention_rows = m.head_dim
            if not any(slots):
                return
            parts = {}
            direct = self.storage == "nvfp4" and m.config.qkv_projection != "separate"
            if (direct or self.storage in ("auto", "mxfp8")) and slots[1] and slots[2]:
                first = (
                    1
                    if isinstance(m, MXFP8CrossAttention) or m.kv_dim != m.embed_dim or slots[0] is None
                    else 0
                )
                stack = Stack(
                    tuple(s.edge for s in slots[first:3]), self.tuning, "direct" if direct else "mxfp8"
                )
                self.units.append(stack)
                parts = {i: Part(stack, i - first) for i in range(first, 3)}
            products = []
            for i, (key, s) in enumerate(zip(keys, slots, strict=True)):
                layer = getattr(m, key)
                product = parts[i] if i in parts else self.product(s, "mxfp8", layer)
                if s is not None:
                    s.module = Projection(layer, product)
                    self.pending.append((m, key, s.module))
                products.append(product)
            self.pending.append((m, "_rtx_owned", Attention(products)))
        elif isinstance(m, BalancedMoE) and m.backend in ("mxfp8", "nvfp4", "nvfp4_situ_eden"):
            kind = {"mxfp8": "mx_experts", "nvfp4": "hybrid_experts", "nvfp4_situ_eden": "eden_experts"}[
                m.backend
            ]
            a = self.slot(join(name, "gate_up"), m.gate_up, split=True)
            b = self.slot(join(name, "down"), m.down)
            pair = self.pair(a, b, kind)
            if pair is not None:
                pair.policy = m.nvfp4_gate_scale
                if kind == "eden_experts":
                    pair.configure(m)
                self.pending.extend(
                    ((m, "gate_up", a.module), (m, "down", b.module), (m, "_rtx_routed", pair))
                )
            for i, (gate, down) in enumerate(zip(m.shared_gate_up, m.shared_down, strict=True)):
                a = self.slot(join(name, f"shared_gate_up.{i}"), gate, split=True)
                b = self.slot(join(name, f"shared_down.{i}"), down)
                if a is None and b is None:
                    continue
                if a is None or b is None:
                    raise ValueError("Exclude both shared projections together")
                if kind == "eden_experts":
                    from ..experimental_situ_moe import SHARED_SCHEDULE

                    shared = self.pair(a, b, "dense_eden")
                    shared.rotation = m.situ_shared_rotation_size
                    obj = Dense(shared, SHARED_SCHEDULE)
                    if (
                        pair is not None
                        and len(m.shared_gate_up) == 1
                        and pair.rotation == 16
                        and (
                            (pair.square and shared.rotation == 16)
                            or (not pair.square and pair.edges[1].size(-1) == 256)
                        )
                        and pair.route_gradient == "hidden"
                    ):
                        from ._shared import Shared

                        pair.joint = Shared(pair, obj)
                else:
                    obj = Gated(self.product(a, "mxfp8"), self.product(b, "mxfp8"), "silu")
                self.pending.extend(
                    ((m.shared_gate_up, str(i), a.module), (a.module, "_rtx_shared", obj))
                )

    def attach(self):
        for s in self.slots.values():
            s.attach()
        for module, key, value in self.pending:
            setattr(module, key, value)
        self.pending.clear()
