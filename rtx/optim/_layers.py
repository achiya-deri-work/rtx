"""Adapters for training from optimizer-owned packed weights."""

import torch
from torch import nn
from torch.nn import functional as F


class Gated:
    def __init__(self, gate, down, activation, config=None):
        self.gate, self.down, self.activation, self.config = gate, down, activation, config
        gate.activation = activation
        gate.interleave = down is not None and gate.kind == "mxfp8" and activation != "situ"
        if gate.interleave:
            gate.consumer_edges = (gate.edge, down.edge)

    def _mlp(self, x, option, route):
        from ._glu import MLP

        g, b = self.gate, self.down
        vec, mx = option
        a = x.reshape(-1, x.shape[-1]).contiguous()
        gate_key = g.search.dw(a, g.edge, g.dw)
        down_key = b.dw
        shape = (a.size(0), b.edge.size(0), b.edge.size(1))
        if shape in b.search.gradients:
            down_key = b.search.gradients[shape]
        elif (
            b.search.mode != "off"
            and not torch.compiler.is_compiling()
            and torch.is_grad_enabled()
            and not torch.cuda.is_current_stream_capturing()
        ):
            from ..mlp import _dequant_op
            from ._glu import gate

            h, codes = gate(a.detach(), *g.data[:2], self.activation, vec, None)
            down_key = b.search.dw(_dequant_op(h, codes, h.size(1)), b.edge, b.dw)
        return MLP.apply(
            a, g.edge, b.edge, *g.data, *b.data, self.activation, mx, (gate_key, down_key), vec
        )

    def __call__(self, x, *, norm_weight=None, norm_eps=1e-5, norm_policy="standard", residual=None):
        if norm_weight is not None:
            if norm_policy not in ("standard", "dual", "checkpointed", "checkpointed_fused"):
                raise ValueError("Invalid norm policy")
            if residual is not None:
                residual = x = x + residual
            x = F.rms_norm(x.float(), (x.size(-1),), norm_weight.float(), norm_eps).bfloat16()
        elif residual is not None:
            raise ValueError("residual needs a norm weight")
        if self.gate.interleave:
            g, b = self.gate, self.down
            seed = (g.vec, (g.mx, g.mx, False))
            option = g.search.select(g, x, seed, self._mlp)
            out = self._mlp(x, option, None)
            out = out.view(*x.shape[:-1], b.edge.size(0))
            return out if residual is None else (out, residual)
        if self.gate.gate:
            return self.down(self.gate(x))
        gate, up = self.gate(x).float().chunk(2, -1)
        if self.activation == "situ":
            a, b = self.config.beta, self.config.linear_beta
            hidden = (a * b) * torch.tanh(gate / a) * torch.sigmoid(gate) * torch.tanh(up / b)
        else:
            hidden = getattr(F, self.activation)(gate) * up
        out = hidden.bfloat16()
        if self.down is not None:
            out = self.down(out)
        return out if residual is None else (out, residual)


class Dense:
    def __init__(self, pair, plan):
        self.pair, self.plan = pair, plan

    def __call__(self, x):
        return self.pair.dense(x, self.plan)


class Attention:
    def __init__(self, products):
        self.products = products
        self.plans = {}

    def _inputs(self, args, norms):
        from ..self_attention import _normalize

        tensors, cu, bound, d, _, _, _ = args
        x, _, _, _, _, affine, gain, sin, cos, *context = tensors
        q_proj, k_proj, v_proj, _ = self.products
        cu_k, bound_k = None, 0
        if context:
            source, sk, ck = context
            cu, cu_k = cu
            bound, bound_k = bound
            if norms is not None:
                if norms[0] is not None:
                    x = _normalize(norms[0], x)
                if norms[1] is not None:
                    source = _normalize(norms[1], source)
        else:
            if norms is not None:
                x = _normalize(norms, x)
            source = x
        from ._linear import Part

        if isinstance(q_proj, Part) and not context:
            stack = q_proj.stack
            q, k, v = stack.project(x, 0, 3).split(stack.widths, dim=-1)
        else:
            q = q_proj(x)
            if isinstance(k_proj, Part):
                k, v = k_proj.stack.project(source, k_proj.i, 2).chunk(2, -1)
            else:
                k, v = k_proj(source), v_proj(source)
        q, k, v = (t.unflatten(-1, (-1, d)) for t in (q, k, v))
        tables = ()
        if affine is not None:
            if gain is None:
                gain = affine.new_zeros((q.size(1), 1, 1))
            if sin is None:
                sin = affine.new_zeros((x.size(0), d // 2))
                cos = torch.ones_like(sin)
            tables = (affine, gain, sin, cos)
            if context:
                if sk is None:
                    sk = affine.new_zeros((source.size(0), d // 2))
                    ck = torch.ones_like(sk)
                tables += (sk, ck)
        return q, k, v, cu, bound, cu_k, bound_k, tables

    @staticmethod
    def _key(q, k, v, cu, bound, cu_k, bound_k, tables):
        return (
            q.device.index,
            cu.numel(),
            bound,
            bound_k,
            cu_k is not None,
            bool(tables),
            *((tuple(t.shape), tuple(t.stride())) for t in (q, k, v)),
        )

    def autotune(self, args, norms, samples, policy, root, cache_only):
        from ..autotune._cute_panels import tune
        from ..attention import _window

        if torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Warm optimizer-owned attention before capture")
        # Packed projections are tuned by the optimizer. Prepare the actual
        # QKV layout once and time the rotary attention adjoint separately.
        with torch.no_grad():
            inputs = self._inputs(args, norms)
        q, k, v, cu, bound, cu_k, bound_k, tables = inputs
        plan = tune(
            q,
            k,
            v,
            cu,
            bound,
            cu_k=cu_k,
            bound_k=bound_k,
            causal=args[4],
            window=_window(args[-1].window_size, args[4])[1],
            tables=tables,
            eps=args[5],
            workload_samples=samples,
            tuning_policy=policy,
            autotune_cache_dir=root,
            cache_only=cache_only,
        )
        key = self._key(*inputs), args[-1].window_size
        if len(self.plans) >= 64 and key not in self.plans:
            self.plans.pop(next(iter(self.plans)))
        self.plans[key] = plan
        return plan

    def __call__(self, args, norms, residual):
        from .. import _mxfp8_cute as mx
        from ..attention import _window

        inputs = self._inputs(args, norms)
        q, k, v, cu, bound, cu_k, bound_k, tables = inputs
        d, causal, eps = args[3:6]
        o_proj = self.products[3]
        plan = self.plans.get((self._key(*inputs), args[-1].window_size)) if self.plans else None
        if plan is None:
            plan = mx.native_plan(
                d,
                bool(tables),
                hk=k.size(1),
                hq=q.size(1),
                causal=causal,
                bound=max(bound, bound_k),
                batch=cu.numel() - 1,
                ragged_stats=cu_k is None,
                window=_window(args[-1].window_size, causal)[1],
            )
        cu, plan = mx._validate(
            q, k, v, cu, bound, 0, causal, tables, eps, plan, cu_k, bound_k
        )
        o = mx._apply(
            q, k, v, cu, bound, 0, causal, eps, tuple(plan), cu_k, bound_k, *tables,
            window=_window(args[-1].window_size, causal)[1],
        )
        y = o_proj(o.flatten(1))
        return y if residual is None else y + residual


class Projection(nn.Module):
    """Keep attention submodule calls on the same packed projection."""

    def __init__(self, layer, product):
        super().__init__()
        self.weight = layer.weight
        self.register_parameter("bias", None)
        self.in_features = layer.in_features
        self.out_features = layer.out_features
        self.product = product

    def forward(self, x):
        return self.product(x)


class Bank(nn.Module):
    """A gradient leaf per physical bank. Preserve logical names on export."""

    def __init__(self, layer):
        super().__init__()
        self.names = layer._names
        self.shapes = layer._shapes
        self.weight = nn.Parameter(layer.weight.new_zeros(()).expand(layer.packed_shape))

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        for name, value in zip(
            self.names, self.master.bfloat16().view(-1, *self.shapes[0]), strict=True
        ):
            destination[prefix + "projections." + name + ".weight"] = value


def _reject_load(*args):
    raise RuntimeError(
        "Load model weights before constructing an RTX optimizer, then load optimizer state"
    )


class Slot:
    def __init__(self, name, module, key, *, split=False, bank=None):
        self.name = name
        self.module = module
        self.key = key
        self.split = split
        self.bank = bank
        self.edge = getattr(module, key)
        self.master = (self.edge if bank is None else bank.weight).detach().float()
        self.stamp = None

    def attach(self):
        if self.bank is not None:
            self.module.master = self.master
            self.bank = None
        else:
            self.edge.set_(self.edge.new_zeros(()).expand_as(self.edge))
            key, master = self.key, self.master

            def save(module, state, prefix, metadata):
                state[prefix + key] = master.bfloat16()

            self.module.register_state_dict_post_hook(save)
        self.stamp = self.edge._version
