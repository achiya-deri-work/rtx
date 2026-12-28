"""Single-device SM120 optimizers with packed weights for training."""

import math

import torch

__all__ = ["AdamW", "Muon", "RMSNormLinear", "rmsnorm_linear"]


def __getattr__(name):
    if name in ("RMSNormLinear", "rmsnorm_linear"):
        from . import _prenorm

        return getattr(_prenorm, name)
    raise AttributeError(name)


def _orthogonalize(g, split, steps):
    rows = g.size(-2) // (2 if split else 1)
    cols = g.size(-1)
    a = g.reshape(-1, rows, cols).bfloat16()
    if rows > cols:
        a = a.mT
    a = a / a.norm(dim=(1, 2), keepdim=True).clamp_min(1e-7)
    for _ in range(steps):
        gram = torch.bmm(a, a.mT)
        poly = torch.baddbmm(gram, gram, gram, beta=-4.775, alpha=2.0315)
        a = torch.baddbmm(a, poly, a, beta=3.4445)
    return (a.mT if rows > cols else a).reshape_as(g)


def _muon(s, st, grad, group, *, out=None, clip=None):
    master = s.master
    if "momentum_buffer" not in st:
        st["momentum_buffer"] = torch.zeros_like(master)
    mu = group["momentum"]
    grad = grad.float()
    if clip is not None:
        grad = grad * clip
    buf = st["momentum_buffer"].lerp_(grad, 1 - mu)
    look = grad.lerp_(buf, mu) if group["nesterov"] else buf
    heads = getattr(s, "head_rows", None)
    if heads:
        look = look.view(-1, heads, look.size(-1))
    result = _orthogonalize(look, s.split, group["ns_steps"]).view_as(master)
    m, n = master.shape[-2:]
    if heads:
        m = heads
    elif s.split:
        m //= 2
    ratio = (
        0.2 * math.sqrt(max(m, n))
        if group["adjust_lr_fn"] == "match_rms_adamw"
        else math.sqrt(max(1, m / n))
    )
    lr = group["lr"]
    master.mul_(1 - lr * group["weight_decay"]).add_(result, alpha=-lr * ratio)
    return master.bfloat16() if out is None else out.copy_(master)


def _adam(s, st, grad, group, scalars, control=None, *, out=None, clip=None):
    master = s.master
    if "exp_avg" not in st:
        st["exp_avg"] = torch.zeros_like(master)
        st["exp_avg_sq"] = torch.zeros_like(master)
    t = st.get("step", 0) + 1
    if control is None:
        st["step"] = t
    lr = group["lr"]
    b1, b2 = group["betas"]
    eps = group["eps"]
    decay = lr * group["weight_decay"]
    m, v = st["exp_avg"], st["exp_avg_sq"]
    step, correction = lr / (1 - b1**t), math.sqrt(1 - b2**t)
    if (b1, b2, eps) == (0.9, 0.95, 1e-8) and grad.is_contiguous() and grad.data_ptr() % 8 == 0:
        from ..kernels.expert_adamw import ExpertAdamW
        from ..kernels.mxfp8_saved import launch

        key = (decay, step, correction)
        if control is None and key not in scalars:
            scalars[key] = torch.tensor([1.0, *key], dtype=torch.float32, pin_memory=True).to(
                master.device, non_blocking=True
            )
            if clip is not None:
                scalars[key][0].copy_(clip)
        y = torch.empty_like(grad) if out is None else out
        launch(
            ExpertAdamW(),
            grad.numel(),
            1,
            master,
            grad,
            m,
            v,
            y,
            scalars[key] if control is None else control,
        )
        return y
    g = grad.float()
    if clip is not None:
        g = g * clip
    m.lerp_(g, 1 - b1)
    v.mul_(b2).addcmul_(g, g, value=1 - b2)
    master.mul_(1 - decay).addcdiv_(m, v.sqrt().div_(correction).add_(eps), value=-step)
    return master.bfloat16() if out is None else out.copy_(master)


class _Packed(torch.optim.Optimizer):
    @torch.no_grad()
    def _init(
        self,
        model,
        lr,
        betas,
        eps,
        weight_decay,
        exclude,
        weight_storage,
        autotune,
        tuning_policy,
        autotune_cache_dir,
        muon,
    ):
        from ..autotune.effort import AutotunePolicy
        from ._bind import Bindings
        from ._tuning import Search, choose

        if tuning_policy is not None and not isinstance(tuning_policy, AutotunePolicy):
            raise TypeError("Expected AutotunePolicy")
        if weight_storage not in ("auto", "mxfp8", "nvfp4", "nvfp4_mxfp8"):
            raise ValueError("Unknown projection storage")
        if autotune not in ("off", "cache", "balanced", "quick", "thorough", "extensive"):
            raise ValueError("Invalid autotuning effort")
        if (
            len(betas) != 2
            or not all(0 <= b < 1 for b in betas)
            or not (eps > 0 and lr >= 0 and weight_decay >= 0)
        ):
            raise ValueError("Invalid optimizer hyperparameters")
        if autotune not in ("off", "cache"):
            tuning_policy = tuning_policy or AutotunePolicy.preset(autotune)
            autotune = "balanced"
        tuning = autotune, tuning_policy, autotune_cache_dir
        b = Bindings(model, exclude, tuning, weight_storage)
        self._slots = b.slots
        self._units = b.units
        if muon.get("qkv_mode") == "head":
            for slot in b.slots.values():
                slot.head_rows = getattr(slot, "attention_rows", None)
        self._device = next(iter(b.slots)).device
        self._capture = None
        self._clip = torch.ones((), device=self._device, dtype=torch.float32)
        self.last_grad_norm = None
        self._norm_leaves = {}
        self.tuning_results = {}
        self.gram_results = {}
        self.muon_results = {}
        self._mx_schedule = None
        memo = {}
        with torch.cuda.device(self._device):
            for u in b.units:
                slots = [b.slots[p] for p in u.edges]
                weights = [s.master.bfloat16() for s in slots]
                report = self.tuning_results[slots[0].name] = {
                    "writer": choose(u, weights, tuning, memo),
                    "training": {},
                }
                u.search = Search(tuning, report["training"])
                if u.kind in ("direct", "mxfp8"):
                    from ._tuning import ProjectionSearch

                    kind = "norm_direct" if u.kind == "direct" else "norm_mx"
                    u.prenorm = ProjectionSearch(u, kind, tuning, report.setdefault("prenorm", {}))
                if u.kind == "direct" and len(u.edges) == 3:
                    u.rotary = ProjectionSearch(u, "rotary", tuning, report.setdefault("rotary", {}))
                if hasattr(u, "joint"):
                    u.joint.search = Search(tuning, report.setdefault("joint", {}))
                u.data = tuple(t.detach() for t in u.pack(*weights))
        b.attach()
        from ._layers import _reject_load

        model.register_load_state_dict_pre_hook(_reject_load)
        other = [p for p in model.parameters() if p.requires_grad and p not in b.slots]
        groups = [dict(params=list(b.slots), **muon)]
        if other:
            groups.append({"params": other, "lr": muon.get("adamw_lr", lr)})
        super().__init__(groups, {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay})
        self._names = tuple(n for n, p in model.named_parameters() if p.requires_grad)
        self._muon = bool(muon)
        for p, s in b.slots.items():
            self.state[p]["master"] = s.master

    _delayed = None

    def _check_recipe(self, g=None):
        if g is None:
            g = self.param_groups[0]
        if self._muon:
            if (g["momentum"], g["nesterov"], g["ns_steps"], g["adjust_lr_fn"]) != (
                0.95,
                True,
                5,
                "match_rms_adamw",
            ):
                raise ValueError("Delayed Muon needs Nesterov 0.95, five steps and AdamW RMS matching")
        elif tuple(g["betas"]) != (0.9, 0.95) or g["eps"] != 1e-8:
            raise ValueError("Delayed AdamW needs betas (0.9, 0.95) and eps 1e-8")

    @torch.no_grad()
    def enable_delayed_experts_(
        self, *, grad_norm="auto", saved_input="slot", shared_dw="backward", shared_input="global"
    ):
        """Opt into independent directional NVFP4 fits using the preceding peak.

        Call immediately after construction, before tuning or compiling. All
        routed SiTU H128 or H256 pairs must be homogeneous and active on every step.
        Use hidden route gradients and 16-point rotations. Set the module's
        situ_square_weights for H128 only. Both sizes publish separate 1x16
        fits for the forward and input-gradient products.
        A single flag transfer checks the fits after each update, including
        captured updates. The outer scales and pending peaks are checkpointed.

        saved_input="token" stores one NVFP4 input per token for the
        ordinary balanced scatter and restores expert order in backward.
        Other schedules retain their existing slot layout.

        shared_dw="forward" prepares the shared RHT128 SiTU expert's two
        dW inputs in forward. This moves the random sign draws earlier
        and trades forward time for a shorter backward. Use the same setting
        on resume. Requires one shared expert per delayed H256 bank.

        shared_input="row" opts into one-pass equalization for a separate
        D1024 H256 shared RHT128 expert. Requires shared_dw="backward".
        This changes input scales, stochastic draws and dW reduction order.
        Use the same option on resume. Routed experts retain their own scales.

        grad_norm="auto" tunes the FP32 clipping reduction alongside grouped
        dW. Use "torch" to preserve the original order or skip partials when
        clipping is disabled. "fused" requests partials without a search.
        Accumulated or edited gradients use the full reduction either way.
        """
        from ._grad_norm import ExpertNorm
        from ._publication import Group

        if saved_input not in ("token", "slot"):
            raise ValueError("Expected saved_input=token or slot")
        if shared_dw not in ("forward", "backward"):
            raise ValueError("Expected shared_dw=forward or backward")
        if shared_input not in ("global", "row"):
            raise ValueError("Expected shared_input=global or row")
        if shared_input == "row" and shared_dw != "backward":
            raise ValueError("Row equalization requires shared_dw=backward")
        if grad_norm not in ("auto", "torch", "fused"):
            raise ValueError("Expected grad_norm=auto, torch or fused")

        if self._delayed or self._capture or any(len(self.state[p]) != 1 for p in self._slots):
            raise RuntimeError("Enable delayed experts before warmup")
        self._check_recipe()
        pairs = tuple(u for u in self._units if u.kind == "eden_experts")
        plans = [u.delayed_plan() for u in pairs]
        if shared_dw == "forward" or shared_input == "row":
            from ._shared import forward_plan

            if any(
                not hasattr(u, "joint")
                or u.square
                or u.joint.dense.pair.rotation != 128
                or u.joint.dense.pair.search.by_shape
                for u in pairs
            ):
                raise ValueError("Expected H256 experts with one untuned shared RHT128 SiTU expert")
            if shared_input == "row" and any(
                tuple(w.shape for w in u.joint.dense.pair.edges) != ((512, 1024), (1024, 256))
                for u in pairs
            ):
                raise ValueError("Row equalization requires a D1024 H256 shared expert")
        if not pairs or any(
            u.fixed
            or u.rotation != 16
            or plan.dx_panel != 128
            or plan.down_panel != 128
            or plan.plan(rotation_size=16, square_weights=True).adjoint_path
            not in ("strips", "strips_wide")
            or u.search.by_shape
            for u, plan in zip(pairs, plans, strict=True)
        ):
            raise ValueError(
                "Expected untuned native H128 or H256 SiTU pairs with rotation 16 and 128 panels"
            )
        entries = [(p, self._slots[p].master) for u in pairs for p in u.edges]
        with torch.cuda.device(self._device):
            publication = Group(entries, self._muon)
            for i, u in enumerate(pairs):
                u.plan = plans[i]
                u.data = publication.operands(i)
                u.delayed = True
                u.save_tokens = saved_input == "token"
                if shared_dw == "forward":
                    u.joint.dense.plan = forward_plan(u.joint.dense.plan)
                elif shared_input == "row":
                    from ._shared_row import RowPlan

                    u.joint.dense.plan = RowPlan()
                    u.joint.policy = "separate"
                if (
                    grad_norm != "torch"
                    and u.route_gradient == "hidden"
                    and u.edges[0].size(0) > 1
                ):
                    u.norm = ExpertNorm(u, grad_norm)
                    self._norm_leaves.update(zip(u.edges, u.norm.leaves, strict=True))
        self._delayed = publication
        self.expert_repairs = 0
        return self

    def zero_grad(self, set_to_none=True):
        for leaf in self._norm_leaves.values():
            leaf.grad = None
        super().zero_grad(set_to_none=set_to_none)

    def _global_norm(self, params):
        from ._grad_norm import global_norm

        return global_norm(params, self._norm_leaves)

    def _publish_group(self, control, banks):
        pub = self._delayed
        group = self.param_groups[0]
        for p, w in pub.writers:
            st = self.state[p]
            if self._muon:
                if "momentum_buffer" not in st:
                    st["momentum_buffer"] = torch.zeros_like(w.master)
                w.m = st["momentum_buffer"]
                clip, rates = banks[p]
            else:
                if "exp_avg" not in st:
                    st.update(
                        exp_avg=torch.zeros_like(w.master), exp_avg_sq=torch.zeros_like(w.master), step=0
                    )
                w.m, w.v = st["exp_avg"], st["exp_avg_sq"]
                t = st["step"] + 1
                if control is None:
                    st["step"] = t
        if not self._muon:
            clip = None
            rates = control
            if rates is None:
                lr = group["lr"]
                rates = torch.tensor(
                    [1.0, lr * group["weight_decay"], lr / (1 - 0.9**t), math.sqrt(1 - 0.95**t)],
                    dtype=torch.float32,
                    pin_memory=True,
                ).to(self._device, non_blocking=True)
        if not self._muon and control is None:
            rates[0].copy_(self._clip)
        pub.advance(clip, rates)

    def autotune_(self, forward, *, tune_gram=True):
        """Warm an example training forward and its gradients before compilation.

        The closure must return a differentiable tensor. Use one call per
        representative workload. Tuning preserves gradients and RNG state.
        Use tune_gram=False to tune the model without searching Muon schedules.
        """
        if (
            torch.compiler.is_compiling()
            or torch.cuda.is_current_stream_capturing()
            or torch.is_inference_mode_enabled()
        ):
            raise RuntimeError("Warm packed workloads in eager training outside graph capture")
        with (
            torch.cuda.device(self._device),
            torch.random.fork_rng(devices=[self._device]),
            torch.enable_grad(),
        ):
            if tune_gram and self._muon and not hasattr(self, "_gram_plans") and not self._capture:
                from ._gram import tune

                tune(self, self._units[0].search)
            y = forward()
            if not isinstance(y, torch.Tensor) or not y.requires_grad:
                raise ValueError("Expected a differentiable tensor from the warmup closure")
            torch.autograd.grad(y, tuple(self._slots), torch.randn_like(y), allow_unused=True)
        return self

    def packed_weights(self):
        """Describe each resident operand group without materializing BF16 weights."""
        return {
            self._slots[u.edges[0]].name: {
                "format": u.kind,
                "delayed": getattr(u, "delayed", False),
                "grad_norm": u.norm.policy if getattr(u, "norm", None) else "torch",
                "backward": (
                    "mxfp8" if u.kind in ("nvfp4", "mxfp8", "mx_experts", "hybrid_experts") else "nvfp4"
                ),
                "weights": tuple(self._slots[p].name for p in u.edges),
                "packed_bytes": sum(v.numel() * v.element_size() for v in u.data),
                "master_bytes": sum(self._slots[p].master.numel() * 4 for p in u.edges),
            }
            for u in self._units
        }

    def _manifest(self):
        return (
            2,
            (type(self).__name__, tuple(getattr(s, "head_rows", None) for s in self._slots.values()))
            if any(getattr(s, "head_rows", None) for s in self._slots.values())
            else type(self).__name__,
            self._names,
            tuple((tuple(p.shape), str(p.dtype)) for g in self.param_groups[1:] for p in g["params"]),
            tuple(
                (
                    u.kind,
                    tuple((self._slots[p].name, tuple(p.shape), self._slots[p].split) for p in u.edges),
                    tuple(
                        getattr(u, k, None)
                        for k in (
                            "activation",
                            "rotation",
                            "fixed",
                            "square",
                            "route_gradient",
                            "policy",
                            "region",
                            "gate",
                        )
                    ),
                )
                for u in self._units
            ),
        )

    def state_dict(self):
        result = {**super().state_dict(), "rtx": self._manifest()}
        if self._delayed:
            result["expert_scales"] = self._delayed.state_dict()
        return result

    @torch.no_grad()
    def load_state_dict(self, state_dict):
        if state_dict.get("rtx") != self._manifest():
            raise ValueError("Incompatible RTX optimizer checkpoint")
        if ("expert_scales" in state_dict) != bool(self._delayed):
            raise ValueError("Checkpoint expert scale policy mismatch")
        groups = state_dict["param_groups"]
        if self._muon and groups[0].get("qkv_mode", "matrix") != self.param_groups[0].get(
            "qkv_mode", "matrix"
        ):
            raise ValueError("Checkpoint Muon QKV policy mismatch")
        if self._delayed:
            self._check_recipe(groups[0])
            self._delayed.validate(state_dict["expert_scales"])
        self._capture = None
        ids = groups[0]["params"]
        restored = {}
        rem = dict(state_dict["state"])
        for idx, (p, s) in zip(ids, self._slots.items(), strict=True):
            st = rem.pop(idx)
            allowed = (
                {"master", "momentum_buffer"}
                if self._muon
                else {"master", "exp_avg", "exp_avg_sq", "step"}
            )
            if set(st) != {"master"} and set(st) != allowed:
                raise ValueError(f"Incomplete moments for {s.name}")
            if self._muon is False and "step" in st and (type(st["step"]) is not int or st["step"] < 0):
                raise ValueError(f"Invalid step for {s.name}")
            if any(not isinstance(v, torch.Tensor) for k, v in st.items() if k != "step") or any(
                v.shape != p.shape or v.dtype != torch.float32
                for v in st.values()
                if isinstance(v, torch.Tensor)
            ):
                raise ValueError(f"Invalid master or moments for {s.name}")
            restored[p] = {
                k: v.to(p.device, copy=True) if isinstance(v, torch.Tensor) else v for k, v in st.items()
            }
        # torch.optim casts floating state to the gradient leaf dtype. Restore
        # all master weights and moments separately to preserve FP32 precision.
        fallback = {}
        for saved, current in zip(groups[1:], self.param_groups[1:], strict=True):
            for idx, p in zip(saved["params"], current["params"], strict=True):
                if idx not in rem:
                    continue
                st = rem.pop(idx)
                keys = {"exp_avg", "exp_avg_sq"}
                if p.dtype in (torch.bfloat16, torch.float16):
                    keys.add("master")
                if set(st) != keys | {"step"} or any(
                    not isinstance(st[k], torch.Tensor)
                    or st[k].dtype != torch.float32
                    or st[k].shape != p.shape
                    for k in keys
                ):
                    raise ValueError("Invalid fallback AdamW master or moments")
                step = st["step"]
                if (
                    not isinstance(step, torch.Tensor)
                    or step.ndim
                    or step.dtype != torch.float32
                    or not step.item() >= 0
                    or not step.item().is_integer()
                ):
                    raise ValueError("Invalid fallback AdamW step")
                fallback[p] = {k: st[k].to(p.device, copy=True) for k in keys}
                fallback[p]["step"] = step.to("cpu", copy=True)
        if rem:
            raise ValueError("Unknown RTX optimizer checkpoint entries")
        if (
            self._delayed
            and not self._muon
            and len({restored[p].get("step", 0) for p, _ in self._delayed.writers}) != 1
        ):
            raise ValueError("Inconsistent delayed expert steps")
        super().load_state_dict({"state": {}, "param_groups": groups})
        for p, st in fallback.items():
            self.state[p] = st
            if "master" in st:
                p.copy_(st["master"])
        for p, st in restored.items():
            master = self._slots[p].master
            master.copy_(st["master"])
            self.state[p] = {**st, "master": master}
        if self._delayed:
            self._delayed.restore(state_dict["expert_scales"])
        self._update(rebuild=True)

    @torch.no_grad()
    def capture_step_(self, *, pool=None):
        """Capture the owned update after one warm step. Keep gradient storage stable.

        An optional CUDA graph pool may be shared with the preceding training
        graph. Capture both on the same non-default stream. Replay training
        then update in order, without concurrency. Keep gradients and any
        other outputs needed by the update alive across both captures.
        """
        group = self.param_groups[0]
        self._capture = None
        params = group["params"]
        if self._delayed:
            self._check_recipe()
        if any(
            p.grad is None
            or not p.grad.is_contiguous()
            or p.grad.data_ptr() % 8
            or len(self.state[p]) < 2
            for p in params
        ):
            raise RuntimeError("Warm all packed parameters and keep contiguous gradients before capture")
        if not self._muon and (
            tuple(group["betas"]) != (0.9, 0.95)
            or group["eps"] != 1e-8
            or len({self.state[p]["step"] for p in params}) != 1
        ):
            raise ValueError("AdamW capture needs synchronous steps and the fused AdamW recipe")
        with torch.cuda.device(self._device):
            if self._muon:
                # A fresh process can restore gradients and capture before
                # its first matrix product. cuBLAS handle creation cannot
                # run inside capture. Do not warm by advancing the optimizer.
                torch.cuda.current_blas_handle()
                from ._gram import controls

                control = controls(self)
            else:
                control = torch.empty(4, device=self._device, dtype=torch.float32)
            graph = torch.cuda.CUDAGraph()
            stream = torch.cuda.current_stream() if pool is not None else None
            with torch.cuda.graph(graph, pool=pool, stream=stream):
                self._update(control=control)
        self._capture = (
            graph,
            control,
            tuple((p.grad, p.grad.data_ptr()) for p in params),
            self._capture_key(),
        )
        return self

    def _capture_key(self):
        return {
            k: v
            for k, v in self.param_groups[0].items()
            if k != "params" and (self._muon or k not in ("lr", "weight_decay"))
        }

    def _replay(self):
        graph, control, grads, key = self._capture
        group = self.param_groups[0]
        params = group["params"]
        if key != self._capture_key() or any(
            p.grad is not g or g.data_ptr() != ptr for p, (g, ptr) in zip(params, grads, strict=True)
        ):
            raise RuntimeError(
                "Captured update changed. Keep gradient buffers with zero_grad(set_to_none=False) or call release_graph_()"
            )
        if not self._muon:
            t = self.state[params[0]]["step"] + 1
            lr = group["lr"]
            scalars = [1.0, lr * group["weight_decay"], lr / (1 - 0.9**t), math.sqrt(1 - 0.95**t)]
            control.copy_(torch.tensor(scalars, pin_memory=True, dtype=torch.float32), non_blocking=True)
            for p in params:
                self.state[p]["step"] = t
        graph.replay()
        for unit in self._units:
            torch.autograd.graph.increment_version(unit.data)
            for p in unit.edges:
                torch.autograd.graph.increment_version(p)
                self._slots[p].stamp = p._version

    def release_graph_(self):
        self._capture = None
        return self

    def _update(self, rebuild=False, control=None):
        group = self.param_groups[0]
        scalars = {}
        with torch.cuda.device(self._device):
            if control is not None and not self._muon:
                control[0].copy_(self._clip)
            dense, banks = {}, {}
            if self._muon and not rebuild:
                from . import _gram

                dense, banks = _gram.update(self, control)
            if self._delayed and not rebuild:
                self._publish_group(control, banks)
            scheduled = ()
            if control is not None and self._mx_schedule is not None and not rebuild:
                scheduled = self._mx_schedule.capture(self, banks)
            for unit in self._units:
                if unit in scheduled or getattr(unit, "delayed", False):
                    torch.autograd.graph.increment_version(unit.data)
                    for p in unit.edges:
                        torch.autograd.graph.increment_version(p)
                        self._slots[p].stamp = p._version
                    continue
                if not rebuild and all(p.grad is None for p in unit.edges):
                    continue
                weights = []
                for p in unit.edges:
                    s = self._slots[p]
                    if rebuild or p.grad is None:
                        w = s.master.bfloat16()
                    elif p in banks:
                        w = _gram.bank(self, p, banks[p])
                    elif p in dense:
                        w = dense.pop(p)
                    elif self._muon:
                        w = _muon(s, self.state[p], p.grad, group, clip=self._clip)
                    else:
                        w = _adam(s, self.state[p], p.grad, group, scalars, control, clip=self._clip)
                    weights.append(w)
                if not hasattr(unit, "publish") or not unit.publish(*weights):
                    for dst, src in zip(unit.data, unit.pack(*weights), strict=True):
                        dst.view(torch.uint8).copy_(src.view(torch.uint8))
                for p in unit.edges:
                    torch.autograd.graph.increment_version(p)
                    self._slots[p].stamp = p._version

    @torch.no_grad()
    def step(self, closure=None, *, max_grad_norm=None):
        """Optionally clip the global gradient norm in FP32 inside the updates.

        Gradients are left unscaled. last_grad_norm is the pre-clip CUDA scalar.
        Use in place of a separate clip_grad_norm_ call, after accumulation.
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for p, s in self._slots.items():
            if p._version != s.stamp or p.device != self._device or p.stride(-1) != 0:
                raise RuntimeError(f"Externally modified weight placeholder {s.name}")
        if self._delayed:
            self._check_recipe()
            if self._capture is None:
                self._delayed.check_gradients()
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Use capture_step_() so delayed overflow checks run outside capture")
        if max_grad_norm is not None:
            if (
                not isinstance(max_grad_norm, (int, float))
                or not math.isfinite(max_grad_norm)
                or max_grad_norm < 0
            ):
                raise ValueError("Expected finite nonnegative max_grad_norm")
            params = [p for g in self.param_groups for p in g["params"] if p.grad is not None]
            if any(p.grad.device != self._device or p.grad.is_sparse for p in params):
                raise ValueError("Fused clipping needs dense gradients on the optimizer device")
            if params:
                self.last_grad_norm = self._global_norm(params)
            else:
                self.last_grad_norm = self._clip.new_zeros(())
            self._clip.copy_((max_grad_norm / (self.last_grad_norm + 1e-6)).clamp_(max=1))
        elif self.last_grad_norm is not None:
            self._clip.fill_(1.0)
            self.last_grad_norm = None
        if self._capture is None:
            self._update()
        else:
            self._replay()
        if self._delayed:
            for i, (flag, *_) in enumerate(self._delayed.flags.tolist()):
                if flag:
                    self._delayed.writers[i][1].recover()
                    self.expert_repairs += 1
        self._step_fallback()
        return loss

    def _step_fallback(self):
        for group in self.param_groups[1:]:
            params = [p for p in group["params"] if p.grad is not None]
            if not params:
                continue
            states = [self.state[p] for p in params]
            for p, st in zip(params, states):
                if not st:
                    if p.dtype in (torch.bfloat16, torch.float16):
                        st["master"] = p.detach().float()
                    target = st.get("master", p)
                    st.update(
                        step=torch.zeros((), dtype=torch.float32, device="cpu"),
                        exp_avg=torch.zeros_like(target),
                        exp_avg_sq=torch.zeros_like(target),
                    )
            targets = [st.get("master", p) for p, st in zip(params, states)]
            torch.optim._functional.adamw(
                targets,
                [
                    p.grad.to(t.dtype) * self._clip
                    if getattr(self, "last_grad_norm", None) is not None
                    else p.grad.to(t.dtype)
                    for p, t in zip(params, targets, strict=True)
                ],
                [s["exp_avg"] for s in states],
                [s["exp_avg_sq"] for s in states],
                [],
                [s["step"] for s in states],
                amsgrad=False,
                beta1=group["betas"][0],
                beta2=group["betas"][1],
                lr=group["lr"],
                weight_decay=group["weight_decay"],
                eps=group["eps"],
                maximize=False,
            )
            for p, target in zip(params, targets):
                if p is not target:
                    p.copy_(target)


class AdamW(_Packed):
    """Own the trainable RTX matrices in a model and update FP32 masters with AdamW."""

    def __init__(
        self,
        model,
        lr=3e-4,
        *,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.01,
        exclude=(),
        weight_storage="auto",
        autotune="balanced",
        tuning_policy=None,
        autotune_cache_dir=None,
    ):
        self._init(
            model,
            lr,
            betas,
            eps,
            weight_decay,
            exclude,
            weight_storage,
            autotune,
            tuning_policy,
            autotune_cache_dir,
            {},
        )


class Muon(_Packed):
    """Batched Muon on logical RTX matrices and AdamW on other trainable parameters."""

    def __init__(
        self,
        model,
        lr=3e-4,
        *,
        momentum=0.95,
        nesterov=True,
        ns_steps=5,
        adjust_lr_fn="match_rms_adamw",
        qkv_mode="matrix",
        adamw_lr=None,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.01,
        exclude=(),
        weight_storage="auto",
        autotune="balanced",
        tuning_policy=None,
        autotune_cache_dir=None,
    ):
        if not (
            0 <= momentum < 1
            and type(ns_steps) is int
            and ns_steps > 0
            and (adamw_lr is None or adamw_lr >= 0)
        ):
            raise ValueError("Invalid Muon settings")
        if qkv_mode not in ("matrix", "head"):
            raise ValueError("Expected qkv_mode=matrix or head")
        if adjust_lr_fn not in ("match_rms_adamw", "original"):
            raise ValueError("Invalid Muon LR scaling")
        self._init(
            model,
            lr,
            betas,
            eps,
            weight_decay,
            exclude,
            weight_storage,
            autotune,
            tuning_policy,
            autotune_cache_dir,
            {
                "qkv_mode": qkv_mode,
                "momentum": momentum,
                "nesterov": nesterov,
                "ns_steps": ns_steps,
                "adjust_lr_fn": adjust_lr_fn,
                "adamw_lr": lr if adamw_lr is None else adamw_lr,
            },
        )
