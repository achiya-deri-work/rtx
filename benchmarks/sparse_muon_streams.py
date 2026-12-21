"""Schedule independent PyTorch Muon solves on CUDA streams for the 303M study."""

import torch
from torch.optim._muon import _adjust_lr, _zeropower_via_newtonschulz


class StreamSolves:
    """Fixed parameter/gradient addresses. Call after Torch allocates FP32 state.

    The stock per-matrix solver and momentum operations are captured. Only the
    two scalar-dependent weight operations are issued outside the graph, over
    the parent allocations. Inputs are clipped FP32 gradients in virtual order.
    """

    @torch.no_grad()
    def __init__(self, opt, masters, banks, count=24):
        (group,) = opt.param_groups
        leaves = group["params"]
        if type(opt) is not torch.optim.Muon or not 1 <= count <= len(leaves):
            raise ValueError("Expected Torch Muon and a valid stream count")
        self.opt = opt
        self.masters = list(masters)
        self.outputs = []
        pairs = []
        self.rates = []
        for w, bank in zip(self.masters, banks, strict=True):
            bank.validate()
            if (
                w.data_ptr() != bank.weight.data_ptr()
                or w.shape != bank.weight.shape
                or not w.is_contiguous()
            ):
                raise ValueError("Expected aliased master bank")
            ps = list(bank.parameters())
            if any(
                p.shape != ps[0].shape
                or p.grad is None
                or not p.is_cuda
                or p.dtype != torch.float32
                for p in ps
            ):
                raise ValueError(
                    "Expected homogeneous FP32 CUDA matrices with gradients"
                )
            # Never pass the packed shape into the LR rule.
            self.rates.append(ps[0].shape)
            buf = torch.empty_like(w, dtype=torch.bfloat16)
            self.outputs.append(buf)
            pairs.extend(zip(ps, buf.view(len(ps), *ps[0].shape), strict=True))
        if [id(p) for p, _ in pairs] != [id(p) for p in leaves]:
            raise ValueError("Virtual weights must match Torch's parameter order")
        self.streams = [torch.cuda.Stream() for _ in range(count)]
        root = torch.cuda.current_stream()
        if root == torch.cuda.default_stream():
            raise ValueError("Capture on a non-default stream")
        mu = group["momentum"]

        def solve(p, out):
            g = p.grad
            m = opt.state[p]["momentum_buffer"]
            m.lerp_(g, 1 - mu)
            direction = g.lerp(m, mu) if group["nesterov"] else m
            out.copy_(
                _zeropower_via_newtonschulz(
                    direction, group["ns_coefficients"], group["ns_steps"], group["eps"]
                )
            )

        # Initialize per-stream library handles on scratch with no state mutation.
        for stream in self.streams:
            stream.wait_stream(root)
            with torch.cuda.stream(stream):
                for shape in set(self.rates):
                    _zeropower_via_newtonschulz(
                        torch.zeros(shape, device="cuda"),
                        group["ns_coefficients"],
                        group["ns_steps"],
                        group["eps"],
                    )
            root.wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=root):
            for i, stream in enumerate(self.streams):
                stream.wait_stream(root)
                with torch.cuda.stream(stream):
                    for p, out in pairs[
                        i * len(pairs) // count : (i + 1) * len(pairs) // count
                    ]:
                        solve(p, out)
            for stream in self.streams:
                root.wait_stream(stream)

    @torch.no_grad()
    def step(self, lr):
        group = self.opt.param_groups[0]
        group["lr"] = lr
        self.graph.replay()
        for w, out, shape in zip(self.masters, self.outputs, self.rates, strict=True):
            w.mul_(1 - lr * group["weight_decay"])
            w.add_(out, alpha=-_adjust_lr(lr, group["adjust_lr_fn"], shape))
