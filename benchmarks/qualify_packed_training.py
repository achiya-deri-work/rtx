"""Replay a packed compiled block, then verify continuation in a second process.

Run once with --phase train and once with --phase resume in the same fresh
output directory. The checkpoint at update 500 and the final snapshot are
local diagnostics. Only the JSON summary belongs in published evidence.
"""

import argparse
import json
from pathlib import Path

import torch
from torch import nn

import rtx


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        kw = {"device": "cuda", "dtype": torch.bfloat16}
        self.pre = rtx.MXFP8Linear(512, 512, autotune="off", **kw)
        self.norm = nn.RMSNorm(512, eps=1e-5, **kw)
        self.attn = rtx.MXFP8Attention(512, autotune="off", **kw)
        self.dense = rtx.NVFP4MLP(512, 512, autotune="off", **kw)
        self.moe = rtx.BalancedMoE(
            512, 8, 128, top_k=4, shared_hidden_features=512, backend="nvfp4", autotune="off", **kw
        )
        self.post = rtx.NVFP4Linear(512, 512, autotune="off", **kw)
        self.excluded = rtx.MXFP8Linear(512, 512, autotune="off", **kw)

    def forward(self, x, cu, sin, cos):
        x = self.norm(self.pre(x))
        x = x + self.attn(x, cu_seqlens=cu, max_seqlen=1024 // (cu.numel() - 1), sin=sin, cos=cos)
        return self.excluded(self.post(x + self.dense(x) + self.moe(x)))


def audit(model, opt):
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        state = opt.state[p]
        if p.dtype != torch.float32:
            assert state["master"].dtype == torch.float32, name
        for value in state.values():
            if isinstance(value, torch.Tensor):
                assert value.dtype == torch.float32 and value.isfinite().all(), name
        assert p.grad is not None and p.grad.isfinite().all(), name
    for u in opt._units:
        rebuilt = u.pack(*(opt.state[p]["master"].bfloat16() for p in u.edges))
        for cached, new in zip(u.data, rebuilt, strict=True):
            assert torch.equal(cached.view(torch.uint8), new.view(torch.uint8)), u.kind


def snapshot(model, opt, y):
    return {
        "model": model.state_dict(),
        "optimizer": opt.state_dict(),
        "rng": torch.cuda.get_rng_state(),
        "output": y.detach(),
        "gradients": {n: p.grad for n, p in model.named_parameters() if p.requires_grad},
    }


def check_snapshot(actual, reference):
    for key in ("rtx", "param_groups"):
        assert actual["optimizer"].pop(key) == reference["optimizer"].pop(key)
    for key in ("rng", "output", "gradients", "model", "optimizer"):
        torch.testing.assert_close(
            actual[key],
            reference[key],
            rtol=0,
            atol=0,
            check_device=False,
            msg=lambda s, key=key: key + " " + s,
        )


def run(args):
    torch.manual_seed(741)
    directory = args.output / args.optimizer
    directory.mkdir(parents=True, exist_ok=True)
    resume = args.phase in ("resume", "update")
    mid, end = directory / "middle.pt", directory / "end.pt"
    if not resume and (mid.exists() or end.exists()):
        raise FileExistsError("Choose a fresh qualification output directory")
    model = Block()
    state = torch.load(mid, map_location="cpu", weights_only=True) if resume else None
    if resume:
        model.load_state_dict(state["model"])
    opt = getattr(rtx.optim, args.optimizer)(model, lr=0.0001, autotune="off", exclude="excluded")
    if resume:
        opt.load_state_dict(state["optimizer"])
    if args.phase == "update":
        # Replay the recorded, already clipped gradient to isolate ownership
        # from nondeterministic reductions upstream of the optimizer.
        expected = torch.load(directory / "next.pt", map_location="cpu", weights_only=True)
        for name, p in model.named_parameters():
            if p.requires_grad:
                p.grad = expected["gradients"][name].to(p.device)
        if args.optimizer == "AdamW":
            opt.param_groups[0]["lr"] = 1e-4 * (1 - (args.steps // 2 + 1) / (2 * args.steps))
        opt.capture_step_()
        opt.step()
        audit(model, opt)
        actual = opt.state_dict()
        for key in ("rtx", "param_groups"):
            assert actual[key] == expected["optimizer"][key]
        torch.testing.assert_close(
            actual["state"], expected["optimizer"]["state"], rtol=0, atol=0, check_device=False
        )
        torch.testing.assert_close(
            model.state_dict(), expected["model"], rtol=0, atol=0, check_device=False
        )
        print("PASS captured update with recorded gradients", args.optimizer, flush=True)
        return
    compiled = torch.compile(model, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    cu = torch.arange(0, 1025, args.length, device="cuda", dtype=torch.int32)
    phase = torch.randn(1024, 32, device="cuda")
    sin, cos = phase.sin(), phase.cos()
    x = torch.randn(1024, 512, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn_like(x)

    def fb():
        opt.zero_grad(set_to_none=False)
        y = compiled(x, cu, sin, cos)
        y.backward(dy)
        return y

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fb()
        # Capturing should never advance moments or consume an update.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            y = fb()
        if resume:
            opt.capture_step_()
            torch.cuda.set_rng_state(state["rng"])
            for key in ("model", "optimizer"):
                loaded = model.state_dict() if key == "model" else opt.state_dict()["state"]
                expected = state[key] if key == "model" else state[key]["state"]
                torch.testing.assert_close(loaded, expected, rtol=0, atol=0, check_device=False)
            del loaded, expected
            del state
        else:
            torch.cuda.manual_seed(742)
        start = args.steps // 2 if resume else 0
        usage = []
        addresses = [v.data_ptr() for u in opt._units for v in u.data]
        for step in range(start + 1, args.steps + 1):
            x.normal_()
            dy.normal_(std=0.001)
            graph.replay()
            norm = nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            if args.optimizer == "AdamW":
                opt.param_groups[0]["lr"] = 1e-4 * (1 - step / (2 * args.steps))
            opt.step()
            if step == 1:
                opt.capture_step_()
            if step in (start + 1, args.steps // 2, args.steps):
                assert norm.isfinite() and y.isfinite().all()
                audit(model, opt)
                assert addresses == [v.data_ptr() for u in opt._units for v in u.data]
            if not resume and step == args.steps // 2:
                torch.save(snapshot(model, opt, y), mid)
            if step == args.steps // 2 + 1:
                first = directory / "next.pt"
                if resume:
                    check_snapshot(
                        snapshot(model, opt, y), torch.load(first, map_location="cpu", weights_only=True)
                    )
                    print("PASS first update", flush=True)
                else:
                    torch.save(snapshot(model, opt, y), first)
            if step == start + 10 or step % 50 == 0 or step == args.steps:
                torch.cuda.synchronize()
                usage.append((step, torch.cuda.memory_allocated(), torch.cuda.memory_reserved()))
                print("sample", usage[-1], flush=True)
        peak = torch.cuda.max_memory_allocated()
        if max(t[1] for t in usage) - min(t[1] for t in usage) > 0:
            raise AssertionError(f"Live allocation changed after warmup {usage}")
        final = snapshot(model, opt, y)
        if resume:
            expected = torch.load(end, map_location="cpu", weights_only=True)
            check_snapshot(final, expected)
        else:
            torch.save(final, end)
        stats = {
            "phase": args.phase,
            "optimizer": args.optimizer,
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(),
            "start": start,
            "steps": args.steps,
            "length": args.length,
            "fp32_states": True,
            "packed_bytes": sum(m["packed_bytes"] for m in opt.packed_weights().values()),
            "peak_allocated": peak,
            "samples": usage,
            "exact_continuation": resume or None,
        }
        (directory / f"{args.phase}.json").write_text(json.dumps(stats, indent=2) + "\n")
        print("PASS", args.optimizer, args.phase)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=("train", "resume", "update"), required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--length", type=int, choices=(64, 512), default=512)
    parser.add_argument("--optimizer", choices=("AdamW", "Muon"), required=True)
    args = parser.parse_args()
    if args.steps < 40 or args.steps % 2:
        parser.error("Use an even update count of at least 40")
    run(args)
