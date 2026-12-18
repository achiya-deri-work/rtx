"""Compare compiled packed ViT updates with BF16 features and FP32 AdamW masters."""
import argparse
import copy
import json
from pathlib import Path

import torch
from torch import Tensor
import rtx

from benchmarks.probe_packed_imagenette import compare, install_resized, load_model
from benchmarks.train_packed_imagenette import B, D, MAX, Images, backend_api, loss_fn, stage

# Static training policy. The outer CUDA graph owns the compiled model and optimizer.
OPTIONS = dict(epilogue_fusion=True, prologue_fusion=True, max_autotune=True,
               max_autotune_gemm=True, aggressive_fusion=True, triton__cudagraphs=False,
               max_autotune_pointwise=True, online_softmax=True, layout_optimization=True,
               b2b_gemm_pass=True, joint_graph_constant_folding=True, benchmark_epilogue_fusion=True,
               inplace_buffers=False, allow_buffer_reuse=True, reorder_for_locality=True,
               group_fusion=True, triton__persistent_reductions=True, use_fast_math=True,
               emulate_precision_casts=True)
OPTIONS = {k.replace("__", "."): v for k, v in OPTIONS.items()}


def register_fa4():
    """Expose the pinned FA4 training kernels to AOTAutograd for this one workload."""
    from flash_attn.cute.interface import _flash_attn_bwd, _flash_attn_fwd

    @torch.library.custom_op("imagenette::fa4", mutates_args=())
    def fa4(q: Tensor, k: Tensor, v: Tensor, cu: Tensor) -> tuple[Tensor, Tensor]:
        out, lse, *_ = _flash_attn_fwd(q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu,
                                      max_seqlen_q=MAX, max_seqlen_k=MAX,
                                      softmax_scale=D**-.5, return_lse=True)
        return out, lse

    @fa4.register_fake
    def fake(q, k, v, cu):
        return q.new_empty(q.shape), q.new_empty((q.size(1), q.size(0)), dtype=torch.float32)

    @torch.library.custom_op("imagenette::fa4_bwd", mutates_args=())
    def bwd(q: Tensor, k: Tensor, v: Tensor, cu: Tensor, out: Tensor, lse: Tensor,
            grad: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        return _flash_attn_bwd(q, k, v, out, grad, lse, D**-.5,
                               cu_seqlens_q=cu, cu_seqlens_k=cu,
                               max_seqlen_q=MAX, max_seqlen_k=MAX)

    @bwd.register_fake
    def fake_bwd(q, k, v, cu, out, lse, grad):
        return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)

    def setup(ctx, inputs, output):
        ctx.save_for_backward(*inputs, *output)
        ctx.mark_non_differentiable(output[1])

    def backward(ctx, grad, _):
        return *bwd(*ctx.saved_tensors, grad), None

    fa4.register_autograd(backward, setup_context=setup)

    def call(q, k, v, *, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, causal, scale):
        assert cu_seqlens_q is cu_seqlens_k and max_seqlen_q == max_seqlen_k == MAX
        assert not causal and scale == D**-.5
        return fa4(q, k, v, cu_seqlens_q)[0]

    return call


def build(snapshot, inputs, backend, reference, *, fresh=None, mlp_factory=None):
    master, opt = load_model(snapshot) if fresh is None else fresh
    model = copy.deepcopy(master)
    for layer in model.modules():
        if isinstance(layer, (torch.nn.Linear, rtx.MXFP8MLP)) and layer is not model.head:
            layer.bfloat16()
    if mlp_factory is not None:
        for block in model.blocks:
            block.mlp = mlp_factory(block.mlp)
        if list(dict(master.named_parameters())) != list(dict(model.named_parameters())):
            raise ValueError("The MLP control must preserve optimizer parameter order")
    params, weights = list(master.parameters()), list(model.parameters())
    for group in opt.param_groups:
        group["capturable"] = True
    state = params + [opt.state[p][k] for p in params for k in ("exp_avg", "exp_avg_sq", "step")]
    saved = [t.detach().clone() for t in state]

    @torch.no_grad()
    def restore():
        torch._foreach_copy_(state, saved)
        torch._foreach_copy_(weights, params)

    def forward(batch):
        y = model(batch, backend, bf16_stream=True)
        return loss_fn(y, batch[-1]), y.detach()

    compiled = torch.compile(forward, fullgraph=True, dynamic=False, options=OPTIONS)

    def step():
        model.zero_grad(set_to_none=True)
        loss, y = compiled(inputs)
        loss.backward()
        for w, p in zip(weights, params, strict=True):
            p.grad = w.grad.to(torch.float32, copy=True)
        norm = torch.nn.utils.clip_grad_norm_(params, 1.)
        opt.step()
        with torch.no_grad():
            torch._foreach_copy_(weights, params)
        return loss.detach(), y, norm

    for _ in range(3):
        restore()
        step()
    restore()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    graph.capture_begin(capture_error_mode="thread_local")
    try:
        result = step()
    finally:
        graph.capture_end()
    # Hold all capture-owned objects and pointers through the last replay.
    def check():
        restore()
        model.zero_grad(set_to_none=True)
        y = model(inputs, reference, bf16_stream=True)
        loss = loss_fn(y, inputs[-1])
        loss.backward()
        expected = torch.cat([w.grad.float().flatten() for w in weights])
        model.zero_grad(set_to_none=True)
        graph.replay()
        observed = torch.cat([g.float().flatten() for g in captured])
        stats = dict(logits=compare(y.detach(), result[1]), gradients=compare(expected, observed),
                     losses=[loss.item(), result[0].item()], grad_norm=result[2].item())
        if (stats['logits']['relative_l2'] > .03 or stats['gradients']['cosine'] < .98
                or not all(torch.isfinite(t).all() for t in result)):
            raise RuntimeError(stats)
        return stats

    captured = [w.grad for w in weights]
    return restore, graph, result, check, model


def run(args):
    reference, info = backend_api("fa4", args)
    fa = register_fa4()
    images = Images(args.data)
    install_resized(images)
    snapshot = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if "mlp_config" in snapshot:
        plan = args.checkpoint.parent.parent / f"plan-{16384 if args.pack == 'standard' else 14176}.json"
        snapshot["mlp_config"] = json.loads(plan.read_text())
    ids, _, aug, _ = next(images.epoch(98326))
    cases = {"mixed": 0, "outlier": 3} if args.pack == "standard" else {"resized": -1}
    inputs = tuple(t.clone() for t in images.batch(ids, next(iter(cases.values())), aug))
    arms = {}
    for arm, backend, eager in (("A", fa, reference), ("B", None, None)):
        print("compiling", arm, flush=True)
        arms[arm] = build(snapshot, inputs, backend, eager)
        print("compiled", arm, flush=True)

    records = {}
    for name, slot in cases.items():
        desc = ids, slot, aug, B
        stage(inputs, images, desc)
        controls = {arm: v[3]() for arm, v in arms.items()}
        print(name, controls, flush=True)

        def prepare(arm):
            arms[arm][0]()

        def train(arm):
            stage(inputs, images, desc)
            arms[arm][1].replay()

        if args.trace:
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            for arm in arms:
                prepare(arm)
                torch.cuda.synchronize()
                with torch.cuda.nvtx.range(f"{name}/{arm}"):
                    train(arm)
                    torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
        else:
            try:
                from paired_bench import measure
            except ModuleNotFoundError:
                from benchmarks.profile_transformer_stack import paired as measure
            rec = measure(lambda: train("A"), lambda: train("B"), prepare=prepare,
                          metadata=dict(case=name, tokens=len(inputs[0]), controls=controls,
                                        A="FA4", B="RTX MXFP8"))
            records[name] = rec
            print(name, rec["summary"], flush=True)
        for arm in arms:
            torch.testing.assert_close(arms[arm][2][0].item(), controls[arm]["losses"][1],
                                       atol=1e-5, rtol=1e-5)
    torch.cuda.synchronize()
    args.output.write_text(json.dumps(dict(fa4=info["pin"], options=OPTIONS, mlp_config=snapshot.get("mlp_config"),
                                           checkpoint=snapshot["meta"], result=records), allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--fa4-source", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--pack", choices=("standard", "resized"), default="standard")
    p.add_argument("--trace", action="store_true")
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    with torch.cuda.stream(torch.cuda.Stream()):
        run(p.parse_args())
