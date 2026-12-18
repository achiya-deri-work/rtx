"""Compare complete BalancedMoE training replays across activation storage and routing schedules."""
import argparse
from itertools import accumulate
import json
from pathlib import Path
import tempfile
import time

import torch
import rtx

from .profile_transformer_stack import PACKS, paired


def prepare(layer, x, cu, tune, *, experts_only=False):
    from rtx._moe_selection import bound_config
    from rtx.moe import _packed_expert_spec, _parse
    from rtx._moe_shared import binding_identity
    from rtx._routing_varlen import workspace_bounds
    started = time.monotonic()
    if tune:
        if experts_only:
            layer.autotune_experts_(x, cu_seqlens=cu)
        else:
            layer.autotune_(x, cu_seqlens=cu)
    _, capacity = workspace_bounds(len(x), len(cu)-1, layer.num_experts, layer.top_k)
    shape = (len(x), x.size(1), layer.num_experts, capacity,
             layer.top_k, layer.expert_hidden_features)
    config, shared = layer.config, layer.shared_config.to_dict()
    router = layer.router.config
    if tune:
        spec = _packed_expert_spec(layer._expert_spec, len(cu)-1)
        config = _parse(bound_config(shape, str(x.device), spec, True))
    if tune and not experts_only:
        from rtx._routing_varlen_autotune import identity
        from rtx.routing import RoutingKernelConfig
        r = layer.router
        scores = x.new_empty((len(x), layer.num_experts), dtype=torch.float32)
        token = bound_config(*identity(scores, cu, layer.top_k, r.sinkhorn_iterations,
                                       r._selection_spec, True, r.padding == 'error'))
        router = RoutingKernelConfig.from_token(json.loads(token))
        del scores
        state = layer.shared_backward_state
        activation = "silu" if state == "recompute" else "silu:" + state
        shared = json.loads(bound_config(*binding_identity(
            x, layer.shared_gate_up[0].weight, layer.shared_down[0].weight, activation, layer._shared_spec, True)))
    print(layer.backward_state, shape, config.training_state, config.prepared.backward_preparation,
          config.prepared.joint_recompute_engine, flush=True)
    if (config.training_state, config.save_expert_output) != (layer.config.training_state, layer.save_expert_output):
        raise RuntimeError("wrong routed training state")
    meta = dict(tune_s=time.monotonic()-started, routed=config.to_dict(), shared=shared, shape=shape,
                shared_state=layer.shared_backward_state,
                router=router.to_dict())
    return meta


def capture(layer, x, cu, dy, meta):
    leaves = (x, *layer.parameters())
    fn = torch.compile(layer, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})

    def step():
        y = fn(x, cu_seqlens=cu)
        return y, *torch.autograd.grad(y, leaves, dy)

    for _ in range(4):
        step()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    y = fn(x, cu_seqlens=cu)
    meta['live'] = torch.cuda.memory_allocated() - base
    grad = torch.autograd.grad(y, leaves, dy)
    meta['peak'] = torch.cuda.max_memory_allocated() - base
    del grad, y
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        result = step()
    graph.replay()
    return graph, result, fn


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pack', choices=PACKS, default='images')
    parser.add_argument('--sequence-slots', type=int,
                        help='Pad just the boundary vector with empty sequences. Keep tokens and real lengths fixed.')
    parser.add_argument('--width', type=int, default=512)
    parser.add_argument('--experts', type=int, default=16)
    parser.add_argument('--hidden', type=int, default=128)
    parser.add_argument('--shared', type=int, default=256)
    parser.add_argument('--top-k', type=int, default=4)
    parser.add_argument('--trials', type=int, default=8)
    parser.add_argument('--calls-per-sample', type=int, default=3,
                        help='minimum workload repetitions for each tuning sample')
    parser.add_argument('--state', choices=['mxfp8', 'gate_up_bf16', 'gate_up_mxfp8'], default='mxfp8')
    parser.add_argument('--save-expert-output', action='store_true')
    parser.add_argument('--shared-state', choices=['recompute', 'bf16', 'mxfp8'])
    parser.add_argument('--router', choices=['default', 'native', 'warp', 'compare'], default='default',
                        help='Fix router and shared schedules and tune only routed experts. '
                             'compare isolates native vs warp with the same saved state')
    args = parser.parse_args()
    if args.trials and args.router == 'compare':
        parser.error('isolating the router requires --trials 0')
    experts_only = args.router != 'default'
    if args.calls_per_sample < 1:
        parser.error('calls-per-sample must be positive')
    if args.trials < 0:
        parser.error('trials must be nonnegative, 0 compares matched fixed schedules')
    torch.manual_seed(7351)
    lengths = list(PACKS[args.pack])
    if args.sequence_slots is not None:
        if args.sequence_slots < len(lengths):
            parser.error('sequence-slots cannot truncate the pack')
        lengths.extend([0] * (args.sequence_slots - len(lengths)))
    x = torch.randn(sum(lengths), args.width, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn_like(x)
    cu = torch.tensor(list(accumulate(lengths, initial=0)), device='cuda', dtype=torch.int32)
    with tempfile.TemporaryDirectory() as cache:
        config, shared = None, None
        if not args.trials or experts_only:
            from rtx.autotune.moe import make_moe_adapter, joint_recompute_seeds
            from rtx._routing_varlen import workspace_bounds
            capacity = workspace_bounds(len(x), len(lengths), args.experts, args.top_k)[1]
            shape = (len(x), args.width, args.experts, capacity, args.top_k, args.hidden)
            adapter = make_moe_adapter(shape, None)
            seed = adapter.update_fn(adapter.initial_config, 'prepared.input_preparation', 'indexed_transpose')
            seed = adapter.update_fn(seed, 'prepared.route_gradient_epilogue', 'fused')
            seed = adapter.update_fn(seed, 'prepared.dy_preparation', 'fused')
            config = next(joint_recompute_seeds(shape, seed))
            shared = rtx.MXFP8MLPConfig(gate_backend="prequant", down_backend="prequant",
                                         recompute_backend="prequant")
        def make(arm):
            use_state = arm == 'B' or args.router == 'compare'
            state = args.state if use_state else 'recompute'
            options = {}
            if args.router != 'default':
                from rtx.routing import RoutingKernelConfig
                from rtx.autotune.varlen_routing import packed_structural_seeds
                from rtx._routing_varlen import packed_warp_repair_supported, workspace_bounds
                n = workspace_bounds(len(x), len(lengths), args.experts, args.top_k)[0]
                if args.router != 'native' and not packed_warp_repair_supported(n, args.experts, args.top_k):
                    raise ValueError("Warp repair unavailable for these packed rows")
                seeds = packed_structural_seeds(RoutingKernelConfig(), max_scheduled_length=max(lengths),
                                                repair_challenger='split_warp')
                router = next(seeds)
                if args.router == 'warp' or (args.router == 'compare' and arm == 'B'):
                    router = next(seeds)
                options['config'] = router
            return rtx.BalancedMoE(args.width, args.experts, args.hidden, top_k=args.top_k,
                shared_hidden_features=args.shared, backward_state=state, device='cuda',
                config=config, shared_config=shared, router_options=options,
                shared_backward_state=args.shared_state if use_state else None,
                save_expert_output=use_state and args.save_expert_output,
                autotune='balanced' if args.trials and not experts_only else 'off', autotune_cache_dir=str(Path(cache)/state),
                tuning_policy=rtx.AutotunePolicy.preset('quick', max_trials=args.trials or 8,
                    max_seconds=240, calls_per_sample=args.calls_per_sample, allow_bf16_dw=False, backward_measurement_mode='cuda_graph'))
        baseline, saved = make('A'), make('B')
        with torch.no_grad():
            baseline.router.projection_weight.normal_(0, .01)
        saved.load_state_dict(baseline.state_dict())
        # Complete both cold searches before recording replay addresses.
        # Keep the compiled owners alive for the entire paired measurement.
        ma = prepare(baseline, x, cu, args.trials, experts_only=experts_only)
        mb = prepare(saved, x, cu, args.trials, experts_only=experts_only)
        a, ra, owner_a = capture(baseline, x, cu, dy, ma)
        b, rb, owner_b = capture(saved, x, cu, dy, mb)
        names = ['output', 'x', *dict(baseline.named_parameters())]
        errors = {}
        for name, ref, value in zip(names, ra, rb, strict=True):
            if args.router == 'compare':
                torch.testing.assert_close(value, ref, rtol=0, atol=0, msg=lambda msg: f'{name} {msg}')
            diff = value.detach().float() - ref.detach().float()
            rel = float(diff.norm() / ref.detach().float().norm().clamp_min(1e-12))
            errors[name] = rel
            limit = .003 if name == 'output' else .006
            if args.router != 'compare' and (name == 'x' or name.startswith('gate_up.')):
                limit = {'mxfp8': .006, 'gate_up_bf16': .025, 'gate_up_mxfp8': .08}[args.state]
            if not rel < limit and not float(diff.abs().max()) < 2e-7:
                raise RuntimeError((name, rel))
        record = paired(a.replay, b.replay, dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__,
            lengths=lengths, trials=args.trials, calls_per_sample=args.calls_per_sample,
            experts_only=experts_only, seed=7351, A=ma, B=mb, errors=errors))
        args.output.write_text(json.dumps(record, indent=2, allow_nan=False))
        print(record['summary'], max(errors.values()), flush=True)


if __name__ == '__main__':
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
