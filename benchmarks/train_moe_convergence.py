"""Matched packed FineWeb byte MLM training with routed activation storage as the only variable."""
import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import rtx
from rtx._routing_varlen import workspace_bounds
from rtx.autotune.moe import joint_recompute_seeds, make_moe_adapter
from rtx.autotune.varlen_routing import packed_structural_seeds
from rtx.routing import RoutingKernelConfig
from benchmarks.train_byte_attention import MASK, SEP, IGNORE, examples, split_windows, step_policy
from benchmarks.train_decoder import _atomic_json, _atomic_torch_save, _sha256


D, E, K, H, SHARED = 512, 36, 6, 128, 256
BOUND, TOKENS = 4096, 16384
ARMS = ('recompute', 'gate_up_mxfp8')
BUCKETS = (8, 16, 32, 64)


def bucket(batch):
    cu = batch[-1]
    if cu.device.type != 'cpu' or cu[-1].item() != len(batch[0]):
        raise ValueError('Expected CPU offsets ending at the real token count')
    # Only trailing repeats of the last offset are padding. Preserve interior empties.
    used = int(np.searchsorted(cu.numpy(), len(batch[0])))
    slots = next((b for b in BUCKETS if used <= b), None)
    if slots is None:
        raise ValueError('Too many sequences for a pack')
    return (*batch[:-1], cu[:slots+1])


def schedules():
    shape = (TOKENS, D, E, workspace_bounds(TOKENS, 16, E, K)[1], K, H)
    adapter = make_moe_adapter(shape, None)
    seed = adapter.initial_config
    for key, value in [('input_preparation', 'indexed_transpose'), ('route_gradient_epilogue', 'fused'),
                       ('dy_preparation', 'fused')]:
        seed = adapter.update_fn(seed, 'prepared.' + key, value)
    config = next(joint_recompute_seeds(shape, seed))
    config = replace(config, prepared=replace(config.prepared, capacity_multiple=32))
    router = next(packed_structural_seeds(RoutingKernelConfig(), max_scheduled_length=4098))
    return config, replace(router, packed_repair_backend='split_warp')


class Block(nn.Module):
    def __init__(self, arm, depth, schedules):
        super().__init__()
        cfg, router = schedules
        self.pre = nn.LayerNorm(D, bias=False)
        self.mid = nn.LayerNorm(D, bias=False)
        self.attn = rtx.MXFP8SelfAttention(D, head_dim=64, config=rtx.MXFP8AttentionConfig(
            qkv_projection='combined', output_storage='mxfp8', output_backward='mxfp8'))
        self.ffn = rtx.BalancedMoE(D, E, H, top_k=K, shared_hidden_features=SHARED, config=cfg,
            autotune='off', router_options=dict(config=router), backward_state=arm,
            shared_backward_state='mxfp8', shared_config=rtx.MXFP8MLPConfig(
                gate_backend='prequant', down_backend='prequant', recompute_backend='prequant'))
        for layer in (self.attn.q_proj, self.attn.k_proj, self.attn.v_proj):
            nn.init.normal_(layer.weight, std=.02)
        nn.init.normal_(self.ffn.router.projection_weight, std=.01)
        for layer in (self.attn.out_proj, self.ffn.down, self.ffn.shared_down):
            for p in layer.parameters():
                nn.init.normal_(p, std=.02 / math.sqrt(2*depth))

    def forward(self, x, sin, cos, cu):
        x = x + self.attn(self.pre(x).bfloat16(), sin=sin, cos=cos, cu_seqlens=cu, max_seqlen=BOUND)
        return x + self.ffn(self.mid(x).bfloat16(), cu_seqlens=cu)


class Encoder(nn.Module):
    def __init__(self, arm, depth):
        super().__init__()
        self.embed = nn.Embedding(MASK+1, D)
        nn.init.normal_(self.embed.weight, std=.02)
        cfg = schedules()
        self.blocks = nn.ModuleList(Block(arm, depth, cfg) for _ in range(depth))
        self.norm = nn.LayerNorm(D, bias=False)
        phase = torch.outer(torch.arange(BOUND).float(), 160000. ** (-torch.arange(32)/32))
        self.register_buffer('sin', phase.sin(), persistent=False)
        self.register_buffer('cos', phase.cos(), persistent=False)

    def forward(self, ids, pos, cu):
        x = self.embed(ids)
        sin, cos = self.sin[pos], self.cos[pos]
        for block in self.blocks:
            x = block(x, sin, cos, cu)
        return F.linear(self.norm(x).bfloat16(), self.embed.weight[:MASK].bfloat16()).float()


def digest(h, tensors):
    for t in tensors:
        h.update(t.detach().reshape(-1).view(torch.uint8).numpy().tobytes())


class Trainer:
    def __init__(self, model, *, direct_grad_ids=()):
        self.model = model
        self.params = list(model.parameters())
        # Separate FP32 masters for every projection. Keep VirtualLayer views intact.
        self.master = [nn.Parameter(p.detach().float().clone()) for p in self.params]
        for source, p in zip(self.params, self.master, strict=True):
            if id(source) not in direct_grad_ids:
                p.grad = torch.empty_like(p)
        self.lr = torch.zeros((), device='cuda')
        groups = [dict(params=[p for p in self.master if (p.ndim == 2) == decay],
                       weight_decay=.1 if decay else 0.) for decay in (True, False)]
        self.opt = torch.optim.AdamW(groups, lr=self.lr, betas=(.9, .95), fused=True, capturable=True)
        self.graphs = {}

    def capture(self, batch, *, trim_warmup=False):
        slots = len(batch[-1])-1
        if slots in self.graphs:
            return
        print('warming', slots, flush=True)
        buf = tuple(t.cuda() for t in batch)
        ids, labels, pos, *head_args, cu = buf

        def run():
            self.model.zero_grad(set_to_none=True)
            logits = self.model(ids, pos, cu, *head_args)
            loss = F.cross_entropy(logits, labels)
            loss.backward()
            # Each graph owns different leaf gradients. Publish into common optimizer storage.
            self.publish_gradients()
            return loss.detach(), (logits.detach().argmax(-1) == labels).sum()

        for _ in range(2):
            eager = run()[0].item()
        if trim_warmup:
            # The captured backward owns new leaf gradients in its graph pool.
            self.model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            result = run()
        graph.replay()
        if not math.isclose(result[0].item(), eager, abs_tol=1e-4):
            raise RuntimeError('Eager and graph loss disagree')
        self.graphs[slots] = (graph, buf, result)
        print('captured', slots, eager, torch.cuda.memory_allocated(), flush=True)

    def replay(self, batch):
        graph, buf, result = self.graphs[len(batch[-1])-1]
        for dst, src in zip(buf, batch, strict=True):
            dst.copy_(src, non_blocking=True)
        graph.replay()
        return result

    def publish_gradients(self):
        torch._foreach_copy_([p.grad for p in self.master], [p.grad for p in self.params])

    def write_parameters(self):
        torch._foreach_copy_(self.params, self.master)

    def update(self):
        norm = nn.utils.clip_grad_norm_(self.master, 1., foreach=True)
        self.opt.step()
        self.write_parameters()
        return norm

    @torch.no_grad()
    def prepare_update(self):
        update = self.update
        # Warm fused AdamW with zero LR, then restore the fresh state in place.
        update()
        self.update_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.update_graph, stream=torch.cuda.current_stream()):
            self.norm = update()
        self.update_graph.replay()

    @torch.no_grad()
    def reset_optimizer(self):
        for state in self.opt.state.values():
            for t in state.values():
                t.zero_()

    def step(self, batch, lr):
        self.lr.fill_(lr)
        loss, _ = self.replay(batch)
        self.update_graph.replay()
        return torch.stack((loss, self.norm)).tolist()


def memory():
    free, total = torch.cuda.mem_get_info()
    return dict(peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved(),
                resident=total-free)


def train(args):
    start = time.monotonic()
    folder = args.output / args.arm
    folder.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    data = np.load(args.corpus, mmap_mode='r')
    if data.dtype != np.uint16 or data.ndim != 1 or data.max() > SEP:
        raise ValueError('Expected a uint16 byte corpus')
    offsets, tail = split_windows(data, TOKENS, 24576, args.val_batches + 514, args.seed)
    if not (data[tail[512]:tail[514]] == SEP).any():
        raise ValueError('Holdout and validation overlap')
    def pack(offset, seed, rate=.15, evaluation=False):
        return bucket(examples(data[offset:offset+TOKENS], BOUND, mlm=True, seed=seed,
                               rate=rate, evaluation=evaluation))

    val = [pack(o, 98231+i, evaluation=True) for i, o in enumerate(tail[514:])]
    val_id = hashlib.sha256()
    for batch in val:
        digest(val_id, batch)
    # Find the exact set of graphs needed before timing or changing any weights.
    samples = {}
    for batch in val:
        samples.setdefault(len(batch[-1])-1, batch)
    lengths = []
    for idx, o in enumerate(offsets):
        ends = np.flatnonzero(data[o:o+TOKENS] == SEP)+1
        if not len(ends) or ends[-1] != TOKENS:
            ends = np.append(ends, TOKENS)
        count = int(((np.diff(ends, prepend=0) + BOUND-1)//BOUND).sum())
        slots = next(b for b in BUCKETS if count <= b)
        lengths.append(slots)
        if slots not in samples:
            samples[slots] = pack(o, args.seed+idx+1, .30)

    model = Encoder(args.arm, args.layers)
    initial = hashlib.sha256()
    digest(initial, model.parameters())
    ffn = model.blocks[0].ffn
    meta = dict(seed=args.seed, width=D, layers=args.layers, experts=E, top_k=K, hidden=H,
                shared=SHARED, head_dim=64, task='bidi_mlm', bound=BOUND, tokens=TOKENS,
                arm=args.arm, shared_state=ffn.shared_backward_state, router=ffn.router.config.to_dict(),
                expert_plan=ffn.config.to_dict(), lr=args.lr, minutes=args.minutes,
                optimizer='FP32 masters, fused AdamW, betas 0.9/0.95, decay 0.1 on matrices, clip 1',
                parameters=sum(p.numel() for p in model.parameters()), initial=initial.hexdigest(),
                validation=val_id.hexdigest(), corpus_sha256=_sha256(args.corpus), holdout_start=tail.start,
                val_start=tail[514], val_batches=len(val), buckets=sorted(samples),
                gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                ordinal=os.environ.get('CUDA_VISIBLE_DEVICES'), source=_sha256(Path(__file__)))
    _atomic_json(folder/'config.json', meta)
    print('initialized', args.arm, meta['parameters'], meta['initial'], Counter(lengths), flush=True)
    trainer = Trainer(model.cuda())
    # A hard-routing plan belongs to one layer on one stream. Retain the
    # entire stack from warmup through capture, beyond the default 8-entry LRU.
    resources = rtx.ExecutionResources()
    with resources.activate():
        for slots in sorted(samples):
            trainer.capture(samples[slots])
            print('memory', memory(), flush=True)
    trainer.prepare_update()
    calibration = []
    for i, o in enumerate(offsets[:36], 1):
        begin = time.monotonic()
        loss, norm = trainer.step(pack(o, args.seed+i, .30), 0.)
        if not math.isfinite(loss+norm):
            raise FloatingPointError((loss, norm))
        if i > 4:
            calibration.append(time.monotonic()-begin)
    trainer.reset_optimizer()
    warm_hash = hashlib.sha256()
    digest(warm_hash, (p.cpu() for p in trainer.params))
    if warm_hash.hexdigest() != meta['initial']:
        raise RuntimeError('Warmup changed model weights')
    ready = dict(initial=meta['initial'], validation=meta['validation'], corpus_sha256=meta['corpus_sha256'],
                 layers=args.layers, seed=args.seed, lr=args.lr, source=meta['source'], minutes=args.minutes)
    timing = dict(**ready, step_s=float(np.mean(calibration)), memory=memory(), setup_s=time.monotonic()-start)
    _atomic_json(folder/'ready.json', timing)
    print('ready', timing, flush=True)
    peer = args.output / next(a for a in ARMS if a != args.arm) / 'ready.json'
    deadline = time.monotonic()+900
    while not peer.is_file():
        if time.monotonic() > deadline:
            raise RuntimeError('Other arm did not initialize')
        time.sleep(.25)
    other = json.loads(peer.read_text())
    if any(other[key] != value for key, value in ready.items()):
        raise RuntimeError('Paired setup mismatch')
    slow = max(timing['step_s'], other['step_s'])
    # All validation batches run through the same captured model without optimizer updates.
    interval = 1024
    budget = args.minutes*60 / slow
    steps = min(len(offsets), max(1, int((budget - 2*len(val))/(1 + len(val)/interval))))
    meta.update(steps=steps, interval=interval, bucket_counts=dict(Counter(lengths[:steps])))
    _atomic_json(folder/'config.json', meta)
    print('budget', steps, 'steps', steps*TOKENS, 'tokens', flush=True)
    digest_train = hashlib.sha256()
    total = 0
    train_s = 0.
    durations = []
    clock = time.monotonic()

    def evaluate():
        nll = hits = count = 0
        for batch in val:
            loss, correct = trainer.replay(batch)
            n = int((batch[1] != IGNORE).sum())
            nll += loss.item()*n
            hits += correct.item()
            count += n
        if not math.isfinite(nll):
            raise FloatingPointError('Nonfinite validation loss')
        return dict(bits=nll/count/math.log(2), accuracy=hits/count, targets=count)

    with (folder/'metrics.jsonl').open('x', buffering=1) as log:
        for i in range(steps+1):
            row = dict(step=i)
            if i:
                tick = time.monotonic()
                lr, rate = step_policy(i, steps, args.lr)
                batch = pack(offsets[i-1], args.seed+i, rate)
                slots = len(batch[-1])-1
                assert slots == lengths[i-1]
                digest(digest_train, batch)
                total += int((batch[1] != IGNORE).sum())
                loss, norm = trainer.step(batch, lr)
                if not math.isfinite(loss+norm):
                    raise FloatingPointError((i, loss, norm))
                dt = time.monotonic()-tick
                train_s += dt
                durations.append(dt)
                row.update(train_nll=loss, grad_norm=norm, step_s=dt, slots=slots, lr=lr)
            if i == 1:
                if trainer.opt.state[trainer.master[0]]['step'].item() != 1:
                    raise RuntimeError('AdamW graph did not advance')
                row['stream'] = digest_train.hexdigest()
            if i % interval == 0 or i == steps:
                row.update(validation=evaluate(), memory=memory(), targets=total, stream=digest_train.hexdigest())
            if i and (i % 128 == 0 or i == steps):
                row.update(tokens_s=i*TOKENS/train_s, time_quantiles_ms=(np.percentile(durations,[50,95,99])*1e3).tolist())
            row.update(elapsed_s=time.monotonic()-clock, train_s=train_s)
            print(json.dumps(row, allow_nan=False), file=log)
            if i == 1 or 'validation' in row or 'tokens_s' in row:
                print(json.dumps(row), flush=True)
    if not all(int(s['step']) == steps for s in trainer.opt.state.values()):
        raise RuntimeError('Wrong AdamW step count')
    state = list(trainer.master) + [t for s in trainer.opt.state.values() for t in s.values()]
    for j in range(0, len(state), 128):
        if not torch.stack([t.isfinite().all() for t in state[j:j+128]]).all().item():
            raise FloatingPointError('Nonfinite master parameter or AdamW state')
    _atomic_torch_save(folder/'last.pt', dict(config=meta, step=steps, stream=row['stream'],
        model=model.state_dict(), master=[m.detach() for m in trainer.master], optimizer=trainer.opt.state_dict()))
    _atomic_json(folder/'result.json', dict(**row, finite=True, initial=meta['initial'], validation_id=meta['validation']))


def compare(output):
    a,b = [json.loads((output/arm/'result.json').read_text()) for arm in ARMS]
    for key in ('step','stream','targets','initial','validation_id'):
        if a[key] != b[key]:
            raise RuntimeError(f'Unmatched {key}')
    result = dict(recompute=a, gate_up_mxfp8=b, speedup=b['tokens_s']/a['tokens_s'],
                  bits_delta=b['validation']['bits']-a['validation']['bits'])
    _atomic_json(output/'comparison.json', result)
    print(json.dumps(result))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--corpus', type=Path, default=Path('training_data/byte150/fineweb.npy'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--arm', choices=(*ARMS, 'compare'), required=True)
    p.add_argument('--seed', type=int, default=841)
    p.add_argument('--lr', type=float, default=.0003)
    p.add_argument('--layers', type=int, default=24)
    p.add_argument('--val-batches', type=int, default=32)
    p.add_argument('--minutes', type=float, default=30.)
    args = p.parse_args()
    if args.arm == 'compare':
        compare(args.output)
    else:
        with torch.cuda.stream(torch.cuda.Stream()):
            train(args)
