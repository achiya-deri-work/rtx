"""Private fixed-budget temporal Muon study for the eight-layer encoder."""

import math
import random

import torch

from benchmarks.sparse_muon import FullTrainer


def coefficients(lrs, order):
    """A negative sign denotes descent. Include only subsequent weight decay."""
    if len(lrs) != 4 or sorted(order) != list(range(4)):
        raise ValueError("Expected one visit to each group per four steps")
    result = [0.0] * 4
    scale = -4 * 0.2 * math.sqrt(768)
    for phase, group in enumerate(order):
        result[group] = (
            scale * lrs[phase] * math.prod(1 - 0.1 * lr for lr in lrs[phase + 1 :])
        )
    return result


class DelayedTrainer(FullTrainer):
    """Two whole layers per phase. The sampled tail stays private until phase four."""

    def __init__(self, model, *, iterations, seed):
        super().__init__(model, symmetry=True, momentum_chunk=12, iterations=iterations)
        if len(self.large) != 16 or iterations not in (3, 4):
            raise ValueError("Expected eight gate/up and down banks and a short prefix")
        self.rates = self.lr.new_tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.pending = [torch.zeros_like(w) for _, w, _ in self.large]
        self.seed = seed
        self.generator = random.Random(seed)
        self.block = []
        self.order = []
        self.updates = {}
        self.group = 0
        self.settle = False

    def feedback(self, i):
        # Group layers 1 and 5, 2 and 6, etc. No physical row permutation.
        group = (i // 2) % 4
        sample = group == self.group
        if sample or self.settle:
            return group, sample, self.settle, self.pending[i]
        return None

    @torch.no_grad()
    def prepare_update(self):
        # Capture a distinct DAG for each budget and settlement choice.
        # The normal warmup uses zero LR and reset_optimizer clears history.
        self.group, self.settle = 0, False
        super().prepare_update()
        self.updates[0, False] = self.update_graph, self.norm
        for settle in (False, True):
            for group in range(4):
                if (group, settle) == (0, False):
                    continue
                self.group, self.settle = group, settle
                self.update()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    norm = self.update()
                self.updates[group, settle] = graph, norm

    @torch.no_grad()
    def reset_optimizer(self):
        super().reset_optimizer()
        self.generator.seed(self.seed)
        self.block.clear()
        self.order.clear()
        # Every pending value read at settlement is overwritten in this block.

    def optimizer_step(self, lr):
        if not self.block:
            self.order = self.generator.sample(range(4), 4)
        group = self.order[len(self.block)]
        self.block.append(lr)
        settle = len(self.block) == 4
        if settle:
            for k, value in enumerate(coefficients(self.block, self.order)):
                self.rates[k + 2].fill_(value)
            self.block.clear()
        self.update_graph, self.norm = self.updates[group, settle]
        super().optimizer_step(lr)

    def expert_state_dict(self):
        if self.block:
            raise RuntimeError("Checkpoint after complete blocks only")
        return dict(super().expert_state_dict(), sampler=self.generator.getstate())
