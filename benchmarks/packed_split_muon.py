"""Isolated 1B experiment. Split only routed hidden axes, including the eager first update."""

from dataclasses import replace
from types import MethodType

import torch

from rtx.optim._muon_schedule import advance


def split_advance(self, clip, rates):
    # Eager warmup cannot record the stream dependencies of a captured schedule.
    plan = self.schedule
    if not torch.cuda.is_current_stream_capturing():
        plan = replace(plan, chunk=0)
    advance(self, clip, rates, plan, self.worker, split_hidden=True)


def enable(opt):
    group = opt._delayed
    cfg = opt.param_groups[0]
    if (
        not group
        or not group.muon
        or len(group.writers) != 24
        or group.schedule is None
        or cfg["ns_steps"] != 5
        or cfg["adjust_lr_fn"] != "match_rms_adamw"
    ):
        raise ValueError("Expected twelve matched routed banks and RMS-matched five-step Muon")
    for i, (p, w) in enumerate(group.writers):
        if p.shape != ((100, 1024, 256) if i % 2 else (100, 512, 1024)):
            raise ValueError("Unexpected routed bank geometry")
    group.advance = MethodType(split_advance, group)
