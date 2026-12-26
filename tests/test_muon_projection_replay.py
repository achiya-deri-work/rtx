"""Guarantees required before interpreting timings of complete Muon steps."""

from copy import deepcopy

import pytest
import torch

from benchmarks.muon_projection_replay import Replay, validate


def _record():
    return {
        "params": 16,
        "seed": 711,
        "strategy": "base",
        "optim_recipe": {"lr": 0.0003},
        "board_hash": "a",
        "state_hash": "b",
        "rng_hash": "c",
        "init_hash": "d",
        "tokens_hash": "e",
        "records": [
            {"step": 0, "common": {"loss": 1.5}},
            {
                "step": 100,
                "train_loss": 1.0,
                "clipped": 1,
                "grad_norm_mean": 0.8,
                "native": {"loss": 0.9},
                "tokens_per_second": 1,
                "peak_allocated": 100,
            },
        ],
    }


def test_equal_trajectory_allows_different_timing_and_memory():
    a = _record()
    b = deepcopy(a)
    b["records"][-1].update(tokens_per_second=2, peak_allocated=90)
    validate(a, b)


@pytest.mark.parametrize(
    "key",
    ["strategy", "board_hash", "state_hash", "rng_hash", "tokens_hash", "optim_recipe"],
)
def test_require_matching_state(key):
    a, b = _record(), _record()
    b[key] = "changed"
    with pytest.raises(ValueError):
        validate(a, b)


@pytest.mark.parametrize("key", ["train_loss", "grad_norm_mean", "clipped", "native"])
def test_compare_every_trajectory_metric(key):
    a, b = _record(), _record()
    b["records"][-1].pop(key)
    with pytest.raises(ValueError, match="trajectory"):
        validate(a, b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay")
def test_fresh_metrics_input_and_rng():
    with (
        torch.random.fork_rng(devices=[torch.cuda.current_device()]),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        sample = torch.ones(4, device="cuda")
        state = torch.zeros_like(sample)

        def step(x):
            state.add_(x)
            return state.sum(), torch.rand_like(x)

        initial = torch.cuda.get_rng_state()
        sequence = [sample * i for i in range(1, 8)]
        reference = [step(x) for x in sequence]
        end = torch.cuda.get_rng_state()
        state.zero_()
        torch.cuda.set_rng_state(initial)
        runner = Replay(step, sample, warmup=2)
        observed = [runner(x) for x in sequence]
        assert runner.count == len(sequence)
        assert runner.graph is not None
        assert torch.equal(end, torch.cuda.get_rng_state())
        torch.testing.assert_close(reference, observed, rtol=0, atol=0)
        with pytest.raises(ValueError):
            runner(sample[:1])
        with torch.cuda.stream(torch.cuda.Stream()), pytest.raises(ValueError):
            runner(sample)
