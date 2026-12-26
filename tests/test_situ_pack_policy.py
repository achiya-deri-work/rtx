"""Compare the complete E128 benchmark update with the Torch Muon control."""

import pytest
import torch
from test_situ_eden import gpu

from benchmarks.compare_situ_pack_policy import CuTeUpdate, pub


@gpu
@pytest.mark.parametrize("publish", [False, True])
@torch.no_grad()
def test_cute_update(publish):
    with torch.cuda.stream(torch.cuda.Stream()):
        params = pub.inputs((8, 128, 4, 768, 128))[0][1:3]
        control = pub.Update(params, "muon", publish)
        trial = CuTeUpdate([p.clone() for p in params], "cute", publish)
        for scale in (0.01, 1e-6, 0.003):
            grads = [torch.empty_like(p).normal_(std=scale) for p in params]
            grads[0][0].zero_()
            assert torch.equal(control(grads), trial(grads))
            for a, b in zip(
                (*control.params, *control.state, *control.banks),
                (*trial.params, *trial.state, *trial.banks),
                strict=True,
            ):
                assert torch.equal(a, b)
