"""Check that bucketing changes only trailing empty sequences in the MoE training study."""
import numpy as np
import pytest
import torch

from benchmarks.train_byte_attention import SEP, examples
from benchmarks.train_moe_convergence import bucket


@pytest.mark.parametrize('count,expected', [(1,8),(8,8),(9,16),(16,16),(17,32),(32,32),(33,64),(64,64)])
def test_moe_bucket_preserves_training_batch(count, expected):
    text = np.tile([3,5,8,13,21,34,55,SEP], count)
    batch = examples(text, 4096, mlm=True, seed=21, rate=.5)
    result = bucket(batch)
    assert len(result[-1]) == expected+1
    assert all(x is y for x,y in zip(result[:-1], batch[:-1]))
    assert torch.equal(result[-1], batch[-1][:expected+1])
    assert torch.all(batch[-1][expected:] == len(text))


def test_moe_bucket_preserves_internal_empties():
    cu = torch.tensor([0,1,2,3,4,5,6,7,7,8]+[8]*55, dtype=torch.int32)
    *_, out = bucket((torch.arange(8), cu))
    assert len(out) == 17
    assert out[:10].tolist() == cu[:10].tolist()


def test_final_report_requires_identical_streams(tmp_path):
    import json
    from benchmarks.train_moe_convergence import ARMS, compare

    base = dict(step=1000, targets=99, stream='a', initial='init', validation_id='val',
                validation=dict(bits=2.), tokens_s=100.)
    for arm in ARMS:
        (tmp_path/arm).mkdir()
        (tmp_path/arm/'result.json').write_text(json.dumps(base))
    second = tmp_path/ARMS[1]/'result.json'
    second.write_text(json.dumps(dict(base, stream='b')))
    with pytest.raises(RuntimeError, match='stream'):
        compare(tmp_path)
    assert not (tmp_path/'comparison.json').exists()
    second.write_text(json.dumps(dict(base, tokens_s=105., validation=dict(bits=2.025))))
    compare(tmp_path)
    result = json.loads((tmp_path/'comparison.json').read_text())
    assert result['speedup'] == pytest.approx(1.05)
    assert result['bits_delta'] == pytest.approx(.025)
