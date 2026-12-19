from types import SimpleNamespace

import pytest

from rtx.autotune.deployment_qualification import DeploymentQualificationError, qualify_pair


def outcome(value=1., status='ok'):
    return SimpleNamespace(median_ms=value, status=status, error=None)


@pytest.mark.parametrize('candidate,expected', [(0.8,'new'), (1.,'old'), (1.2,'old'), (.995,'old')])
def test_alternating_qualification(candidate, expected):
    order=[]
    def evaluate(config):
        order.append(config)
        return outcome(1. if config=='old' else candidate)
    winner, decision=qualify_pair('old','new',evaluate)
    assert winner==expected
    assert order==['old','new','new','old']*3
    assert decision['promoted']==(expected=='new')


def test_challenger_failure_preserves_incumbent():
    winner, decision=qualify_pair('old','new',lambda c: outcome(.1,'compile_error') if c=='new' else outcome())
    assert winner=='old'
    assert len(decision['failures'])==6


def test_unverified_incumbent_cannot_be_returned():
    with pytest.raises(DeploymentQualificationError,match='incumbent') as failure:
        qualify_pair('old','new',lambda c: outcome(float('nan')) if c=='old' else outcome())
    assert not failure.value.decision['promoted']
    assert len(failure.value.decision['failures']) == 6
    assert failure.value.decision['samples_ms']['incumbent'] == []


def test_order_sensitive_gain_is_not_promoted():
    values=iter([.8,1.2,.8,1.2,.8,1.2])
    winner,_=qualify_pair('old','new',lambda c: outcome(next(values)) if c=='new' else outcome())
    assert winner=='old'


def test_paired_gain_with_worse_aggregate_median_is_not_promoted():
    # Five favorable pairs cannot hide contradictory aggregate ordering.
    values={'old':iter([.4725,.5746,.5757,.5012,.4879,.5839]),
            'new':iter([.5633,.5650,.5644,.4663,.4800,.5463])}
    winner,decision=qualify_pair('old','new',lambda c:outcome(next(values[c])))
    assert sorted(decision['paired_speedups'])[1]>.01
    assert decision['aggregate_speedup']<0
    assert winner=='old' and not decision['promoted']
    assert decision['decision_revision']==2


@pytest.mark.parametrize('rounds',[1,2,3,5,6.0,True])
def test_bad_rounds(rounds):
    with pytest.raises(ValueError):
        qualify_pair('old','new',lambda c:outcome(),rounds=rounds)


@pytest.mark.parametrize('margin',[-1,1,float('nan'),float('inf')])
def test_bad_margin(margin):
    with pytest.raises(ValueError):
        qualify_pair('old','new',lambda c:outcome(),margin=margin)


def test_fixed_candidate_bypasses_cache_and_cuda():
    import json
    from rtx._mlp_autotune import _select
    from rtx.mlp import DEFAULT_MLP_CONFIG
    tensor=SimpleNamespace(shape=(32,256),device='cpu')
    spec=json.dumps({'mode':'fixed','initial':DEFAULT_MLP_CONFIG.to_dict()})
    assert json.loads(_select(tensor,tensor,tensor,'silu',spec,True))==DEFAULT_MLP_CONFIG.to_dict()


def noisy(value):
    from rtx.autotune.outcomes import TrialOutcome
    return TrialOutcome('ok', value, metadata={'sampling': {'collection': {'stationary': False}}})


@pytest.mark.parametrize('unstable', ['old', 'new'])
def test_retry_whole_pair_preserves_order_and_discards_both_timings(unstable):
    order = []
    def evaluate(config):
        order.append(config)
        if len(order) in (3, 4):
            return noisy(99.) if config == unstable else outcome(42.)
        return outcome(1. if config == 'old' else .38)
    winner, decision = qualify_pair('old', 'new', evaluate)
    assert order == ['old','new','new','old','new','old'] + ['old','new','new','old']*2
    assert winner == 'new' and not decision['failures'] and not decision['timing_fallback']
    assert decision['samples_ms'] == {'incumbent':[1.]*6, 'challenger':[.38]*6}
    assert len(decision['retries']) == 1
    assert sorted(decision['retries'][0]['samples_ms'].values()) == [42., 99.]


def test_retry_budget_is_global_and_noisy_challenger_cannot_persist(tmp_path):
    from rtx.autotune.winners import RuntimeWinnerKey, save_runtime_winner, load_runtime_winner
    from rtx.kernels.mxfp8 import MXFP8Problem
    winner, decision = qualify_pair('old','new',lambda c: noisy(.1) if c=='new' else outcome())
    assert winner == 'old' and decision['timing_fallback']
    assert len(decision['retries']) == 2 and len(decision['failures']) == 6
    key = RuntimeWinnerKey('mxfp8_recompute_mlp', MXFP8Problem(128,128,128),'hot','test',1)
    assert save_runtime_winner(key,{},config_id='x',root=tmp_path,tuning_evidence=decision) is None
    for error in ('nonstationary deployment timing', 'compile error'):
        metadata = {'deployment_decision':{'deployment_qualification':{'failures':[dict(error=error)]}}}
        save_runtime_winner(key,{},config_id='x',root=tmp_path,metadata=metadata)
        assert load_runtime_winner(key,dict,root=tmp_path) == (None if error.startswith('nonstationary') else {})


def test_persistent_noise_on_incumbent_fails_closed():
    with pytest.raises(DeploymentQualificationError) as error:
        qualify_pair('old','new',lambda c: noisy(.1) if c=='old' else outcome())
    assert len(error.value.decision['retries']) == 2
    assert not error.value.decision['samples_ms']['incumbent']


def test_noise_cannot_hide_numerical_failure():
    with pytest.raises(DeploymentQualificationError) as error:
        qualify_pair('old','new',lambda c: noisy(.1) if c=='old' else outcome(.1,'incorrect'))
    assert not error.value.decision['retries']
    assert any(f['status']=='incorrect' for f in error.value.decision['failures'])
