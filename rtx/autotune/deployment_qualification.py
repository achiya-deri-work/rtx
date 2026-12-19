"""Conservative deployment-mode challenger qualification, independent of search."""
import math
import statistics


class DeploymentQualificationError(RuntimeError):
    """Failed incumbent validation, retaining evidence without promoting it."""

    def __init__(self, decision):
        self.decision = decision
        super().__init__('deployment incumbent did not pass qualification; no safe promotion: '
                         + repr(decision['failures']))


def qualify_pair(incumbent, challenger, evaluate, *, rounds=6, margin=.01, remeasure=None):
    """Alternate A/B order. A lower-tail paired speedup must clear the margin.

    The evaluator owns correctness, warmup, and the deployment execution mode.
    Both the paired lower quartile and aggregate-median gain must clear the
    margin. This consistency gate is a decision rule, not a confidence interval.
    Retry at most two whole pairs across the run, only for successful,
    finite measurements explicitly flagged as nonstationary. Repeating the
    same order preserves the AB/BA balance of the accepted comparisons.
    """
    if type(rounds) is not int or rounds < 4 or rounds % 2:
        raise ValueError('qualification rounds must be even and >=4')
    if not math.isfinite(margin) or not 0 <= margin < 1:
        raise ValueError('qualification margin must be in [0,1)')
    samples={'incumbent':[], 'challenger':[]}
    failures=[]
    retries=[]
    for i in range(rounds):
        order=('incumbent','challenger') if i%2==0 else ('challenger','incumbent')
        run = evaluate
        while True:
            pair={}
            unstable={}
            errors=[]
            for name in order:
                outcome=run(incumbent if name=='incumbent' else challenger)
                value=outcome.median_ms
                if (outcome.status!='ok' or value is None or not math.isfinite(value) or value<=0
                        or any(not math.isfinite(t) or t<=0 for t in getattr(outcome,'timings_ms',()))):
                    errors.append(dict(round=i,candidate=name,status=outcome.status,error=outcome.error))
                else:
                    pair[name]=value
                    collection = getattr(outcome, 'metadata', {}).get('sampling', {}).get('collection', {})
                    if collection.get('stationary') is False:
                        unstable[name]=collection
            if unstable and not errors and len(retries)<2:
                retries.append(dict(round=i,samples_ms=pair,nonstationary=unstable))
                run = remeasure or evaluate
                continue
            failures.extend(errors)
            for name,collection in unstable.items():
                failures.append(dict(round=i,candidate=name,status='timing_ineligible',
                                     error='nonstationary deployment timing',
                                     median_ms=pair.pop(name),collection=collection))
            for name,value in pair.items():
                samples[name].append(value)
            break
    if len(samples['incumbent']) != rounds:
        raise DeploymentQualificationError(dict(promoted=False, rounds=rounds,
            margin=margin, samples_ms=samples, failures=failures, retries=retries,
            reason='unqualified_incumbent'))
    speedups=[]
    promote=False
    aggregate_speedup=None
    if len(samples['challenger'])==rounds:
        speedups=[a/b-1 for a,b in zip(samples['incumbent'],samples['challenger'])]
        aggregate_speedup=statistics.median(samples['incumbent'])/statistics.median(samples['challenger'])-1
        promote=sorted(speedups)[rounds//4] > margin and aggregate_speedup > margin
    return (challenger if promote else incumbent), dict(
        promoted=promote, rounds=rounds,margin=margin,samples_ms=samples,
        paired_speedups=speedups,failures=failures,retries=retries,
        timing_fallback=any(f['status']=='timing_ineligible' for f in failures),
        decision_rule='paired_lower_quartile_and_aggregate_median_speedup',
        decision_revision=2,aggregate_speedup=aggregate_speedup,
        median_ms=statistics.median(samples['challenger' if promote else 'incumbent']))
