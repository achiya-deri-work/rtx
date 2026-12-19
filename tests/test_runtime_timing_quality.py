import unittest
from unittest.mock import Mock, patch
from rtx.autotune.measurement import runtime_timing_metadata
from rtx.autotune.confirmation import confirm_finalists
from rtx.autotune.outcomes import TrialOutcome


class RuntimeTimingQualityTests(unittest.TestCase):
    def test_graph_retry_replaces_whole_series_and_preserves_units(self):
        from rtx.autotune.measurement import measure_graph_batches
        rejected = [3., 3., 5.]
        def batch(call, **kw):
            self.assertTrue(kw['queued'])
            self.assertEqual(kw['calls_per_sample'], 2)
            return (rejected if kw['min_batch_ms'] == 2 else [3.] * 3,
                    dict(actual_calls_per_sample=6, min_batch_ms=kw['min_batch_ms']))
        with patch('rtx.autotune.measurement.measure_cuda_batches', side_effect=batch):
            values, meta = measure_graph_batches(Mock(), samples=3, calls_per_sample=5,
                                                 device=None, steps_per_replay=3)
        self.assertEqual(values, [1.] * 3)
        self.assertEqual(meta['actual_calls_per_sample'], 18)
        self.assertEqual(meta['requested_calls_per_sample'], 5)
        self.assertEqual(meta['min_batch_ms'], 8.)
        self.assertEqual(meta['rejected_batches'][0]['timings_ms'], [1., 1., 5/3])
        self.assertTrue(meta['sampling']['collection']['stationary'])

    def test_persistent_noise_stays_ineligible_after_bounded_retries(self):
        from rtx.autotune.measurement import measure_graph_batches
        for series, attempts in (([1.,1.,2.],3), ([1.,1.],1), ([1.,0.,1.],1)):
            with patch('rtx.autotune.measurement.measure_cuda_batches',
                       return_value=(series,dict(actual_calls_per_sample=3))) as batch:
                _, meta = measure_graph_batches(Mock(), samples=len(series), calls_per_sample=3, device=None)
            self.assertEqual(batch.call_count, attempts)
            self.assertFalse(meta['sampling']['collection']['stationary'])
            self.assertEqual(len(meta['rejected_batches']), attempts-1)

    def test_batch_calibration_records_actual_work_and_excludes_pilots(self):
        from contextlib import nullcontext
        from rtx.autotune.measurement import measure_cuda_batches
        work=[0]
        class Event:
            def __init__(self, **kwargs): pass
            def record(self): self.position=work[0]
            def synchronize(self): pass
            def elapsed_time(self, other): return (other.position-self.position)*.01
        def call(): work[0]+=1
        with patch('torch.cuda.Event',Event), patch('torch.cuda.device',lambda _:nullcontext()):
            values,metadata=measure_cuda_batches(call,samples=3,calls_per_sample=2)
        self.assertEqual(metadata['requested_calls_per_sample'],2)
        self.assertEqual(metadata['actual_calls_per_sample'],200)
        self.assertEqual(values,[.01]*3)
        self.assertEqual(work[0],2+200+3*200)

    def test_matches_existing_limits_and_preserves_raw_samples(self):
        for values,expected in (([1.,1.,1.],True),([1.,1.,1.4],False),
                                ([1.],False),([],False),([1.,float('nan'),1.],False)):
            result=runtime_timing_metadata(values)
            self.assertIs(result['sampling']['collection']['stationary'],expected)
            self.assertEqual(result['sampling']['actual_samples'],len(values))

    def test_runtime_unstable_fast_candidate_is_not_confirmed(self):
        def evaluate(config):
            values=[.5,.5,.9] if config=='unstable' else [1.,1.,1.]
            return TrialOutcome('ok',median_ms=values[0],timings_ms=values,
                                metadata=runtime_timing_metadata(values))
        result=confirm_finalists(evaluate,{'unstable':'unstable','stable':'stable'},rounds=2)
        self.assertEqual(result['winner'],'stable')
        self.assertEqual(result['timing_unreliable'],['unstable'])
        self.assertEqual(result['invalid'],[])


if __name__=='__main__':unittest.main()
