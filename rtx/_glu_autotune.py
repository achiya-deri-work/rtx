"""Deferred GLU selection using shared evidence, locking and winner storage."""
from concurrent.futures import ThreadPoolExecutor
from threading import RLock
from dataclasses import asdict, dataclass
import json
from pathlib import Path

from .autotune.effort import AutotunePolicy
from .runtime import BoundedCache


SELECTIONS = BoundedCache(64)
_LOCK = RLock()


@dataclass(frozen=True)
class DeferredGLUConfig:
    key: str


def deferred_config(config, mode, policy, cache_dir):
    from .glu import _config_key
    if mode not in ('off','cache','balanced'):
        raise ValueError('GLU autotune must be off, cache, or balanced')
    if policy is not None and not isinstance(policy,AutotunePolicy):
        raise TypeError('tuning_policy must be AutotunePolicy')
    if mode=='off':return None
    policy=policy or AutotunePolicy.preset('balanced')
    return DeferredGLUConfig(json.dumps(dict(_glu_autotune=1,initial=json.loads(_config_key(config)),
        mode=mode,policy=asdict(policy),cache_dir=None if cache_dir is None else str(Path(cache_dir).expanduser()),
        _glu_frontend_revision=4),sort_keys=True))


def training_keys(x, weight, activation, fmt, key, state):
    import torch
    from .glu import _config_key
    from .fp8_bwd import _intern_bwd_config
    identity = (x.device.index, tuple(x.shape), tuple(weight.shape), activation, fmt, key, state)
    with _LOCK, torch.cuda.device(x.device):
        found = SELECTIONS.get(identity)
        if found is None:
            config = resolve(x, weight, activation, fmt, json.loads(key), state=state)
            found = _config_key(config.forward), _intern_bwd_config(config.backward)
            SELECTIONS[identity] = found
        return found


def resolve(x,weight,activation,output_format,spec,*,state=None):
    import torch
    from .configs.glu import glu_config_from_dict,prequant_glu_config_from_dict,glu_rejection
    from .kernels.mxfp8 import MXFP8Problem,fwd_config_to_dict
    from .autotune.glu import GLU_KERNEL_REVISION,tune_mxfp8_glu
    from .autotune.legacy import default_cache_dir
    from .autotune.core import stable_id
    from .autotune.winners import runtime_winner_key,load_runtime_winner,save_runtime_winner,runtime_tuning_lock
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError('warm GLU first-hit selection before CUDA graph capture')
    values=dict(spec['policy']);values['predictor_heads']=tuple(values['predictor_heads'])
    policy=AutotunePolicy(**values).for_pass(state is not None)
    backend='prequant' if spec['initial'].get('backend')=='prequant' else 'cta'
    decode=prequant_glu_config_from_dict if backend=='prequant' else glu_config_from_dict
    initial=decode(spec['initial'])
    root=default_cache_dir() if spec['cache_dir'] is None else Path(spec['cache_dir'])
    problem=MXFP8Problem(x.shape[0],weight.shape[0],x.shape[1])
    family = 'mxfp8_glu_prequant' if backend=='prequant' else 'mxfp8_glu'
    variant = dict(activation=activation,output_format=output_format,initial=spec['initial'])
    fallback = initial
    if state is not None:
        from .configs.glu import GLUTrainingConfig
        from .autotune.glu_training import _choices
        from .autotune._compiled_training import source_identity
        variant.update(backward_state=state, source=source_identity())
        shape = (problem.m, problem.n, problem.k)
        choices = _choices(problem)
        fallback = GLUTrainingConfig(initial, choices[0], shape)
        decode = GLUTrainingConfig.from_dict
    key=runtime_winner_key(family+('_train' if state else '_fwd'),
        problem,device=x.device,kernel_revision=GLU_KERNEL_REVISION,variant=stable_id(variant))
    def rejection(c):
        if state is not None:
            if c.shape != shape or c.backward not in choices or type(c.forward) is not type(initial):
                return "incompatible GLU training config"
            c = c.forward
        return c.rejection(problem,output_format) if backend=='prequant' else glu_rejection(problem,c,output_format)
    def cached():
        return load_runtime_winner(key,decode,root=root,rejection=rejection,backward=state is not None,
            tuning_policy=policy if spec['mode']=='balanced' else None)
    found=cached()
    if found is not None:return found
    if spec['mode']=='cache':return fallback
    with runtime_tuning_lock(key,root=root):
        found=cached()
        if found is not None:return found
        def tune():
            with torch.cuda.device(x.device), torch.cuda.stream(stream):
                from .autotune.runtime import run_runtime_tuner
                return run_runtime_tuner(tune_mxfp8_glu,x,weight,activation=activation,output_format=output_format,backend=backend,
                    output_dir=root/'glu_effort',tuning_policy=policy,progress=None,initial=initial,
                    backward_state=state)
        stream = torch.cuda.current_stream(x.device)
        if state is None:
            result = tune()
            data = fwd_config_to_dict(result.config)
        else:
            # Compile the complete static candidate outside the custom op's
            # no-grad dispatch context and restore the caller's CUDA stream.
            with ThreadPoolExecutor(max_workers=1) as pool:
                result = pool.submit(tune).result()
            data = asdict(result.config)
        save_runtime_winner(key,data,config_id=stable_id(data),
            root=root,median_ms=result.median_ms,tuning_evidence=result.tuning_evidence)
        return result.config
