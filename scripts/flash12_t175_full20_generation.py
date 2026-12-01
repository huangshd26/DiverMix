"""Frozen generation stages with explicit collection of hook cycles between models."""
import gc
from flash12_t175_full20 import *


def main():
    import torch
    assert os.environ['JEV_PHYSICAL_GPU']=='0'
    verify()
    assert read(OUT/'choice_audit.json')['passed'] and read(OUT/'routing_audit.json')['passed']
    amendment=read(OUT/'generation_lifetime_amendment.json')
    assert file_sha(Path(__file__))==amendment['generation_wrapper_sha256']
    e=bound_engine()
    for stage, marker in [('adapt','adaptation_passed.json'),('preflight','preflight/passed.json'),('run',METHOD+'/done.json')]:
        if not (OUT/marker).exists():
            atomic(OUT/'gpu_chain_status.json',dict(stage=stage,physical_gpu=0,updated_unix=time.time()))
            getattr(e,stage)()
        # Runtime's capture hook references itself. Collect it before another full Base model loads.
        gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
        allocated=torch.cuda.memory_allocated()
        assert allocated<(64<<20),('Old generation runtime still live',stage,allocated)
        atomic(OUT/('lifetime_'+stage+'.json'),dict(passed=True,stage=stage,allocated_bytes_after_collection=allocated,
               numerical_operations_unchanged=True,physical_gpu=0))
    atomic(OUT/'gpu_chain_status.json',dict(stage='complete',physical_gpu=0,updated_unix=time.time()))


if __name__=='__main__':main()
