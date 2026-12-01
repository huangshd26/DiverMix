"""193-only CPU pool with BF16 generation and untouched FP32 router weights."""
import hashlib
import json
from pathlib import Path
import torch
from safetensors.torch import load_file
import logo_bf16_runtime as original

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/logo193_12family_bbh8'


class Pool193(original.Pool):
    def __init__(self):
        manifest=json.loads((OUT/'pool.json').read_text())
        self.paths=[ROOT/'models/LoGo-loras-collection/Llama-3.1-8B-loras-flanv2'/e['asset_id'] for e in manifest['experts']]
        self.names=[p.name for p in self.paths]
        assert len(self.paths)==193
        self.arrays={};self.score_arrays={}
        for index,(path,entry) in enumerate(zip(self.paths,manifest['experts'])):
            for filename,field in [('adapter_config.json','config_sha256'),('adapter_model.safetensors','asset_sha256')]:
                assert hashlib.sha256((path/filename).read_bytes()).hexdigest()==entry[field]
            config=json.loads((path/'adapter_config.json').read_text())
            assert config['r']==config['lora_alpha']==16 and set(config['target_modules'])=={'q_proj','v_proj'}
            values=load_file(str(path/'adapter_model.safetensors'));assert len(values)==128
            for key,value in values.items():
                assert value.dtype==torch.float32
                if key not in self.arrays:self.arrays[key]=torch.empty((193,*value.shape),dtype=torch.bfloat16)
                self.arrays[key][index].copy_(value)
                if 'layers.31.self_attn.q_proj.' in key:
                    if key not in self.score_arrays:self.score_arrays[key]=torch.empty((193,*value.shape),dtype=torch.float32)
                    self.score_arrays[key][index].copy_(value)
                    assert torch.equal(self.score_arrays[key][index],value)
            if (index+1)%40==0:print('Loaded193 pool',index+1,flush=True)
        self.config=config


class Runtime193(original.Runtime):
    def __init__(self):
        # Dependency injection is confined to this new process; no old source edited.
        original.Pool=Pool193
        super().__init__()
        assert self.score_A.dtype==self.score_B.dtype==torch.float32
        assert self.score_A.shape[0]==self.score_B.shape[0]==193
        assert all(p.dtype==torch.bfloat16 for p in self.model.parameters())

    def check_activation(self,indices,weights):
        assert self.active==indices
        assert len(indices)==len(weights) and len(set(indices))==len(indices)
        assert all(0<=i<193 for i in indices)
        for layer in self.layers.values():
            if not indices:assert layer.A is None and layer.B is None
            else:
                assert layer.A.dtype==layer.B.dtype==torch.bfloat16
                assert layer.A.shape[0]==layer.B.shape[1]==16*len(indices)
                assert layer.scales==weights
