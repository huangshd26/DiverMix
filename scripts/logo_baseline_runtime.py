"""BF16 generator for frozen-protocol Base and uniform-mixture Retriever."""
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from logo_bf16_runtime import ROOT, PackedLinear, Pool, sync


class Runtime:
    def __init__(self, method):
        assert method in ['base', 'loraretriever']
        self.method = method
        started = time.perf_counter()
        torch.set_num_threads(2)
        self.pool = Pool() if method == 'loraretriever' else None
        self.model = AutoModelForCausalLM.from_pretrained(
            ROOT/'models/Llama-3.1-8B', torch_dtype=torch.bfloat16,
            local_files_only=True, attn_implementation='sdpa').cuda().eval().requires_grad_(False)
        self.tokenizer = AutoTokenizer.from_pretrained(ROOT/'models/Llama-3.1-8B', local_files_only=True)
        self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.layers = {}
        if self.pool is not None:
            for i, block in enumerate(self.model.model.layers):
                for proj in ['q_proj', 'v_proj']:
                    key = f'base_model.model.model.layers.{i}.self_attn.{proj}'
                    wrapper = PackedLinear(getattr(block.self_attn, proj))
                    setattr(block.self_attn, proj, wrapper)
                    self.layers[key] = wrapper
        self.active = []
        sync()
        self.load_seconds = time.perf_counter()-started

    def ids(self, text):
        return self.tokenizer(text, truncation=True, max_length=2048, return_tensors='pt').input_ids.cuda()

    @torch.inference_mode()
    def activate(self, indices, weights=None):
        if self.method == 'base':
            assert not indices
        weights = weights if weights is not None else [1/len(indices)]*len(indices) if indices else []
        arrays = self.pool.tensors(indices, weights) if indices else {}
        for key, layer in self.layers.items():
            layer.A = layer.B = None
            if indices:
                layer.A = arrays[key+'.lora_A.weight'].cuda()
                layer.B = arrays[key+'.lora_B.weight'].cuda()
        self.active = list(indices)
        sync()

    def memory(self):
        return dict(allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
                    reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
                    capacity_GiB=torch.cuda.get_device_properties(0).total_memory/2**30)
