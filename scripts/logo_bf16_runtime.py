"""Independent validation runtime. Never edits the author assets or FP32 run.

One frozen BF16 Base per GPU; rank-concatenated q/v mixtures; CPU pool;
last-token-only projection scoring. Packed summation changes BF16 rounding.
"""
import gc
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path('/workspace')
POOL = ROOT/'models/LoGo-loras-collection/Llama-3.1-8B-loras-flanv2'


def sync():
    torch.cuda.synchronize()


class PackedLinear(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.A = self.B = None
        self.reference = False
        self.scales = []

    def forward(self, x):
        y = self.base(x)
        if self.A is None:
            return y
        if self.reference:
            # PEFT-style separate branches and successive BF16 additions.
            for i, weight in enumerate(self.scales):
                a = self.A[i*16:(i+1)*16]
                b = self.B[:, i*16:(i+1)*16]
                y = y + F.linear(F.linear(x, a), b)*weight
            return y
        return y + F.linear(F.linear(x, self.A), self.B)


class Pool:
    def __init__(self):
        self.paths = sorted(POOL.glob('flanv2.*'))
        assert len(self.paths) == 260
        self.names = [p.name for p in self.paths]
        self.arrays = {}
        self.score_arrays = {}
        for index, path in enumerate(self.paths):
            config = json.loads((path/'adapter_config.json').read_text())
            assert config['r'] == config['lora_alpha'] == 16
            values = load_file(str(path/'adapter_model.safetensors'))
            assert len(values) == 128
            for key, value in values.items():
                if key not in self.arrays:
                    self.arrays[key] = torch.empty((260, *value.shape), dtype=torch.bfloat16)
                self.arrays[key][index].copy_(value)
                if 'layers.31.self_attn.q_proj.' in key:
                    if key not in self.score_arrays:
                        self.score_arrays[key] = torch.empty((260, *value.shape), dtype=torch.float32)
                    self.score_arrays[key][index].copy_(value)
            if (index+1) % 65 == 0:
                print('CPU BF16 POOL', index+1, '/260', flush=True)
        self.config = config
        order = json.loads((ROOT/'data/logo_indices/samples.json').read_text())['task_order']
        assert order == [name.removeprefix('flanv2.') for name in self.names]

    def tensors(self, indices, weights, fusion=False, fold=True):
        idx = torch.tensor(indices)
        w = torch.tensor(weights, dtype=torch.float32)
        result = {}
        for key, array in self.arrays.items():
            chosen = array[idx]
            if fusion:
                result[key] = (chosen.float()*w[:, None, None]).sum(0).bfloat16().contiguous()
            elif '.lora_A.' in key:
                result[key] = chosen.flatten(0, 1).contiguous()
            else:
                if fold:
                    chosen = (chosen.float()*w[:, None, None]).bfloat16()
                result[key] = chosen.permute(1, 0, 2).flatten(1).contiguous()
        return result

    def export(self, folder, indices, weights, fusion=False):
        folder.mkdir(parents=True, exist_ok=True)
        tensors = self.tensors(indices, weights, fusion)
        config = dict(self.config)
        rank = 16 if fusion else 16*len(indices)
        config.update(r=rank, lora_alpha=rank, lora_dropout=0.0,
                      base_model_name_or_path=str(ROOT/'models/Llama-3.1-8B'),
                      inference_mode=True)
        save_file(tensors, str(folder/'adapter_model.safetensors'))
        (folder/'adapter_config.json').write_text(json.dumps(config, indent=2)+'\n')
        return sum(v.numel()*v.element_size() for v in tensors.values())


class Runtime:
    def __init__(self):
        started = time.perf_counter()
        torch.set_num_threads(2)
        self.pool = Pool()
        self.model = AutoModelForCausalLM.from_pretrained(
            ROOT/'models/Llama-3.1-8B', torch_dtype=torch.bfloat16,
            local_files_only=True, attn_implementation='sdpa').cuda().eval().requires_grad_(False)
        self.tokenizer = AutoTokenizer.from_pretrained(ROOT/'models/Llama-3.1-8B', local_files_only=True)
        self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.layers = {}
        for index, block in enumerate(self.model.model.layers):
            for proj in ['q_proj', 'v_proj']:
                key = f'base_model.model.model.layers.{index}.self_attn.{proj}'
                wrapper = PackedLinear(getattr(block.self_attn, proj))
                setattr(block.self_attn, proj, wrapper)
                self.layers[key] = wrapper
        self.hidden = None
        def capture(module, args):
            self.hidden = args[0][:, -1, :].detach().clone()
        self.hook = self.model.model.layers[31].register_forward_pre_hook(capture)
        prefix = 'base_model.model.model.layers.31.self_attn.q_proj'
        # Keep original FP32 projection weights: BF16 entropy otherwise creates
        # ties among almost all260 candidates on many real prompts.
        self.score_A = self.pool.score_arrays[prefix+'.lora_A.weight'].cuda()
        self.score_B = self.pool.score_arrays[prefix+'.lora_B.weight'].cuda()
        self.active = []
        sync()
        self.load_seconds = time.perf_counter()-started

    def ids(self, text):
        return self.tokenizer(text, truncation=True, max_length=2048, return_tensors='pt').input_ids.cuda()

    @torch.inference_mode()
    def activate(self, indices, weights=None, fusion=False, reference=False):
        weights = weights if weights is not None else [1.0]*len(indices)
        tensors = self.pool.tensors(indices, weights, fusion, fold=not reference) if indices else {}
        for key, layer in self.layers.items():
            layer.A = layer.B = None
            if indices:
                layer.A = tensors[key+'.lora_A.weight'].cuda()
                layer.B = tensors[key+'.lora_B.weight'].cuda()
            layer.reference = reference
            layer.scales = weights
        self.active = list(indices)
        sync()

    @torch.inference_mode()
    def route(self, ids, signal):
        # Decode model only: no unused full-sequence vocabulary logits and no KV.
        self.model.model(input_ids=ids, use_cache=False, return_dict=True)
        hidden = self.hidden[0].float()
        # Match the author's raw last-block input, rather than normalized q input.
        low = torch.matmul(self.score_A, hidden)
        vectors = torch.bmm(self.score_B, low.unsqueeze(-1)).squeeze(-1)
        if signal == 'norm':
            scores = torch.norm(vectors, dim=-1)
        else:
            probs = torch.softmax(vectors, dim=-1)
            scores = 1/(-(probs*torch.log(probs+1e-8)).sum(-1)+1e-6)
        assert bool(torch.isfinite(scores).all())
        values, indices = torch.topk(scores, 20)
        weights = values/values.sum()
        sync()
        return indices.tolist(), weights.float().tolist(), scores.float().tolist()

    @torch.inference_mode()
    def generate(self, ids, seed, greedy=False, force_256=False):
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        kw = dict(max_new_tokens=256, pad_token_id=self.tokenizer.pad_token_id,
                  do_sample=not greedy, use_cache=True)
        if not greedy:
            kw.update(temperature=0.6, top_p=0.9, top_k=50)
        if force_256:
            kw['min_new_tokens'] = 256
        out = self.model.generate(input_ids=ids, **kw)[0, ids.shape[1]:]
        sync()
        return out.cpu().tolist()

    @torch.inference_mode()
    def logits(self, ids):
        return self.model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[:, -1].float()

    def memory(self):
        return dict(allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
                    reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
                    capacity_GiB=torch.cuda.get_device_properties(0).total_memory/2**30)

    def clear(self):
        self.hook.remove()
        del self.model, self.pool, self.score_A, self.score_B
        gc.collect()
        torch.cuda.empty_cache()
