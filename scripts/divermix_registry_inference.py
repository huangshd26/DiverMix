"""Request entry point for versioned pools, using the frozen DiverMix routing rules."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import Lock
from weakref import WeakKeyDictionary, WeakValueDictionary

from jev_semantic_router import choice_question, digest
from run_jev_frozen_full20_v3 import choose_and_weight


def _generation_factor(adapter, key):
    import torch
    # Isolate writable Torch storage from the immutable snapshot. Older Torch
    # versions support int16 storage for BF16 but not NumPy's uint16 dtype.
    bits = adapter.generation_bits[key].view("int16").copy()
    return torch.from_numpy(bits).view(torch.bfloat16)


@dataclass(frozen=True)
class Route:
    pool_version: str
    expert_ids: tuple
    indices: tuple
    weights: tuple


def jev_backend_factory(client, cache_dir, protocol, budget, *,
                        actual_model="typesafe/jev-1.14-20261014", **options):
    """Scope the Jev transport to protocol, pool and request, including its disk writes."""
    from jev_semantic_backend import JevBackend

    # ContextBudget maintains a mutable token-count memo shared across pool versions.
    budget_lock = Lock()

    class SharedBudget:
        long_context = budget.long_context

        def fits(self, state, questions):
            with budget_lock:
                return budget.fits(state, questions)

        def measure(self, state, questions):
            with budget_lock:
                return budget.measure(state, questions)

    shared_budget = SharedBudget()
    cache_locks = WeakValueDictionary()
    cache_lock = Lock()

    class PoolChoice:
        def __init__(self, version):
            self.namespace = dict(protocol=protocol, pool_version=version, model=actual_model)
            self.directory = Path(cache_dir) / digest(self.namespace)

        def fits(self, state, questions):
            return shared_budget.fits(state, questions)

        def ask(self, state, questions, phase):
            # Different requests may run Choice concurrently. Only writers of the
            # same on-disk record must serialize JevBackend's temp-file updates.
            directory = self.directory / digest(state)
            with cache_lock:
                record_lock = cache_locks.setdefault(directory, Lock())
            with record_lock:
                backend = JevBackend(client, directory, self.namespace, shared_budget, **options)
                backend.actual_model = actual_model
                return backend.ask(state, questions, phase)

    return PoolChoice


def _version_router(pool, backend):
    # Capture the inputs, not the snapshot object used as a weak cache key.
    version, kernel, ids = pool.pool_version, pool.kernel, pool.expert_ids
    questions = choice_question(pool.cards)

    @lru_cache(maxsize=256)
    def route(request):
        state = {"request": request}
        if not backend.fits(state, questions):
            raise ValueError("Full active pool exceeds Choice context budget")
        probabilities = backend.ask(state, questions, "choice_whole_pool")["order"]["probabilities"]
        mixture = choose_and_weight(probabilities, kernel, ids)
        return Route(version, tuple(mixture["expert_ids"]), tuple(mixture["indices"]),
                     tuple(mixture["weights"]))
    return route


class RegistryInference:
    """One pipeline per Choice protocol. A generator can be shared by multiple pipelines."""
    def __init__(self, registry, backend_factory, generator=None):
        self.registry = registry
        self.backend_factory = backend_factory
        self.generator = generator
        self._routers = WeakKeyDictionary()
        self._lock = Lock()

    def _route(self, pool, request):
        if not isinstance(request, str) or not request.strip():
            raise ValueError("Expected nonempty request")
        if not pool.expert_ids:
            raise ValueError("No registered adapters")
        with self._lock:
            route = self._routers.get(pool)
            if route is None:
                route = _version_router(pool, self.backend_factory(pool.pool_version))
                self._routers[pool] = route
        return route(request)

    def route(self, request):
        return self._route(self.registry.snapshot(), request)

    def generate(self, request, **generation_options):
        if self.generator is None:
            raise ValueError("A generator is required")
        pool = self.registry.snapshot()
        route = self._route(pool, request)
        return self.generator.generate(request, pool, route, **generation_options)


class RegistryGenerator:
    """Serve one BF16 Llama model with request-pinned rank-concatenated adapters."""
    def __init__(self, model, tokenizer):
        import torch
        from logo_bf16_runtime import PackedLinear
        from divermix_adapter_registry import MODULES

        self.model, self.tokenizer = model, tokenizer
        self._lock = Lock()
        self.layers = {}
        if len(model.model.layers) != 32:
            raise ValueError("Expected 32 Llama layers")
        for name, (width, output) in MODULES.items():
            parts = name.split(".")
            attention = model.model.layers[int(parts[-3])].self_attn
            projection = getattr(attention, parts[-1])
            if (not isinstance(projection, torch.nn.Linear)
                    or projection.weight.dtype != torch.bfloat16
                    or tuple(projection.weight.shape) != (output, width)):
                raise ValueError(f"Incompatible or already wrapped projection: {name}")
            self.layers[name] = PackedLinear(projection)
        for name, layer in self.layers.items():
            parts = name.split(".")
            setattr(model.model.layers[int(parts[-3])].self_attn, parts[-1], layer)
        model.eval()

    def generate(self, request, pool, route, **options):
        import torch

        if (route.pool_version != pool.pool_version or
                tuple(pool.expert_ids[i] for i in route.indices) != route.expert_ids):
            raise ValueError("Route does not match generator pool")
        selected = [pool.adapters[i] for i in route.indices]
        kwargs = dict(max_new_tokens=256, do_sample=True,
                      pad_token_id=self.tokenizer.eos_token_id)
        if options.get("do_sample", True):
            kwargs.update(temperature=.6, top_p=.9, top_k=50)
        kwargs.update(options)
        with self._lock, torch.inference_mode():
            try:
                for name, layer in self.layers.items():
                    device = layer.base.weight.device
                    a_key, b_key = name + ".lora_A.weight", name + ".lora_B.weight"
                    a_blocks, b_blocks = [], []
                    for adapter, weight in zip(selected, route.weights):
                        a = _generation_factor(adapter, a_key)
                        b = _generation_factor(adapter, b_key)
                        a_blocks.append(a)
                        b_blocks.append((b.float() * weight).bfloat16())
                    layer.A = torch.cat(a_blocks, dim=0).to(device)
                    layer.B = torch.cat(b_blocks, dim=1).to(device)
                device = self.model.get_input_embeddings().weight.device
                encoded = self.tokenizer(request, truncation=True, max_length=2048, return_tensors="pt")
                ids = encoded.input_ids.to(device)
                output = self.model.generate(input_ids=ids, attention_mask=encoded.attention_mask.to(device),
                                             **kwargs)
                tokens = output[0, ids.shape[1]:].tolist()
                return self.tokenizer.decode(tokens, skip_special_tokens=True)
            finally:
                for layer in self.layers.values():
                    layer.A = layer.B = None
