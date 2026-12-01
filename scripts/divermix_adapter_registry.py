"""Versioned, process-local DiverMix adapter pool. Writers run on one management thread."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from types import MappingProxyType
from uuid import uuid4
from weakref import finalize

import numpy as np
from safetensors.numpy import load as load_safetensors


ROOT = Path(__file__).resolve().parents[1]
MODULES = {
    f"base_model.model.model.layers.{layer}.self_attn.{proj}": (4096, output)
    for layer in range(32)
    for proj, output in (("q_proj", 4096), ("v_proj", 1024))
}


def _readonly(array):
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


def _read(path, expected_hash=None):
    data = path.read_bytes()
    if expected_hash is not None and sha256(data).hexdigest() != expected_hash:
        raise ValueError(f"Asset checksum mismatch: {path}")
    return data


def _validate_config(config):
    # Match the plain scaled BA update used by both the kernel and PackedLinear.
    unsupported = ("use_dora", "use_rslora", "use_qalora", "fan_in_fan_out", "lora_bias",
                   "modules_to_save", "rank_pattern", "alpha_pattern", "layer_replication",
                   "trainable_token_indices", "target_parameters", "alora_invocation_tokens")
    if (Path(config.get("base_model_name_or_path") or "").name != "Llama-3.1-8B"
            or config.get("peft_type") != "LORA" or config.get("r") != 16
            or config.get("lora_alpha") != 16 or config.get("bias", "none") != "none"
            or set(config.get("target_modules", ())) != {"q_proj", "v_proj"}
            or any(config.get(key) for key in unsupported)):
        raise ValueError("Expected compatible plain rank-16 Llama-3.1-8B q/v LoRA")


def _bf16_bits(values):
    # Round finite FP32 values to nearest-even BF16, in host memory at registration.
    bits = values.view(np.uint32)
    rounded = ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
    if np.any((rounded & 0x7f80) == 0x7f80):
        raise ValueError("Non-finite BF16 generation factor")
    return _readonly(rounded)


@dataclass(frozen=True, eq=False)
class Adapter:
    expert_id: str
    description: str
    path: Path
    factors: MappingProxyType
    generation_bits: MappingProxyType
    weight_hash: str


def _load_adapter(path, card, config_hash=None, weight_hash=None):
    path = Path(path).resolve()
    expert_id, description = card["expert_id"], card["description"]
    if any(not isinstance(v, str) or not v.strip() for v in (expert_id, description)):
        raise ValueError("Expected nonempty expert_id and description")
    _validate_config(json.loads(_read(path / "adapter_config.json", config_hash)))
    data = _read(path / "adapter_model.safetensors")
    digest = sha256(data).hexdigest()
    if weight_hash is not None and digest != weight_hash:
        raise ValueError(f"Weight checksum mismatch: {path}")
    tensors = load_safetensors(data)
    factors, packed = {}, {}
    for name, (width, output) in MODULES.items():
        for side, shape in (("A", (16, width)), ("B", (output, 16))):
            key = f"{name}.lora_{side}.weight"
            value = tensors.pop(key, None)
            if (value is None or value.dtype != np.float32 or value.shape != shape
                    or not np.isfinite(value).all()):
                raise ValueError(f"Invalid FP32 LoRA tensor: {key}")
            factors[key] = _readonly(value)
            packed[key] = _bf16_bits(value)
    if tensors:
        raise ValueError("Unexpected tensors in LoRA checkpoint")
    return Adapter(expert_id, description, path, MappingProxyType(factors),
                   MappingProxyType(packed), digest)


def _inner_product(first, second):
    total = 0.
    for name in MODULES:
        ka, kb = name + ".lora_A.weight", name + ".lora_B.weight"
        a = first.factors[ka].astype(np.float64) @ second.factors[ka].T
        b = first.factors[kb].T.astype(np.float64) @ second.factors[kb]
        total += np.sum(a * b)
    return total


@dataclass(frozen=True, eq=False)
class PoolSnapshot:
    pool_version: str
    adapters: tuple
    expert_ids: tuple
    cards: MappingProxyType
    norms: np.ndarray
    kernel: np.ndarray


def _snapshot(adapters, norms, kernel):
    ids = tuple(a.expert_id for a in adapters)
    size = len(ids)
    if (len(set(ids)) != size or norms.shape != (size,) or kernel.shape != (size, size)
            or not np.isfinite(norms).all() or np.any(norms <= 0)
            or not np.isfinite(kernel).all() or not np.allclose(kernel, kernel.T, atol=1e-10, rtol=0)
            or not np.allclose(kernel.diagonal(), 1., atol=1e-10, rtol=0)
            or (size and np.linalg.eigvalsh(kernel)[0] < -1e-8)):
        raise ValueError("Inconsistent adapter pool geometry")
    cards = {a.expert_id: MappingProxyType(dict(expert_id=a.expert_id, description=a.description))
             for a in adapters}
    return PoolSnapshot(uuid4().hex, tuple(adapters), ids, MappingProxyType(cards),
                        _readonly(norms), _readonly(kernel))


class AdapterRegistry:
    def __init__(self):
        self._active = _snapshot((), np.empty(0), np.empty((0, 0)))
        self._writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="divermix-pool")

    @classmethod
    def from_frozen_pool(cls, root=ROOT):
        """Offline startup using the existing audited kernel, norms and 193 weights."""
        root = Path(root)
        folder = root / "reports/parameter_dpp_v1"
        choice = root / "reports/jev_frozen_kernel075_full20_v3"
        files = json.loads((folder / "protocol.json").read_bytes())["files"]
        rows = json.loads(_read(folder / "adapter_registry.json", files["adapter_registry.json"]))
        choice_files = json.loads((choice / "api_protocol.json").read_bytes())["files"]
        cards = json.loads(_read(choice / "choice_cards.json", choice_files["choice_cards.json"]))
        ids = [r["expert_id"] for r in rows]
        meta = json.loads((folder / "parameter_kernel_meta.json").read_bytes())
        audit = json.loads((folder / "kernel_validation.json").read_bytes())
        if (not audit["passed"] or len(ids) != 193 or ids != meta["adapter_ids"]
                or set(ids) != set(cards) or any(i != r["local_index"] or
                cards[r["expert_id"]]["expert_id"] != r["expert_id"] for i, r in enumerate(rows))):
            raise ValueError("Frozen pool asset order mismatch")
        kernel = np.load(BytesIO(_read(folder / "parameter_kernel.npy", audit["kernel_sha256"])))
        norms = np.load(BytesIO(_read(folder / "parameter_norms.npy", audit["norms_sha256"])))
        adapters = [_load_adapter(root / r["path"], cards[r["expert_id"]],
                                  r["config_sha256"], r["asset_sha256"]) for r in rows]
        registry = cls()
        registry._active = _snapshot(adapters, norms, kernel)
        return registry

    def snapshot(self):
        """Acquire one strong reference. Readers never acquire the writer's lock."""
        return self._active

    def _publish(self, candidate):
        old = self._active
        # Retain heavy buffers independently of the snapshot handle. Once its last
        # reader exits, hand buffer disposal to the management thread.
        buffers = [old.adapters, old.kernel, old.norms]
        cleanup = finalize(old, self._release_retired, self._writer, buffers)
        cleanup.atexit = False
        self._active = candidate
        return candidate.pool_version

    @staticmethod
    def _release_retired(writer, buffers):
        try:
            writer.submit(buffers.clear)
        except RuntimeError:
            # An external reader can outlive registry.close().
            buffers.clear()

    def register(self, adapter_path, expert_card):
        return self._writer.submit(self._register, Path(adapter_path), dict(expert_card)).result()

    def _register(self, path, card):
        old = self._active
        if card["expert_id"] in old.cards:
            raise ValueError(f"Duplicate expert_id: {card['expert_id']}")
        adapter = _load_adapter(path, card)
        duplicate = next((i for i, a in enumerate(old.adapters)
                          if a.weight_hash == adapter.weight_hash), None)
        if duplicate is None:
            norm = np.sqrt(_inner_product(adapter, adapter))
            if not np.isfinite(norm) or norm <= 0:
                raise ValueError("Zero or invalid effective update norm")
            column = np.array([_inner_product(a, adapter) for a in old.adapters]) / old.norms / norm
        else:
            norm, column = old.norms[duplicate], old.kernel[:, duplicate]
        size = len(old.adapters)
        kernel = np.empty((size + 1, size + 1))
        kernel[:size, :size] = old.kernel
        kernel[size, :size] = kernel[:size, size] = column
        kernel[size, size] = 1.
        candidate = _snapshot((*old.adapters, adapter), np.append(old.norms, norm), kernel)
        return self._publish(candidate)

    def unregister(self, expert_id):
        return self._writer.submit(self._unregister, expert_id).result()

    def _unregister(self, expert_id):
        old = self._active
        if expert_id not in old.cards:
            raise KeyError(expert_id)
        keep = [i for i, eid in enumerate(old.expert_ids) if eid != expert_id]
        candidate = _snapshot(tuple(old.adapters[i] for i in keep), old.norms[keep],
                              old.kernel[np.ix_(keep, keep)])
        return self._publish(candidate)

    def close(self):
        self._writer.shutdown(wait=True)
