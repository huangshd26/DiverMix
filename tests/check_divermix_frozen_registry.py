"""Explicit full-pool integration check with local assets and a recorded Choice response."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from divermix_adapter_registry import AdapterRegistry
from divermix_registry_inference import RegistryInference


class FrozenRegistryTest(unittest.TestCase):
    def test_replay_and_round_trip(self):
        registry = AdapterRegistry.from_frozen_pool(ROOT)
        self.addCleanup(registry.close)
        pool = registry.snapshot()
        report = ROOT / "reports/kernel_weight_t075_1200_crn"
        rid, expected = next(iter(json.loads((report / "mixtures.json").read_text()).items()))
        probabilities = json.loads((report / "choices.json").read_text())[rid]
        class Replay:
            def fits(self, state, questions):
                return set(questions["order"]["criteria"]) == set(probabilities)
            def ask(self, state, questions, phase):
                return {"order": {"probabilities": probabilities}}
        route = RegistryInference(registry, lambda _: Replay()).route(rid)
        self.assertEqual(route.indices, tuple(expected["indices"]))
        np.testing.assert_allclose(route.weights, expected["weights"], rtol=1e-13, atol=1e-14)
        adapter = pool.adapters[0]
        registry.unregister(adapter.expert_id)
        np.testing.assert_array_equal(registry.snapshot().kernel, pool.kernel[1:, 1:])
        registry.register(adapter.path, pool.cards[adapter.expert_id])
        restored = registry.snapshot()
        self.assertEqual(restored.expert_ids, (*pool.expert_ids[1:], adapter.expert_id))
        np.testing.assert_array_equal(restored.kernel[:-1, :-1], pool.kernel[1:, 1:])
        # Frozen reference uses GPU FP32 products, incremental management uses CPU FP64.
        np.testing.assert_allclose(restored.kernel[-1, :-1], pool.kernel[0, 1:], atol=1e-7, rtol=0)
        np.testing.assert_allclose(restored.norms[-1], pool.norms[0], rtol=1e-7)


if __name__ == "__main__":
    unittest.main()
