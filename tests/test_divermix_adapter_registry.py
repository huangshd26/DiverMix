"""Offline tests for pool publication, geometry and pinned online requests."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase, mock
import gc
import importlib.util
import json
import sys
import unittest
import weakref

import numpy as np
from safetensors.numpy import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import divermix_adapter_registry as registry
from divermix_registry_inference import RegistryGenerator, RegistryInference, jev_backend_factory
from jev_semantic_router import choice_question, digest


class Choice:
    def __init__(self):
        self.calls = []

    def fits(self, state, questions):
        return True

    def ask(self, state, questions, phase):
        ids = tuple(questions["order"]["criteria"])
        self.calls.append(ids)
        return {"order": {"probabilities": {eid: 1 / len(ids) for eid in ids}}}


class RegistryTests(TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.modules = {k: (16, 16 if k.endswith("q_proj") else 8) for k in registry.MODULES}
        self.patch = mock.patch.object(registry, "MODULES", self.modules)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.pool = registry.AdapterRegistry()
        self.addCleanup(self.pool.close)
        self.rng = np.random.default_rng(19)

    def asset(self, eid):
        path = self.folder / eid
        path.mkdir()
        config = dict(base_model_name_or_path="meta-llama/Llama-3.1-8B", r=16, lora_alpha=16,
                      peft_type="LORA", target_modules=["v_proj", "q_proj"])
        (path / "adapter_config.json").write_text(json.dumps(config))
        factors = {}
        for name, (width, output) in self.modules.items():
            for side, shape in (("A", (16, width)), ("B", (output, 16))):
                factors[f"{name}.lora_{side}.weight"] = self.rng.normal(0,.03,shape).astype(np.float32)
        save_file(factors, path / "adapter_model.safetensors")
        return path, dict(expert_id=eid, description=f"Description for {eid}")

    def test_geometry_incremental_matches_dense_and_unregister_slices(self):
        dense = []
        for eid in ("third", "first", "second"):
            path, card = self.asset(eid)
            version = self.pool.register(path, card)
            factors = load_file(path / "adapter_model.safetensors")
            dense.append(np.concatenate([
                (factors[k+".lora_B.weight"].astype("d") @ factors[k+".lora_A.weight"]).ravel()
                for k in self.modules]))
            self.assertEqual(self.pool.snapshot().pool_version, version)
        old = self.pool.snapshot()
        norms = np.linalg.norm(dense, axis=1)
        directions = dense / norms[:,None]
        np.testing.assert_allclose(old.kernel, directions @ directions.T, atol=1e-12)
        np.testing.assert_allclose(old.norms, norms)
        self.pool.unregister("first")
        new = self.pool.snapshot()
        self.assertEqual(new.expert_ids, ("third", "second"))
        np.testing.assert_array_equal(new.kernel, old.kernel[np.ix_([0,2],[0,2])])
        self.assertIs(new.adapters[1], old.adapters[2])
        self.assertEqual(old.expert_ids, ("third","first","second"))
        with self.assertRaises(ValueError):
            old.kernel.setflags(write=True)

    def test_invalid_changes_leave_exact_snapshot_active(self):
        path, card = self.asset("valid")
        self.pool.register(path, card)
        old = self.pool.snapshot()
        with self.assertRaises(ValueError):
            self.pool.register(path, card)
        with self.assertRaises(KeyError):
            self.pool.unregister("missing")
        for field, value in (("r", 8), ("use_rslora", True), ("base_model_name_or_path","other")):
            p, c = self.asset(field)
            cfg = p / "adapter_config.json"
            cfg.write_text(json.dumps(dict(json.loads(cfg.read_text()), **{field:value})))
            with self.assertRaises(ValueError):
                self.pool.register(p, c)
        for kind in ("missing","shape","nan","zero"):
            p, c = self.asset(kind)
            file = p / "adapter_model.safetensors"
            t = load_file(file)
            key = next(iter(t))
            if kind == "missing": del t[key]
            if kind == "shape": t[key] = t[key][:1]
            if kind == "nan": t[key][0,0] = np.nan
            if kind == "zero":
                for v in t.values(): v.fill(0)
            save_file(t,file)
            with self.assertRaises(ValueError):
                self.pool.register(p,c)
        self.assertIs(old, self.pool.snapshot())

    def test_readers_do_not_wait_for_writers_and_writes_serialize(self):
        self.pool.register(*self.asset("A"))
        b, c = self.asset("B"), self.asset("C")
        old = self.pool.snapshot()
        started, resume = Event(), Event()
        real = registry._load_adapter
        def hold(*args):
            started.set()
            self.assertTrue(resume.wait(8))
            return real(*args)
        with ThreadPoolExecutor(3) as jobs, mock.patch.object(registry, "_load_adapter", hold):
            first = jobs.submit(self.pool.register,*b)
            self.assertTrue(started.wait(5))
            second = jobs.submit(self.pool.register,*c)
            try:
                self.assertIs(jobs.submit(self.pool.snapshot).result(2), old)
            finally:
                resume.set()
            self.assertNotEqual(first.result(8),second.result(8))
        self.assertEqual(self.pool.snapshot().expert_ids, ("A","B","C"))

    def test_choice_in_flight_pins_weights_and_caches_are_versioned(self):
        a = self.asset("A")
        self.pool.register(*a)
        old = self.pool.snapshot()
        started, resume = Event(), Event()
        backend = Choice()
        versions = []
        def backend_factory(version):
            versions.append(version)
            return backend
        def ask(state, questions, phase):
            if not started.is_set():
                started.set()
                self.assertTrue(resume.wait(8))
            return Choice.ask(backend,state,questions,phase)
        backend.ask = ask
        class Capture:
            def generate(self, request, pool, route):
                return pool.pool_version, tuple(pool.adapters[i] for i in route.indices)
        pipe = RegistryInference(self.pool, backend_factory, Capture())
        with ThreadPoolExecutor(1) as tasks:
            flight = tasks.submit(pipe.generate, "same request")
            self.assertTrue(started.wait(5))
            try:
                self.pool.unregister("A")
                self.pool.register(*self.asset("B"))
                with mock.patch.object(self.pool,"snapshot",wraps=self.pool.snapshot) as read:
                    new = pipe.generate("same request")
                    read.assert_called_once_with()
                self.assertEqual(new, pipe.generate("same request"))
            finally:
                resume.set()
            self.assertEqual(flight.result(5), (old.pool_version, old.adapters))
        self.assertEqual(new[1][0].expert_id,"B")
        self.pool.unregister("B")
        with self.assertRaisesRegex(ValueError,"No registered"):
            pipe.route("same request")
        self.pool.register(*a)
        self.assertNotEqual(pipe.route("same request").pool_version,old.pool_version)
        self.assertEqual(len(versions),3)
        self.assertEqual(len(backend.calls),3)

    def test_retired_weights_reclaimed_after_last_request_reference(self):
        self.pool.register(*self.asset("A"))
        old = self.pool.snapshot()
        adapter = weakref.ref(old.adapters[0])
        pipe = RegistryInference(self.pool, lambda _: Choice())
        pipe.route("cache this route")
        self.pool.unregister("A")
        self.assertIsNotNone(adapter())
        del old
        gc.collect()
        self.pool.close()  # Wait for pending background reclamation.
        self.assertIsNone(adapter())

    def test_real_jev_transport_cache_isolated_by_protocol_and_pool(self):
        path, card = self.asset("A")
        self.pool.register(path, card)
        budget = mock.Mock(long_context=True)
        budget.fits.return_value = True
        actual_model = "replay-model"
        def factory(protocol):
            return jev_backend_factory(None, self.folder, protocol, budget,
                                       actual_model=actual_model, replay_only=True)
        pool = self.pool.snapshot()
        state = {"request": "repeat"}
        payload = dict(state=state, questions=choice_question(pool.cards))
        ns = dict(protocol="p1", pool_version=pool.pool_version, model=actual_model)
        directory = self.folder / digest(ns) / digest(state)
        directory.mkdir(parents=True)
        answers = dict(order=dict(type="choice", probabilities={"A": 1.}, choice="A", confidence=1.))
        raw = dict(model=actual_model, answers=answers, usage=dict(input_tokens=1, output_tokens=1))
        key = digest(dict(namespace=ns, payload=payload))
        (directory / (key + ".json")).write_text(json.dumps(dict(namespace=ns, payload=payload, response=raw)))
        pipe = RegistryInference(self.pool, factory("p1"))
        self.assertEqual(pipe.route("repeat").expert_ids, ("A",))
        with self.assertRaisesRegex(ValueError, "Replay missing"):
            RegistryInference(self.pool, factory("p2")).route("repeat")
        self.pool.unregister("A")
        self.pool.register(path, card)
        with self.assertRaisesRegex(ValueError, "Replay missing"):
            pipe.route("repeat")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires the inference image")
    def test_bf16_model_generation_and_activation_cleanup(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM
        from types import SimpleNamespace

        torch.set_num_threads(1)
        torch.manual_seed(19)
        cfg = LlamaConfig(hidden_size=16,intermediate_size=32,num_hidden_layers=32,
                          num_attention_heads=4,num_key_value_heads=2,vocab_size=32)
        model = LlamaForCausalLM(cfg).bfloat16()
        class Tokenizer:
            eos_token_id = 2
            def __call__(self,text,**kwargs):
                ids = torch.tensor([[1,3,4]])
                return SimpleNamespace(input_ids=ids, attention_mask=torch.ones_like(ids))
            def decode(self,tokens,**kwargs):
                return tokens
        generator = RegistryGenerator(model,Tokenizer())
        for eid in ("A","B"):
            self.pool.register(*self.asset(eid))
        pipe = RegistryInference(self.pool, lambda _: Choice(), generator)
        route = pipe.route("sample")
        self.assertEqual(len(route.indices),2)
        snapshot = self.pool.snapshot()
        key = next(iter(generator.layers))
        layer = generator.layers[key]
        x = torch.arange(16).bfloat16()
        expected = layer.base(x).float()
        for i,w in zip(route.indices,route.weights):
            factors=snapshot.adapters[i].factors
            a=torch.tensor(factors[key+".lora_A.weight"]).bfloat16().float()
            b=torch.tensor(factors[key+".lora_B.weight"]).bfloat16().float()
            expected += w*(b @ (a @ x.float()))
        observed = []
        def inspect(module,args):
            observed.append(layer(x).float())
            self.assertEqual(layer.A.shape[0],32)
        hook=model.register_forward_pre_hook(inspect)
        try:
            self.assertEqual(len(pipe.generate("sample",max_new_tokens=1,do_sample=False)),1)
        finally:
            hook.remove()
        torch.testing.assert_close(observed[0],expected,atol=.04,rtol=.02)
        self.assertTrue(all(l.A is None and l.B is None for l in generator.layers.values()))
        # Hold an actual decode while the management thread removes an adapter.
        decoding, resume, second_routed = Event(), Event(), Event()
        def hold_decode(*args, **kwargs):
            decoding.set()
            self.assertTrue(resume.wait(8))
            return torch.tensor([[1,3,4,5]])
        class SignalingChoice(Choice):
            def ask(self, *args):
                second_routed.set()
                return super().ask(*args)
        with ThreadPoolExecutor(2) as jobs, mock.patch.object(model, "generate", side_effect=hold_decode):
            first = jobs.submit(pipe.generate, "sample")
            self.assertTrue(decoding.wait(5))
            try:
                self.pool.unregister("A")
                second_pipe = RegistryInference(self.pool, lambda _: SignalingChoice(), generator)
                second = jobs.submit(second_pipe.generate, "after removal")
                self.assertTrue(second_routed.wait(5))
                self.assertEqual(layer.A.shape[0], 32)
                self.assertFalse(second.done())
            finally:
                resume.set()
            self.assertEqual(first.result(5), [5])
            self.assertEqual(second.result(5), [5])
        with mock.patch.object(model,"generate",side_effect=RuntimeError("injected")):
            with self.assertRaisesRegex(RuntimeError,"injected"):
                pipe.generate("sample")
        self.assertTrue(all(l.A is None and l.B is None for l in generator.layers.values()))


if __name__ == "__main__":
    unittest.main()
