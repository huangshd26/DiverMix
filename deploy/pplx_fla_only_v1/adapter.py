"""Replace only Qwen3.5's DeltaNet chunk core, with explicit FLA dispatch."""
import hashlib
import inspect


class FLAOnlyDelta:
    def __init__(self):
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        self.kernel = chunk_gated_delta_rule
        self.calls = 0
        self.signatures = set()

    def __call__(self, query, key, value, g, beta, chunk_size=64,
                 initial_state=None, output_final_state=False,
                 use_qk_l2norm_in_kernel=False, **kwargs):
        import torch
        assert query.dtype == key.dtype == value.dtype == torch.bfloat16
        assert query.is_cuda and query.shape[0] == 1
        assert initial_state is None and not output_final_state
        assert chunk_size == 64 and use_qk_l2norm_in_kernel
        assert kwargs.get('cu_seqlens') is None
        self.signatures.add((tuple(query.shape), tuple(value.shape), str(g.dtype), str(beta.dtype)))
        out, state = self.kernel(
            query, key, value, g, beta, chunk_size=64,
            initial_state=None, output_final_state=False,
            use_qk_l2norm_in_kernel=True,
            use_beta_sigmoid_in_kernel=False, use_gate_in_kernel=False,
        )
        assert out.shape == value.shape and out.dtype == torch.bfloat16 and state is None
        self.calls += 1
        return out, state

    def stats(self):
        import importlib.metadata
        return dict(calls=self.calls, signatures=sorted(map(str, self.signatures)),
                    kernel=self.kernel.__module__ + '.' + self.kernel.__name__,
                    kernel_source_sha256=hashlib.sha256(inspect.getsource(self.kernel).encode()).hexdigest(),
                    fla_core=importlib.metadata.version('fla-core'))


def install():
    from transformers.models.qwen3_5 import modeling_qwen3_5 as m
    before = {name: id(getattr(m, name)) for name in [
        'causal_conv1d_fn', 'Qwen3_5Attention', 'Qwen3_5MLP', 'Qwen3_5RMSNormGated']}
    adapter = FLAOnlyDelta()
    m.torch_chunk_gated_delta_rule = adapter
    assert all(id(getattr(m, name)) == pointer for name, pointer in before.items())
    return adapter
