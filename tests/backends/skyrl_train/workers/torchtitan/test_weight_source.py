"""CPU tests for the HuggingFace-named view the TorchTitan worker hands to weight sync.

uv run --isolated --extra fsdp --extra dev pytest -m vllm tests/backends/skyrl_train/workers/torchtitan/test_weight_source.py
"""

import pytest
import torch

pytest.importorskip("vllm", reason="sources.py implements vLLM's WeightSource contract")

pytestmark = pytest.mark.vllm

from skyrl.backends.skyrl_train.weight_sync.sharded_rdt.rdt_send import (  # noqa: E402
    make_fsdp_weight_source,
)
from skyrl.backends.skyrl_train.weight_sync.sources import (  # noqa: E402
    FsdpWeightSource,
)
from skyrl.backends.skyrl_train.workers.torchtitan.torchtitan_worker import (  # noqa: E402
    HFNamedStateDict,
)

_HF_NAMES = {
    "tok_embeddings.weight": "model.embed_tokens.weight",
    "layers.0.attention.wo.weight": "model.layers.0.self_attn.o_proj.weight",
    "layers.1.attention.wo.weight": "model.layers.1.self_attn.o_proj.weight",
    "norm.weight": "model.norm.weight",
}


class _FakeStrategy:
    """Renames parameters the way a TorchTitan state-dict adapter's ``to_hf`` does."""

    def hf_state_dict(self, model):
        return {_HF_NAMES[name]: tensor for name, tensor in model.state_dict().items()}


def _torchtitan_named_model():
    model = torch.nn.Module()
    for index, name in enumerate(_HF_NAMES):
        model.register_buffer(name.replace(".", "__"), torch.full((2, 3), float(index)))
    model.state_dict = lambda: {name: getattr(model, name.replace(".", "__")) for name in _HF_NAMES}
    return model


@pytest.mark.parametrize("make_source", [FsdpWeightSource, make_fsdp_weight_source])
def test_weight_source_streams_hf_names(make_source):
    """Both the push source and the sharded RDT source read names and tensors through the view."""
    view = HFNamedStateDict(_FakeStrategy(), _torchtitan_named_model())

    source = make_source(view, torch.bfloat16)

    declared = [(meta.name, tuple(meta.shape)) for meta in source.metadata]
    sent = {name: tensor for name, tensor in source.iter_full()}
    assert sorted(name for name, _ in declared) == sorted(_HF_NAMES.values())
    assert [name for name, _ in declared] == list(sent)
    assert all(shape == (2, 3) for _, shape in declared)
    assert all(tensor.dtype == torch.bfloat16 for tensor in sent.values())
    assert sent["model.layers.1.self_attn.o_proj.weight"].float().unique().tolist() == [2.0]
