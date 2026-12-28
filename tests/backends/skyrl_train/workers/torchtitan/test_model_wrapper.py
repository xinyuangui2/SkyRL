"""CPU tests for the TorchTitan model wrapper.

uv run --isolated --extra skyrl-train --extra dev pytest tests/backends/skyrl_train/workers/torchtitan/test_model_wrapper.py
"""

from contextlib import contextmanager

import pytest
import torch

from skyrl.backends.skyrl_train.workers.torchtitan.model_wrapper import (
    TorchTitanModelWrapper,
    pack_padded_batch,
    unpack_to_batch,
)

VOCAB = 11


class _FakeDecoder(torch.nn.Module):
    """Stands in for a TorchTitan decoder: one flat token stream in, ``(num_tokens, vocab)`` out.

    A token's logits depend on the token and on its position in its own sequence only, so the
    expected output of a padded batch can be computed row by row without the wrapper.
    """

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.token_table = torch.nn.Parameter(torch.randn(VOCAB, VOCAB))
        self.position_table = torch.nn.Parameter(torch.randn(64, VOCAB))
        self.seen_positions = None

    def preprocess_inputs(self, input_dict, *, parallelism_context, parallelism):
        inputs = input_dict.pop("input")
        labels = input_dict.pop("labels")
        return inputs, labels, input_dict, {}

    def forward(self, tokens, positions):
        assert tokens.dim() == 1 and positions.shape == tokens.shape
        self.seen_positions = positions
        return self.token_table[tokens] + self.position_table[positions]


class _FakeParallelismContext:
    @contextmanager
    def activate_spmd(self):
        yield


def _wrapper(max_context_length=64):
    return TorchTitanModelWrapper(
        _FakeDecoder(),
        parallelism_context=_FakeParallelismContext(),
        parallelism=None,
        max_context_length=max_context_length,
    )


def _left_padded_batch():
    # Row 0 holds 3 real tokens, row 1 holds 5.
    sequences = torch.tensor([[0, 0, 4, 5, 6], [1, 2, 3, 7, 8]])
    attention_mask = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]])
    return sequences, attention_mask


def test_pack_restarts_positions_on_each_row():
    sequences, attention_mask = _left_padded_batch()
    tokens, positions, keep = pack_padded_batch(sequences, attention_mask)

    assert tokens.tolist() == [4, 5, 6, 1, 2, 3, 7, 8]
    assert positions.tolist() == [0, 1, 2, 0, 1, 2, 3, 4]
    assert keep.tolist() == attention_mask.bool().tolist()


def test_unpack_inverts_pack():
    sequences, attention_mask = _left_padded_batch()
    tokens, _, keep = pack_padded_batch(sequences, attention_mask)

    restored = unpack_to_batch(tokens, keep)

    assert restored.tolist() == (sequences * attention_mask).tolist()


@pytest.mark.parametrize("temperature", [1.0, 0.7])
def test_action_log_probs_match_per_row_computation(temperature):
    """The packed forward scores each row as if that row were run alone."""
    sequences, attention_mask = _left_padded_batch()
    wrapper = _wrapper()
    decoder = wrapper.model
    num_actions = 2

    with torch.no_grad():
        action_log_probs = wrapper(sequences, num_actions, attention_mask, temperature=temperature)

    assert decoder.seen_positions.tolist() == [0, 1, 2, 0, 1, 2, 3, 4]
    assert action_log_probs.shape == (2, num_actions)
    for row in range(sequences.shape[0]):
        real = sequences[row][attention_mask[row].bool()]
        positions = torch.arange(len(real))
        with torch.no_grad():
            logits = (decoder.token_table[real] + decoder.position_table[positions]) / temperature
        log_probs = torch.log_softmax(logits, dim=-1)
        # Position i scores token i+1, and the last `num_actions` tokens are the actions.
        expected = log_probs[:-1].gather(-1, real[1:, None]).squeeze(-1)[-num_actions:]
        assert torch.allclose(action_log_probs[row].float(), expected, atol=1e-5)


def test_entropy_is_returned_in_batch_layout_and_zero_on_padding():
    sequences, attention_mask = _left_padded_batch()
    wrapper = _wrapper()

    with torch.no_grad():
        _, output = wrapper(sequences, 2, attention_mask, return_output=True, compute_entropy=True)

    entropy = output["entropy"]
    assert entropy.shape == sequences.shape
    assert (entropy[attention_mask == 0] == 0).all()
    assert (entropy[attention_mask == 1] > 0).all()


def test_gradients_reach_the_decoder():
    sequences, attention_mask = _left_padded_batch()
    wrapper = _wrapper()

    wrapper(sequences, 2, attention_mask).sum().backward()

    assert wrapper.model.token_table.grad.abs().sum() > 0


def test_sequence_longer_than_max_context_length_is_rejected():
    sequences, attention_mask = _left_padded_batch()
    wrapper = _wrapper(max_context_length=4)

    with pytest.raises(ValueError, match="exceeds the TorchTitan model's max_context_length of 4"):
        wrapper(sequences, 2, attention_mask)


def test_sample_support_replay_is_rejected():
    sequences, attention_mask = _left_padded_batch()

    with pytest.raises(ValueError, match="Sample-support replay is not supported"):
        _wrapper()(sequences, 2, attention_mask, enable_sample_support_replay=True)
