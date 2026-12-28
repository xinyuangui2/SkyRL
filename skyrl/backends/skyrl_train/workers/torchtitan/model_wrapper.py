"""Presents a TorchTitan decoder to SkyRL's workers with the call contract of ``HFModelWrapper``.

SkyRL hands a worker a padded ``(batch, seqlen)`` microbatch and an attention mask. A TorchTitan
decoder takes one flat stream of tokens holding every sequence back to back, with per-token
positions that restart at 0 where a sequence starts; its attention reads the sequence boundaries
from those restarts. The wrapper packs the microbatch into that stream, runs the decoder, and
scatters the per-token results back to ``(batch, seqlen)``.

This module imports neither TorchTitan nor ``HFModelWrapper``, so the packing is testable on CPU.
"""

from typing import Any, Optional, Union

import numpy as np
import torch
import torch.nn as nn

from skyrl.backends.skyrl_train.utils.torch_utils import (
    chunked_entropy_from_logits,
    logprobs_from_logits,
)


def pack_padded_batch(
    sequences: torch.Tensor, attention_mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Flatten a padded microbatch into one token stream.

    Args:
        sequences: ``(batch, seqlen)`` token ids.
        attention_mask: ``(batch, seqlen)``, nonzero on real tokens.

    Returns:
        ``(tokens, positions, keep)``. ``tokens`` and ``positions`` are 1-D over the real tokens in
        row-major order, so each row's tokens stay contiguous and ``positions`` restarts at 0 on
        each row's first real token. ``keep`` is the ``(batch, seqlen)`` bool mask that
        ``unpack_to_batch`` needs to undo the flattening.
    """
    keep = attention_mask.bool()
    positions = attention_mask.long().cumsum(-1) - 1
    return sequences[keep], positions[keep], keep


def unpack_to_batch(values: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    """Scatter 1-D per-token ``values`` back to ``keep``'s ``(batch, seqlen)`` layout, 0 on padding."""
    out = values.new_zeros(keep.shape)
    out[keep] = values
    return out


class TorchTitanModelWrapper(nn.Module):
    """Returns action log probs from a TorchTitan decoder.

    Args:
        model: the parallelized TorchTitan decoder (``TrainingEngine.model_parts[0]``).
        parallelism_context: the engine's ``ParallelismContext``; the decoder runs inside its SPMD
            scope.
        parallelism: the engine's ``ParallelismConfig``.
        max_context_length: longest single sequence the decoder was built for.
        logprobs_chunk_size: chunk size for the entropy calculation.
    """

    def __init__(
        self,
        model: nn.Module,
        parallelism_context: Any,
        parallelism: Any,
        max_context_length: int,
        logprobs_chunk_size: int = 1024,
    ) -> None:
        super().__init__()
        self.model = model
        self._parallelism_context = parallelism_context
        self._parallelism = parallelism
        self.max_context_length = max_context_length
        self.logprobs_chunk_size = logprobs_chunk_size

    def _logits(self, tokens: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Run the decoder on a packed stream. Returns ``(num_tokens, vocab)`` logits."""
        with self._parallelism_context.activate_spmd():
            # `labels` only has to be present: `preprocess_inputs` shards it alongside the input,
            # and the loss is computed by the caller from the returned log probs.
            inputs, _, model_kwargs, _ = self.model.preprocess_inputs(
                {"input": tokens, "labels": tokens, "positions": positions},
                parallelism_context=self._parallelism_context,
                parallelism=self._parallelism,
            )
            return self.model(inputs, **model_kwargs)

    def forward(
        self,
        sequences: torch.LongTensor,
        num_actions: Union[int, list[int]],
        attention_mask: Optional[torch.Tensor] = None,
        temperature: float = 1.0,
        return_output: bool = False,
        compute_entropy: bool = False,
        entropy_requires_grad: bool = True,
        pixel_values: Any = None,
        image_grid_thw: Any = None,
        sample_support: Any = None,
        loss_mask: Optional[torch.Tensor] = None,
        enable_sample_support_replay: bool = False,
        centering_weight: Any = None,
    ):
        """Returns action log probs, and with ``return_output`` an output dict holding ``entropy``.

        Same arguments as ``HFModelWrapper.forward``.
        """
        if pixel_values is not None or image_grid_thw is not None:
            raise ValueError("Image inputs are not supported by the TorchTitan backend.")
        if enable_sample_support_replay or centering_weight is not None:
            raise ValueError("Sample-support replay is not supported by the TorchTitan backend.")

        tokens, positions, keep = pack_padded_batch(sequences, attention_mask)
        longest = int(positions.max().item()) + 1
        if longest > self.max_context_length:
            raise ValueError(
                f"A sequence of {longest} tokens exceeds the TorchTitan model's max_context_length "
                f"of {self.max_context_length}."
            )

        # Out of place: FSDP2 registers its pre-backward all-gather as a hook on the logits tensor.
        logits = self._logits(tokens, positions) / temperature

        # Position i scores token i+1. The roll wraps each sequence's last position onto the next
        # sequence's first token; the action slice below never reads a row's last column.
        labels = torch.roll(tokens, shifts=-1, dims=0)
        log_probs = logprobs_from_logits(logits.unsqueeze(0), labels.unsqueeze(0), inplace_backward=True)
        log_probs = unpack_to_batch(log_probs.squeeze(0), keep)

        output = {}
        if compute_entropy:
            entropy = chunked_entropy_from_logits(
                logits.unsqueeze(0),
                requires_grad=entropy_requires_grad,
                attention_mask=None,
                chunk_size=self.logprobs_chunk_size,
            )
            output["entropy"] = unpack_to_batch(entropy.squeeze(0), keep)

        if isinstance(num_actions, list):
            num_actions = num_actions[0] if len(num_actions) == 1 else np.array(num_actions)
        action_log_probs = log_probs[:, -num_actions - 1 : -1]

        if return_output:
            return action_log_probs, output
        return action_log_probs
