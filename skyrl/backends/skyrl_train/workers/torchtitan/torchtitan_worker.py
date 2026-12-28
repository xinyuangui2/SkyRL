import os
from typing import TYPE_CHECKING, Any, Optional

import ray
import torch
import torch.distributed

from skyrl.backends.skyrl_train.distributed.torchtitan_strategy import (
    TorchTitanStrategy,
)
from skyrl.backends.skyrl_train.workers.worker import (
    PolicyWorkerBase,
    RefWorkerBase,
)

if TYPE_CHECKING:
    from skyrl.train.config import InferenceEngineConfig


class HFNamedStateDict:
    """A TorchTitan model viewed through the ``state_dict()`` of its HuggingFace counterpart.

    ``FsdpWeightSource`` reads names, shapes and tensors from ``model.state_dict()`` and sends them
    to the inference engine under those names. TorchTitan names its parameters differently and
    stores some of them fused, so this view returns the state dict translated by TorchTitan's own
    state-dict adapter. Sharded parameters stay ``DTensor``s; the weight source gathers them.
    """

    def __init__(self, strategy: TorchTitanStrategy, model: Any) -> None:
        self._strategy = strategy
        self._model = model

    def state_dict(self) -> dict:
        return self._strategy.hf_state_dict(self._model)


class TorchTitanPolicyWorkerBase(PolicyWorkerBase):
    async def init_weight_sync_state(self, inference_engine_client, inference_engine_cfg: "InferenceEngineConfig"):
        if inference_engine_cfg.fp8_weight_sync_mode is not None:
            raise ValueError("Serialized FP8 weight sync currently requires trainer.strategy='megatron'.")
        await super().init_weight_sync_state(inference_engine_client, inference_engine_cfg)

    def init_model(self, model_path, num_training_steps: int = None):
        assert self.cfg.strategy == "torchtitan"
        strategy = TorchTitanStrategy(
            torchtitan_config=self.cfg.policy.torchtitan_config,
            optimizer_config=self.cfg.policy.optimizer_config,
            seed=self.cfg.seed,
            num_training_steps=num_training_steps,
        )
        strategy.setup_distributed()
        self.strategy = strategy

        self.model = strategy.build_model(
            model_path,
            output_dir=os.path.join(self.cfg.log_path, "torchtitan", "policy"),
            logprobs_chunk_size=self.cfg.logprobs_chunk_size,
        )
        self.optimizer, self.scheduler = strategy.build_optimizer(self.model)

    def _build_weight_source(self, dtype: "torch.dtype", backend: str):
        """``WeightSource`` over the TorchTitan policy model, under HuggingFace names.

        Both sources all-gather each parameter, as for an FSDP-sharded HuggingFace model.
        """
        hf_view = HFNamedStateDict(self.strategy, self.model)
        if backend == "sharded_rdt":
            from skyrl.backends.skyrl_train.weight_sync.sharded_rdt.rdt_send import (
                make_fsdp_weight_source,
            )

            return make_fsdp_weight_source(hf_view, dtype)

        from skyrl.backends.skyrl_train.weight_sync.sources import FsdpWeightSource

        return FsdpWeightSource(hf_view, dtype)

    async def broadcast_to_inference_engines(
        self,
        inference_engine_client,
        inference_engine_cfg,
        model_id: Optional[str] = None,
    ):
        if inference_engine_client is None:
            inference_engine_client = self._weight_sync_inference_client
        await self._sync_weights_to_inference_engines(inference_engine_client, inference_engine_cfg)

    def _set_pad_token_id(self, pad_token_id):
        # The TorchTitan decoder takes no pad token: the wrapper drops padding before the forward.
        pass


class TorchTitanRefWorkerBase(RefWorkerBase):
    def init_model(self, model_path):
        assert self.cfg.strategy == "torchtitan"
        strategy = TorchTitanStrategy(
            torchtitan_config=self.cfg.ref.torchtitan_config,
            seed=self.cfg.seed,
        )
        strategy.setup_distributed()
        self.strategy = strategy

        self.model = strategy.build_model(
            model_path,
            output_dir=os.path.join(self.cfg.log_path, "torchtitan", "ref"),
            logprobs_chunk_size=self.cfg.logprobs_chunk_size,
        )
        self.model.eval()


# Ray remote actors
PolicyWorker = ray.remote(num_gpus=1)(TorchTitanPolicyWorkerBase)
RefWorker = ray.remote(num_gpus=1)(TorchTitanRefWorkerBase)
