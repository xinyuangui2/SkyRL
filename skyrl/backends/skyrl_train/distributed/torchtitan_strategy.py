"""Strategy for training a TorchTitan model definition.

TorchTitan's ``TrainingEngine`` builds the model, shards it with FSDP2 and loads the HuggingFace
checkpoint. The worker's own loop computes the loss from the wrapper's log probs, so the optimizer
and the learning-rate scheduler are built here over the engine's model, as on the FSDP backend.

TorchTitan is imported inside ``build_model`` only: it is not part of any SkyRL extra.
"""

import importlib
import os
import random
from typing import Optional

import numpy as np
import torch
from huggingface_hub import snapshot_download
from jaxtyping import Float
from loguru import logger
from torch import distributed as dist
from torch import optim
from transformers.optimization import get_scheduler

from skyrl.backends.skyrl_train.distributed.fsdp_utils import fsdp2_clip_grad_norm_
from skyrl.backends.skyrl_train.distributed.strategy import DistributedStrategy
from skyrl.backends.skyrl_train.utils.device import device_module
from skyrl.backends.skyrl_train.workers.torchtitan.model_wrapper import (
    TorchTitanModelWrapper,
)
from skyrl.train.config import OptimizerConfig, TorchTitanConfig


class TorchTitanStrategy(DistributedStrategy):
    """Builds and steps a TorchTitan model on SkyRL's worker process group.

    Args:
        torchtitan_config: names the TorchTitan model family and flavor.
        optimizer_config: ``None`` for a worker that does not train (the reference model).
        seed: seeds Python, NumPy and torch on every rank.
        num_training_steps: length of the learning-rate schedule.
    """

    def __init__(
        self,
        torchtitan_config: TorchTitanConfig,
        optimizer_config: Optional[OptimizerConfig] = None,
        seed: int = 42,
        num_training_steps: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.torchtitan_config = torchtitan_config
        self.optimizer_config = optimizer_config
        self.max_norm = optimizer_config.max_grad_norm if optimizer_config is not None else 1.0
        self.seed = seed
        self.total_training_steps = num_training_steps
        self.engine = None

    def setup_distributed(self) -> None:
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        device_module().manual_seed_all(self.seed)

        local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
        if local_rank != -1:
            device_module().set_device(local_rank)
        self.world_size = dist.get_world_size()

    def build_model(self, model_path: str, output_dir: str, logprobs_chunk_size: int) -> TorchTitanModelWrapper:
        """Build the TorchTitan model for ``model_path`` and load its HuggingFace weights.

        The engine finds SkyRL's process group already initialized and builds its device mesh on
        it. Every rank is one data-parallel shard: tensor, pipeline and context parallelism stay at 1.

        Args:
            model_path: HuggingFace repo id or local directory holding the safetensors checkpoint.
            output_dir: directory the engine writes its own logs under.
            logprobs_chunk_size: chunk size for the wrapper's entropy calculation.
        """
        from torchtitan.components.checkpointer import CheckpointManager
        from torchtitan.config import PrecisionConfig, TrainingConfig
        from torchtitan.config.parallelism import ParallelismConfig
        from torchtitan.training_engine import TrainingEngine

        cfg = self.torchtitan_config
        model_dir = model_path if os.path.isdir(model_path) else snapshot_download(model_path)

        parallelism = ParallelismConfig(data_parallel_shard_degree=-1)
        model_module = importlib.import_module(f"torchtitan.models.{cfg.model_name}")
        model_config = model_module.build_model_config(
            cfg.flavor,
            parallelism=parallelism,
            seq_len=cfg.max_context_length,
            attn_backend=cfg.attn_backend,
        )
        # SkyRL microbatches vary in token count, and every new length would recompile a region.
        model_config.local_compile.regions = []

        engine_config = TrainingEngine.Config(
            parallelism=parallelism,
            training=TrainingConfig(disable_accelerator_graphs=True),
            checkpointer=CheckpointManager.Config(initial_load_in_hf=True),
        )
        # fp32 master weights; FSDP2's mixed-precision policy casts them to bf16 for the forward.
        self.engine = TrainingEngine(
            engine_config,
            model_config=model_config,
            precision=PrecisionConfig(),
            max_num_documents=None,
            output_dir=output_dir,
        )
        self.engine.initialize(hf_assets_path=model_dir)
        if not self.engine.load_checkpoint():
            raise RuntimeError(f"TorchTitan loaded no weights from {model_dir}.")

        return TorchTitanModelWrapper(
            self.engine.model_parts[0],
            parallelism_context=self.engine.parallelism_context,
            parallelism=parallelism,
            max_context_length=model_config.max_context_length,
            logprobs_chunk_size=logprobs_chunk_size,
        )

    def build_optimizer(self, model: TorchTitanModelWrapper):
        """AdamW and the configured scheduler over the model's parameters."""
        optim_config = self.optimizer_config
        optimizer = optim.AdamW(
            model.model.parameters(),
            lr=optim_config.lr,
            betas=optim_config.adam_betas,
            weight_decay=optim_config.weight_decay,
        )
        scheduler = get_scheduler(
            optim_config.scheduler,
            optimizer,
            num_warmup_steps=optim_config.num_warmup_steps,
            num_training_steps=self.total_training_steps,
        )
        return optimizer, scheduler

    def hf_state_dict(self, model: TorchTitanModelWrapper) -> dict:
        """The model's state dict under HuggingFace names, as the inference engine expects them."""
        return self.engine.state_dict_adapter.to_hf(model.model.state_dict())

    def backward(self, loss: torch.Tensor, model, optimizer: optim.Optimizer, **kwargs) -> None:
        loss.backward()

    def optimizer_step(
        self,
        optimizer: optim.Optimizer,
        model,
        scheduler,
        name="model",
        **kwargs,
    ) -> Optional[Float[torch.Tensor, "1"]]:
        """Clip, step and zero the gradients. Returns the gradient norm before clipping.

        A non-finite gradient norm skips the update.
        """
        grad_norm = None
        if self.max_norm > 0:
            grad_norm = fsdp2_clip_grad_norm_(model.model.parameters(), max_norm=self.max_norm)

        if grad_norm is not None and not torch.isfinite(grad_norm):
            logger.warning(f"rank {dist.get_rank()} grad_norm is not finite: {grad_norm}")
            optimizer.zero_grad()
            return grad_norm

        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        optimizer.zero_grad()
        return grad_norm

    def offload_to_cpu(self, model, optimizer, offload_optimizer=True, offload_model=True):
        raise NotImplementedError("CPU offload is not supported by the TorchTitan backend.")

    def backload_to_gpu(self, model, optimizer, backload_optimizer=True, backload_model=True):
        raise NotImplementedError("CPU offload is not supported by the TorchTitan backend.")

    def save_checkpoint(self, model, ckpt_dir, node_local_rank, optimizer, scheduler, tokenizer) -> bool:
        raise NotImplementedError("Checkpointing is not supported by the TorchTitan backend.")

    def load_checkpoint(self, *args, **kwargs):
        raise NotImplementedError("Checkpointing is not supported by the TorchTitan backend.")

    def save_hf_model(self, model, output_dir: str, tokenizer=None, **kwargs):
        raise NotImplementedError("HuggingFace export is not supported by the TorchTitan backend.")
