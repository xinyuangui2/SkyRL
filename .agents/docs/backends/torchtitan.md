# TorchTitan Backend

## Overview

`trainer.strategy=torchtitan` trains a [TorchTitan](https://github.com/pytorch/torchtitan) model definition. Rollouts still come from vLLM's own model implementation, so this backend does not provide TitanRL's trainer/generator bitwise parity.

- **TorchTitanConfig** in `skyrl/train/config/config.py` (`trainer.policy.torchtitan_config`, `trainer.ref.torchtitan_config`).
- **TorchTitanStrategy** in `skyrl/backends/skyrl_train/distributed/torchtitan_strategy.py`.
- **TorchTitanModelWrapper** in `skyrl/backends/skyrl_train/workers/torchtitan/model_wrapper.py`.
- **Workers** in `skyrl/backends/skyrl_train/workers/torchtitan/torchtitan_worker.py`.
- **Validation** in `validate_torchtitan_cfg` (`skyrl/train/utils/utils.py`).

## How it works

- TorchTitan's `TrainingEngine` builds the model, shards it with FSDP2 (every rank is one data-parallel shard), and loads the HuggingFace checkpoint through the model's state-dict adapter. It finds SkyRL's process group already initialized and builds its device mesh on it.
- The shared worker loop (`PolicyWorkerBase`) computes the loss, so the optimizer and scheduler are a plain `AdamW` and a `transformers` scheduler over the engine's model, as on the FSDP backend. TorchTitan's own `Optim` is built by the engine and never stepped.
- A TorchTitan decoder takes one flat token stream with positions that restart at 0 per sequence. `TorchTitanModelWrapper` packs SkyRL's padded `(batch, seqlen)` microbatch into that stream and scatters log probs back.
- Weight sync reuses `FsdpWeightSource` / `RdtFsdpWeightSource`: `HFNamedStateDict` presents the model's state dict under HuggingFace names via the adapter's `to_hf`.

## Model selection

TorchTitan cannot infer an architecture from a HuggingFace config. Set `torchtitan_config.model_name` (a module under `torchtitan.models`) and `torchtitan_config.flavor` to match `model.path`, e.g. `qwen3` / `0.6B` for `Qwen/Qwen3-0.6B`.

## Environment

No SkyRL extra installs TorchTitan. TorchTitan `main` needs a PyTorch nightly: on the `fsdp` extra's `torch==2.14.0`, `state_dict_adapter.to_hf` fails with `ImportError: cannot import name 'analyze_pipeline_activation_liveness' from 'torch.distributed.pipelining'`. TorchTitan's `scripts/install_rl_env.sh` shows how it layers a vLLM release on a nightly.

## Not supported

LoRA, a critic, sequence parallelism, tensor/pipeline/context parallelism, colocation (`colocate_all`, `colocate_policy_ref`), checkpoints and HuggingFace export, resume, sample-support replay, image inputs, SFT, and the Tinker API server.

## Tests

- CPU: `tests/backends/skyrl_train/workers/torchtitan/` and the `torchtitan` cases in `tests/train/test_config.py`. They use a stand-in decoder; TorchTitan's attention kernels do not run on CPU.
