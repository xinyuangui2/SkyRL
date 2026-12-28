set -x

# GRPO training for Qwen3-0.6B on GSM8K with the TorchTitan backend, on 8 GPUs:
# 4 for the TorchTitan trainer and 4 for vLLM.
#
# No SkyRL extra installs TorchTitan. Run this from an environment that has the `fsdp` extra's
# packages, TorchTitan, and the PyTorch nightly TorchTitan needs; see
# .agents/docs/backends/torchtitan.md.
#
# uv run examples/train/gsm8k/gsm8k_dataset.py --output_dir $HOME/data/gsm8k
# export WANDB_API_KEY=<your_key_here>
# bash examples/train/training_backends/torchtitan/run_torchtitan.sh

: "${DATA_DIR:="$HOME/data/gsm8k"}"
: "${LOGGER:=wandb}" # change to "console" to print to stdout

python -m skyrl.train.entrypoints.main_base \
  trainer.algorithm.advantage_estimator="grpo" \
  data.train_data="['$DATA_DIR/train.parquet']" \
  data.val_data="['$DATA_DIR/validation.parquet']" \
  trainer.policy.model.path="Qwen/Qwen3-0.6B" \
  trainer.strategy=torchtitan \
  trainer.policy.torchtitan_config.model_name=qwen3 \
  trainer.policy.torchtitan_config.flavor=0.6B \
  trainer.placement.colocate_all=false \
  trainer.placement.colocate_policy_ref=false \
  trainer.placement.policy_num_gpus_per_node=4 \
  generator.inference_engine.num_engines=4 \
  generator.inference_engine.tensor_parallel_size=1 \
  trainer.train_batch_size=256 \
  trainer.policy_mini_batch_size=256 \
  trainer.micro_train_batch_size_per_gpu=16 \
  trainer.micro_forward_batch_size_per_gpu=16 \
  trainer.max_prompt_length=512 \
  generator.sampling_params.max_generate_length=1024 \
  trainer.policy.optimizer_config.lr=1.0e-6 \
  trainer.algorithm.use_kl_loss=false \
  generator.inference_engine.backend=vllm \
  generator.inference_engine.run_engines_locally=true \
  generator.inference_engine.weight_sync_backend=nccl \
  generator.batched=true \
  environment.env_class=gsm8k \
  generator.n_samples_per_prompt=5 \
  generator.inference_engine.gpu_memory_utilization=0.8 \
  trainer.logger="$LOGGER" \
  trainer.project_name="gsm8k" \
  trainer.run_name="gsm8k_torchtitan" \
  trainer.resume_mode=null \
  trainer.ckpt_interval=-1 \
  trainer.hf_save_interval=-1 \
  trainer.eval_batch_size=1024 \
  trainer.eval_before_train=true \
  trainer.eval_interval=5 \
  $@
