#!/bin/bash

export N_GPUS=8
ray stop --force && ray start --head --include-dashboard=True
export BASE_MODEL=""
export DATA_DIR="./graph/data"
export ROLLOUT_TP_SIZE=4
export EXPERIMENT_NAME=grpo-normal-new
export VLLM_ATTENTION_BACKEND=XFORMERS
export WANDB_API_KEY=
export DEFALUT_LOCAL_DIR="./outputs/grpo-normal-new"

bash ./scripts/train_tiny_zero_a100_grpo.sh