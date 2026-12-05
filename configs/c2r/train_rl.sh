#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../EasyR1"
export PYTHONPATH="$PWD/../navsim_eval:$PWD${PYTHONPATH:+:$PYTHONPATH}"

exec python -m verl.trainer.main \
    config=examples/config_vla.yaml \
    data.train_files=/path/to/c2r_navtrain_rl@train data.val_files=/path/to/c2r_navtrain_rl@test \
    data.token_filter_file=/path/to/sample_tokens_navtrain.txt \
    data.format_prompt=null data.seed=42 data.max_response_length=3072 \
    data.rollout_batch_size=512 \
    algorithm.adv_estimator=grpo \
    worker.actor.model.model_path=/path/to/c2r_navtrain_sft_stage2 worker.actor.model.freeze_vision_tower=false \
    worker.actor.optim.lr=1.0e-6 worker.actor.loss_type=segment_sapo \
    worker.actor.tau_coarse=5.0 worker.actor.tau_exp=2.0 worker.actor.tau_future=1.0 \
    worker.actor.neg_ratio=1.05 \
    worker.actor.segment_weight_coarse=0.25 \
    worker.actor.segment_weight_exp=0.70 \
    worker.actor.segment_weight_future=1.60 \
    worker.rollout.tensor_parallel_size=1 worker.rollout.n=8 \
    "worker.reward.reward_function=$PWD/verl/utils/reward_score/navsim/coarse2refine.py:compute_score_fast" \
    worker.reward.reward_function_kwargs.variant=navtrain \
    trainer.experiment_name=c2r_navtrain trainer.n_gpus_per_node=8 \
    trainer.total_epochs=12 trainer.val_freq=5 trainer.save_freq=20 \
    "$@"
