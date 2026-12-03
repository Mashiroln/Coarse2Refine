#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 4 ]]; then
    echo "Usage: $0 {navtrain|simscale} SFT_CHECKPOINT RL_DATA_DIR MEDIA_ROOT [EasyR1 overrides ...]" >&2
    exit 2
fi
root=$(cd "$(dirname "$0")/.." && pwd)
variant=$1
model=$(realpath "$2")
data=$(realpath "$3")
media=$(realpath "$4")
shift 4
case "$variant" in
    navtrain)
        recipe=(worker.actor.loss_type=segment_sapo worker.actor.tau_coarse=5.0 worker.actor.tau_exp=2.0
                worker.actor.tau_future=1.0 worker.actor.neg_ratio=1.05 worker.actor.segment_weight_coarse=0.25
                worker.actor.segment_weight_exp=0.70 worker.actor.segment_weight_future=1.60
                data.rollout_batch_size=256 trainer.save_freq=20) ;;
    simscale)
        recipe=(worker.actor.loss_type=default data.rollout_batch_size=512 trainer.save_freq=10) ;;
    *) echo "Unknown checkpoint variant: $variant" >&2; exit 2 ;;
esac
export PYTHONPATH="$root/navsim_eval:$root/EasyR1${PYTHONPATH:+:$PYTHONPATH}"
gpu_count=$(python -c 'import torch; print(torch.cuda.device_count())')
cd "$root/EasyR1"
exec python -m verl.trainer.main config=examples/config_vla.yaml \
    "data.train_files=$data@train" "data.val_files=$data@test" "data.image_dir=$media" \
    data.format_prompt=null data.max_response_length=3072 worker.actor.model.freeze_vision_tower=false \
    "worker.actor.model.model_path=$model" algorithm.adv_estimator=grpo \
    worker.rollout.tensor_parallel_size=1 worker.rollout.n=16 \
    "worker.reward.reward_function=$PWD/verl/utils/reward_score/navsim/coarse2refine.py:compute_score_fast" \
    "worker.reward.reward_function_kwargs.variant=$variant" "trainer.experiment_name=c2r_$variant" \
    "trainer.n_gpus_per_node=$gpu_count" trainer.total_epochs=35 trainer.val_freq=5 "${recipe[@]}" "$@"
