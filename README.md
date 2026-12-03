# Coarse-to-Refine

Coarse-to-Refine generates a coarse trajectory, explains the refinement, and predicts eight final waypoints in a single autoregressive pass. This repository builds on [Curious-VLA](https://github.com/Mashiroln/curious_vla). [Paper](https://neurips.cc/virtual/2026/loc/sydney/poster/154559) · [RL checkpoints](https://huggingface.co/MashiroLn/Coarse2Refine)

## Inference

Follow the [environment and NAVSIM data setup](docs/quick_start.md). Set `CHECKPOINT` to a local `navtrain` or `simscale` checkpoint directory and `MEDIA_ROOT` to the image root used in the annotations. Start one vLLM replica per GPU in the `curious` environment.

```bash
CUDA_VISIBLE_DEVICES=0,1 bash scripts/serve_c2r.sh "$CHECKPOINT" "$MEDIA_ROOT"
```

From another shell, sample four completions per input. Rerunning the command fills missing samples in the same output file.

```bash
python scripts/rollout.py annotations.json rollout.jsonl --media-root "$MEDIA_ROOT" --num-servers 2 --samples 4
```

For NAVSIM evaluation, choose the variant matching the weights. The agent decodes navtrain outputs with per-waypoint statistics. SimScale outputs are already in metres and radians. With the servers running, use the `navsim` environment and a prepared navtest metric cache.

```bash
C2R_SERVERS=http://127.0.0.1:8192/v1,http://127.0.0.1:8193/v1 \
  bash scripts/eval_c2r.sh navtrain "$NAVTEST_CACHE"
```

## Reinforcement learning

Start the grouped reward server in the `navsim` environment. For joint training, set `CACHE_PATH_NAVTRAIN` for unsuffixed scenes and `CACHE_PATH_0`, `CACHE_PATH_1`, … for the corresponding SimScale splits.

```bash
CACHE_PATH="$TRAIN_CACHE" PYTHONPATH=navsim_eval python -m navsim.planning.script.ray_scorer.ray_scorer_rpc_server
```

In the `curious` environment, split annotations using a file with one held-out scene token per line. Start from an SFT checkpoint matching the selected recipe. The navtrain recipe uses segment-weighted SAPO and the SimScale recipe uses GRPO.

```bash
python scripts/prepare_c2r_rl.py annotations.json validation_tokens.txt rl_data
bash scripts/train_c2r_rl.sh navtrain "$SFT_CHECKPOINT" rl_data "$MEDIA_ROOT"
```
