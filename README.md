<div align="center">
<h1>Coarse-to-Refine</h1>
<h3>Trajectory Self-Refinement in Single Autoregressive Pass for Driving VLA</h3>
</div>

## News

- 🤗 **December 2026** · The navtrain and SimScale RL checkpoints and their training annotations are on Hugging Face.
  <br>
  [![Hugging Face models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-yellow)](https://huggingface.co/MashiroLn/Coarse2Refine) [![Training annotations](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Annotations-yellow)](https://huggingface.co/MashiroLn/Coarse2Refine/tree/main/annotations)
- 🎉 **Coarse-to-Refine**, the successor to [Curious-VLA](https://github.com/Mashiroln/curious_vla), has been accepted to **NeurIPS 2026**.
  <br>
  [![NeurIPS 2026](https://img.shields.io/badge/NeurIPS_2026-Poster-blue)](https://neurips.cc/virtual/2026/loc/sydney/poster/154559) [![Code license](https://img.shields.io/badge/Code_License-Apache_2.0-green)](LICENSE)

## Release

- [x] [Paper](https://neurips.cc/virtual/2026/loc/sydney/poster/154559)
- [x] [RL checkpoints](https://huggingface.co/MashiroLn/Coarse2Refine) and [coarse-to-refined trajectory annotations](https://huggingface.co/MashiroLn/Coarse2Refine/tree/main/annotations)
- [x] [NAVSIM evaluation](scripts/eval_c2r.sh) and [single-machine rollout inference](scripts/rollout.py)
- [x] [RL training recipes](scripts/train_c2r_rl.sh) and [grouped reward server](navsim_eval/navsim/planning/script/ray_scorer/ray_scorer_rpc_server.py)

## Overview

<div align="center">
<img src="assets/method_overview.png" width="95%" alt="Coarse trajectory, refinement reasoning and final trajectory in one autoregressive pass, with the supervised and reinforcement learning stages.">
</div>

## Abstract

Coarse-to-Refine (C2R) gives a driving VLA a concrete trajectory to reason about. From one front-camera image, a driving command and recent ego poses, the model drafts a trajectory, explains how the scene calls for an adjustment, and generates eight refined waypoints in the same autoregressive pass. During supervised training, a warmup policy proposes trajectories and the NAVSIM scorer selects refinement targets. During RL, the scorer evaluates the final trajectory.

## Results

Planning results from Tables 1–3 of the [paper](https://neurips.cc/virtual/2026/loc/sydney/poster/154559).

| Training data | Test-time scorer | NAVSIM v1 NavTest PDMS | NAVSIM v2 NavTest EPDMS / EPDMS† | NavHard EPDMS |
|:---|:---|:---:|:---:|:---:|
| navtrain | — | **92.1** | **87.2 / 90.4** | **34.0** |
| navtrain + SimScale | — | — | — | **42.8** |
| navtrain + SimScale | DrivoR | — | — | **49.6** |

† EPDMS evaluated with the NAVSIM v2 metric correction.

## Model Zoo

| Model | Backbone | RL checkpoint | Training annotations |
|:---|:---|:---:|:---:|
| C2R navtrain | Qwen3-VL-4B | [Hugging Face](https://huggingface.co/MashiroLn/Coarse2Refine/tree/main/navtrain) | [103,259 examples](https://huggingface.co/MashiroLn/Coarse2Refine/blob/main/annotations/navtrain.json) |
| C2R navtrain + SimScale | Qwen3-VL-4B | [Hugging Face](https://huggingface.co/MashiroLn/Coarse2Refine/tree/main/simscale) | [204,393 examples](https://huggingface.co/MashiroLn/Coarse2Refine/blob/main/annotations/simscale.json) |

## Getting Started

Follow the [environment and NAVSIM data setup](docs/quick_start.md#environment-setup). Download a checkpoint and its annotation JSON from the Model Zoo above. Set `CHECKPOINT` to the local checkpoint directory, `ANNOTATIONS` to the JSON file and `MEDIA_ROOT` to the image root used by its relative paths.

### Inference and evaluation

In the `curious` environment, start one vLLM replica per GPU.

```bash
CUDA_VISIBLE_DEVICES=0,1 bash scripts/serve_c2r.sh "$CHECKPOINT" "$MEDIA_ROOT"
```

In a second shell, sample four completions per input. Rerunning the command resumes the same output file.

```bash
python scripts/rollout.py "$ANNOTATIONS" rollout.jsonl --media-root "$MEDIA_ROOT" --num-servers 2 --samples 4
```

For NAVSIM evaluation, use the `navsim` environment and the navtest metric cache. Pass the variant matching your checkpoint. The agent decodes `navtrain` outputs using per-waypoint statistics. The joint `simscale` checkpoint outputs metres and radians directly.

```bash
C2R_SERVERS=http://127.0.0.1:8192/v1,http://127.0.0.1:8193/v1 \
  bash scripts/eval_c2r.sh navtrain "$NAVTEST_CACHE"
```

### Reinforcement learning

Start the reward server in the `navsim` environment. For joint training, set `CACHE_PATH_NAVTRAIN` for navtrain scenes and `CACHE_PATH_0`, `CACHE_PATH_1`, … for the SimScale splits.

```bash
CACHE_PATH="$TRAIN_CACHE" PYTHONPATH=navsim_eval python -m navsim.planning.script.ray_scorer.ray_scorer_rpc_server
```

In the `curious` environment, prepare the split using one held-out scene token per line. Supply an SFT checkpoint matching the recipe. The navtrain recipe uses segment-weighted SAPO and the joint SimScale recipe uses GRPO.

```bash
python scripts/prepare_c2r_rl.py "$ANNOTATIONS" validation_tokens.txt rl_data
bash scripts/train_c2r_rl.sh navtrain "$SFT_CHECKPOINT" rl_data "$MEDIA_ROOT"
```

## Citation

```bibtex
@inproceedings{chen2026coarsetorefine,
  title     = {{Coarse-to-Refine}: Trajectory Self-Refinement in Single Autoregressive Pass for Driving {VLA}},
  author    = {Canyu Chen and Yuguang Yang and Jianing Pang and Zhewen Tan and Cheng Chi and Chunyang Liu and Kehua Sheng and Linlin Yang and Xiaoyan Luo and Bo Zhang and Yan Wang and Baochang Zhang},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  url       = {https://neurips.cc/virtual/2026/loc/sydney/poster/154559}
}
```

## Acknowledgements

C2R builds on [Curious-VLA](https://github.com/Mashiroln/curious_vla), [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL), [NAVSIM](https://github.com/autonomousvision/navsim), [EasyR1](https://github.com/hiyouga/EasyR1) and [verl](https://github.com/verl-project/verl). The NAVSIM agent in Curious-VLA was inspired by [ReCogDrive](https://github.com/xiaomi-research/recogdrive).

## License

The C2R code is released under the [Apache License 2.0](LICENSE).
