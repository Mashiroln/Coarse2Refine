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

- [x] [Paper](https://arxiv.org/abs/2612.04922)
- [x] [RL checkpoints](https://huggingface.co/MashiroLn/Coarse2Refine) and [coarse-to-refined trajectory annotations](https://huggingface.co/MashiroLn/Coarse2Refine/tree/main/annotations)
- [x] [NAVSIM evaluation](scripts/eval_c2r.sh) and [single-machine rollout inference](scripts/rollout.py)
- [x] [RL training recipes](scripts/train_c2r_rl.sh) and [Ray RPC reward server](navsim_eval/navsim/planning/script/ray_scorer)

## Overview

<div align="center">
<img src="assets/method_overview.png" width="95%" alt="Coarse trajectory, refinement reasoning and final trajectory in one autoregressive pass, with the supervised and reinforcement learning stages.">
</div>

## Abstract

Coarse-to-Refine (C2R) gives a driving VLA a concrete trajectory to reason about. From one front-camera image, a driving command and recent ego poses, the model drafts a trajectory, explains how the scene calls for an adjustment, and generates eight refined waypoints in the same autoregressive pass. During supervised training, a warmup policy proposes trajectories and the NAVSIM scorer selects refinement targets. During RL, the scorer evaluates the final trajectory.

## Results

### Table 1. NAVSIM v1 NavTest

In the Sensors column, C denotes a camera view and L denotes LiDAR. ⋆ denotes concurrent work. Tables 1 and 2 mark the best result in **bold** and the runner-up with an <ins>underline</ins>.

| Method | Base model | Sensors | NC ↑ | DAC ↑ | EP ↑ | TTC ↑ | C ↑ | PDMS ↑ |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| UniAD | — | 6×C | 97.7 | 92.8 | 79.2 | 92.8 | 100.0 | 84.0 |
| DiffusionDrive | — | 3×C+L | 98.2 | 96.2 | 82.2 | 94.7 | 100.0 | 88.1 |
| WoTE | — | 3×C+L | 98.5 | 96.8 | 81.9 | 94.4 | 99.9 | 88.3 |
| DiffusionDriveV2 | — | 3×C+L | 98.3 | 97.9 | 87.5 | 94.8 | 99.9 | 91.2 |
| ImagiDrive-S | InternVL2.5-4B | 1×C | 98.6 | 96.2 | 80.5 | 94.5 | 100.0 | 87.4 |
| DriveVLA-W0 | Emu3-8B | 1×C | 98.7 | **99.1** | 83.3 | 95.3 | 99.3 | 90.2 |
| ReCogDrive | InternVL3-8B | 3×C | 97.9 | 97.3 | 87.3 | 94.9 | 100.0 | 90.8 |
| DriveFine⋆ | LLaDA-8B | 1×C | <ins>98.8</ins> | <ins>98.6</ins> | 86.9 | 96.2 | 100.0 | <ins>91.8</ins> |
| AutoVLA | Qwen2.5-VL-3B | 3×C | 98.4 | 95.6 | 81.9 | **98.0** | 99.9 | 89.1 |
| AutoDrive-R² | Qwen2.5-VL-7B | 1×C | 98.5 | 95.9 | 82.7 | 95.4 | 100.0 | 89.1 |
| AdaThinkDrive | InternVL3-8B | 1×C | 98.4 | 97.8 | 84.4 | 95.2 | 100.0 | 90.3 |
| Curious-VLA⋆ | Qwen2.5-VL-3B | 1×C | 98.4 | 96.9 | <ins>88.5</ins> | <ins>97.9</ins> | 98.1 | 90.3 |
| ELF-VLA⋆ | InternVL3-8B | 1×C | **98.9** | 98.1 | 85.3 | 96.0 | 100.0 | 91.0 |
| NoRD | Qwen2.5-VL-3B | 1×C | 97.6 | 94.9 | 79.3 | 93.5 | 100.0 | 85.6 |
| OneDrive⋆ | InternVL3-2B | 6×C | 98.4 | 95.2 | 81.1 | 94.9 | 100.0 | 86.8 |
| LaST-VLA⋆ | InternVL3-8B | 1×C | 98.7 | 97.9 | 86.8 | 95.6 | 100.0 | 91.3 |
| FLARE | Qwen3-VL-4B | 1×C | 98.5 | 98.4 | 86.0 | 96.0 | 100.0 | 91.4 |
| Prefix Reasoning (baseline) | Qwen3-VL-4B | 1×C | 97.8 | 95.1 | 80.4 | 94.5 | 100.0 | 86.5 |
| **Coarse-to-Refine (C2R)** | Qwen3-VL-4B | 1×C | <ins>98.8</ins> | 97.9 | **89.0** | 95.4 | 100.0 | **92.1** |

### Table 2. NAVSIM v2 NavTest

† marks EPDMS evaluated with the metric correction released by the NAVSIM v2 authors.

| Method | NC ↑ | DAC ↑ | DDC ↑ | TLC ↑ | EP ↑ | TTC ↑ | LK ↑ | C ↑ | EC ↑ | EPDMS ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Human GT | 100.0 | 100.0 | 99.8 | 100.0 | 87.4 | 100.0 | 100.0 | 98.1 | 100.0 | 90.3 (†95.5) |
| TransFuser | 96.9 | 89.9 | 97.8 | 99.7 | 87.1 | 95.4 | 92.7 | <ins>98.3</ins> | 87.2 | 76.7 |
| DriveSuprim | 97.5 | 96.5 | <ins>99.4</ins> | 99.6 | 88.4 | 96.6 | 95.5 | <ins>98.3</ins> | 77.0 | 83.1 |
| DiffusionDrive | 98.2 | 95.9 | <ins>99.4</ins> | 99.8 | 87.5 | 97.3 | 96.8 | <ins>98.3</ins> | <ins>87.7</ins> | 84.5 |
| DiffusionDriveV2 | 97.7 | 96.6 | 99.2 | 99.8 | 88.9 | 97.2 | 96.0 | 97.8 | **91.0** | 85.5 |
| ReCogDrive | 98.3 | 95.2 | **99.5** | 99.8 | 87.1 | 97.5 | 96.6 | <ins>98.3</ins> | 86.5 | 83.6 |
| Curious-VLA⋆ | 98.4 | 96.9 | 99.2 | 99.8 | 88.5 | 97.9 | <ins>96.9</ins> | 98.1 | 81.5 | 85.3 |
| DriveVLA-W0 | **99.0** | **98.4** | 99.3 | **99.9** | 87.0 | 97.8 | 93.2 | 97.9 | 58.9 | 86.5 |
| FLARE | 98.8 | 96.6 | **99.5** | **99.9** | 87.9 | <ins>98.2</ins> | 95.8 | **98.4** | 87.5 | 86.3 |
| DriveFine⋆ | 98.7 | 97.3 | 98.8 | 99.8 | 88.2 | 97.8 | **97.7** | **98.4** | 84.7 | <ins>87.1</ins> (†<ins>89.7</ins>) |
| LaST-VLA⋆ | 98.7 | <ins>97.9</ins> | 99.2 | 99.7 | <ins>90.3</ins> | <ins>98.2</ins> | 96.6 | <ins>98.3</ins> | 86.3 | <ins>87.1</ins> |
| **Coarse-to-Refine (C2R)** | <ins>98.9</ins> | <ins>97.9</ins> | 99.0 | **99.9** | **91.1** | **98.3** | 96.4 | <ins>98.3</ins> | 83.2 | **87.2** (†**90.4**) |

### Table 3. NavHard

Stage 1 and Stage 2 are shown on successive lines within each method. Final is the two-stage EPDMS. ‡ denotes a VLA-based method.

| Method | Extra data | Stage | NC | DAC | EP | TTC | HC | EPDMS ↑ | Final ↑ |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PDM-Closed(Privilege) | — | 1<br>2 | 94.4<br>88.1 | 98.8<br>90.6 | 100.0<br>100.0 | 93.5<br>83.1 | 97.7<br>91.5 | —<br>— | 51.3 |
| **Coarse-to-Refine‡** (Scorer) | +SimScale | 1<br>2 | 98.4<br>93.1 | 96.9<br>86.7 | 83.2<br>80.8 | 98.4<br>90.1 | 97.8<br>95.6 | 84.5<br>58.8 | <ins>49.6</ins> |
| DiffusionDrive | — | 1<br>2 | 96.8<br>80.1 | 86.0<br>72.8 | 84.0<br>85.9 | 95.8<br>76.6 | 97.6<br>96.3 | 66.7<br>40.5 | — |
| GuideFlow | — | 1<br>2 | 96.6<br>**87.3** | 80.5<br>**76.7** | 82.3<br>84.3 | 94.9<br>**85.1** | 97.7<br>93.1 | 54.9<br>**47.9** | 27.1 |
| ReCogDrive‡ | — | 1<br>2 | 97.1<br>78.2 | 80.2<br>69.3 | 83.6<br>86.6 | 95.3<br>73.9 | 97.6<br>96.4 | 68.9<br>37.8 | — |
| DriveFine‡⋆ | — | 1<br>2 | **97.6**<br>82.1 | 90.0<br>71.3 | 84.9<br>88.1 | **96.7**<br>74.3 | 97.6<br>**96.8** | 74.4<br>41.0 | — |
| Curious-VLA‡⋆ | — | 1<br>2 | 95.6<br>79.5 | 86.4<br>71.0 | 85.3<br>89.5 | 94.2<br>76.2 | **97.8**<br>95.7 | 67.8<br>39.4 | 27.6 |
| **Coarse-to-Refine‡** | — | 1<br>2 | 97.4<br>79.7 | **90.9**<br>71.7 | **87.6**<br>**92.5** | 96.0<br>75.5 | **97.8**<br>94.8 | **80.1**<br>41.6 | **34.0** |
| LTF | +SimScale | 1<br>2 | 98.0<br>83.0 | 84.4<br>69.4 | 83.6<br>**91.4** | **97.8**<br>78.1 | **97.8**<br>**95.2** | 67.5<br>42.4 | 30.2 |
| DiffusionDrive | +SimScale | 1<br>2 | 97.1<br>81.6 | 90.9<br>69.3 | 83.8<br>90.3 | 96.0<br>76.9 | 97.6<br>94.9 | 71.5<br>43.5 | 32.8 |
| RAP-DINO | +500k raster | 1<br>2 | 97.1<br>83.2 | **94.4**<br>**83.9** | 83.9<br>86.9 | 96.9<br>80.4 | 96.4<br>**95.2** | —<br>— | 39.6 |
| **Coarse-to-Refine‡** | +SimScale | 1<br>2 | **98.2**<br>**90.7** | 92.7<br>81.9 | **85.2**<br>86.9 | 97.3<br>**87.3** | **97.8**<br>**95.2** | **80.9**<br>**53.3** | **42.8** |

[Tables 1–3 in the paper](https://arxiv.org/abs/2612.04922)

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
@misc{chen2026coarsetorefinetrajectoryselfrefinementsingle,
      title={Coarse-to-Refine: Trajectory Self-Refinement in Single Autoregressive Pass for Driving VLA},
      author={Canyu Chen and Yuguang Yang and Jianing Pang and Zhewen Tan and Cheng Chi and Chunyang Liu and Kehua Sheng and Linlin Yang and Xiaoyan Luo and Bo Zhang and Yan Wang and Baochang Zhang},
      year={2026},
      eprint={2612.04922},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.04922},
}
```

## Acknowledgements

C2R builds on [Curious-VLA](https://github.com/Mashiroln/curious_vla), [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL), [NAVSIM](https://github.com/autonomousvision/navsim), [EasyR1](https://github.com/hiyouga/EasyR1) and [verl](https://github.com/verl-project/verl). The NAVSIM agent in Curious-VLA was inspired by [ReCogDrive](https://github.com/xiaomi-research/recogdrive).

## License

The C2R code is released under the [Apache License 2.0](LICENSE).
