# Demystifying Transition Matching

This repository contains the official implementation of **[Demystifying Transition Matching: When and Why It Can Beat Flow Matching](https://arxiv.org/abs/2510.17991)**, accepted to the Twenty-Ninth Annual Conference on Artificial Intelligence and Statistics (AISTATS), 2026.

Flow Matching (FM) underpins many state-of-the-art generative models, yet Transition Matching (TM) can achieve higher sample quality with fewer steps. We answer *when* and *why*: for unimodal Gaussian targets, TM attains strictly lower KL divergence than FM at any finite step count, because its stochastic latent updates preserve target covariance that deterministic FM underestimates. For Gaussian mixtures with well-separated modes, the distribution is approximately locally unimodal within each component, and TM retains this advantage — explaining its strong performance in multimodal settings.

<p align="center">
  <img src="images/unimodal_approximation.png" width="70%" />
</p>

These theoretical gains translate to practice. Across image and video generation benchmarks, TM consistently achieves better quality under the same or lower compute budgets, reaching competitive or superior performance with fewer sampling steps.

<p align="center">
  <img src="images/image_is_pareto.png" width="35%" />
  <img src="images/image_FID_vs_time.png" width="35%" />
  <br>
  <em>Class-Conditioned Image Generation</em>
</p>

<p align="center">
  <img src="images/video_FVD_vs_time_v2.png" width="35%" />
  <br>
  <em>Frame-Conditioned Video Generation</em>
</p>

For detailed theoretical analysis and additional experiments, see the [full paper](https://arxiv.org/abs/2510.17991).

---

## 📋 Table of Contents

- [Demystifying Transition Matching](#demystifying-transition-matching)
  - [📋 Table of Contents](#-table-of-contents)
  - [📁 Project Structure](#-project-structure)
  - [🔧 Setup](#-setup)
    - [Prerequisites](#prerequisites)
    - [Installation](#installation)
  - [🖼️ Image Generation (TM-Image)](#️-image-generation-tm-image)
    - [Available Models](#available-models)
    - [Dataset \& Pretrained Models](#dataset--pretrained-models)
    - [💾 (Optional) Caching VAE Latents](#-optional-caching-vae-latents)
    - [🏋️ Training](#️-training)
    - [📊 Inference \& Evaluation](#-inference--evaluation)
  - [🎬 Video Generation (TM-Video)](#-video-generation-tm-video)
    - [Supported Datasets](#supported-datasets)
    - [📡 (Optional) Connect to Weights \& Biases](#-optional-connect-to-weights--biases)
    - [🏋️ Training](#️-training-1)
    - [📊 Inference \& Evaluation](#-inference--evaluation-1)
  - [📏 Evaluation Metrics](#-evaluation-metrics)
  - [🙏 Acknowledgements](#-acknowledgements)
  - [📄 Citations](#-citations)
  - [🔒 Security](#-security)
  - [⚖️ License](#️-license)

---

## 📁 Project Structure

```
TransitionFlowMatching/
├── TM-Image/                        # Image generation module
│   ├── main_mar.py                  # Training & inference entry point
│   ├── main_cache.py                # VAE latent caching
│   ├── engine_mar.py                # Training & evaluation engine
│   ├── models/
│   │   ├── mar.py                   # MAR backbone
│   │   ├── dtm.py                   # Discrete Transition Matching
│   │   ├── ar_backbone.py           # Causal autoregressive backbone
│   │   ├── diffloss.py              # Diffusion head
│   │   └── vae.py                   # VAE architecture
│   ├── diffusion/                   # Gaussian diffusion utilities
│   ├── util/                        # Data loading, LR scheduling, misc
│   └── fid_stats/                   # Pre-computed FID statistics
│
├── TM-Video/                        # Video generation module
│   ├── main.py                      # Hydra-based entry point
│   ├── algorithms/
│   │   ├── dfot/                    # Diffusion Forcing Transformer
│   │   ├── vae/                     # Video/image VAE
│   │   └── common/                  # Shared components & metrics
│   ├── configurations/              # Hydra YAML configs
│   │   ├── algorithm/               # Model configs (token_video, etc.)
│   │   ├── dataset/                 # Dataset configs (Kinetics-600, etc.)
│   │   ├── experiment/              # Experiment configs
│   │   └── shortcut/                # Pre-built configs (@DiT/token_XL)
│   ├── datasets/                    # Dataset implementations
│   ├── experiments/                 # Training/evaluation scripts
│   └── utils/                       # Checkpointing, W&B, distributed
│
├── requirements.txt
├── LICENSE
├── CODE_OF_CONDUCT.md
└── CONTRIBUTING.md
```

---

## 🔧 Setup

### Prerequisites

- Python 3.10
- CUDA-compatible GPU(s)
- [Conda](https://docs.conda.io/en/latest/) package manager

### Installation

```bash
conda create python=3.10 -n tm
conda activate tm
pip install -r requirements.txt
```

---

## 🖼️ Image Generation (TM-Image)

Navigate to `./TM-Image` for the image generation module, built on top of [MAR (Masked Autoregressive Representation)](https://github.com/LTH14/mar).

### Available Models

| Model | Description |
|-------|-------------|
| `mar_large` | MAR backbone (large) |
| `dtm_large` | Discrete Transition Matching (large) |
| `fm_large` | Flow Matching baseline (large) |

### Dataset & Pretrained Models

1. Download the [ImageNet](http://image-net.org/download) dataset and place it in your `IMAGENET_PATH`.
2. Download the pretrained VAE by running `download_pretrained_vae()` in `download.py`.

### 💾 (Optional) Caching VAE Latents

Since data augmentation only involves center cropping and random flipping, VAE latents can be pre-computed to speed up training:

```bash
torchrun --nproc_per_node=8 --nnodes=1 --node_rank=0 \
  main_cache.py \
  --img_size 256 --vae_path pretrained_models/vae/kl16.ckpt --vae_embed_dim 16 \
  --batch_size 128 \
  --data_path ${IMAGENET_PATH} --cached_path ${CACHED_PATH}
```

### 🏋️ Training

```bash
export NODE_RANK=0
export MASTER_ADDR=<your_master_address>
export MASTER_PORT=29500

torchrun --nproc_per_node=${N_GPU} --nnodes=${NNODES} \
  --node_rank=${NODE_RANK} --master_addr=${MASTER_ADDR} --master_port=${MASTER_PORT} \
  main_mar.py \
  --img_size 256 \
  --vae_path pretrained_models/vae/kl16.ckpt --vae_embed_dim 16 --vae_stride 16 --patch_size 1 \
  --model ${MODEL} --diffloss_d ${DIFF_DEPTH} --diffloss_w ${DIFF_CH} \
  --epochs ${EPOCHS} --warmup_epochs 100 --batch_size 128 --diffusion_batch_mul 1 \
  --output_dir ${OUTPUT_DIR} \
  --use_cached --cached_path ${CACHED_PATH} --save_last_freq 100 \
  --blr 1.0e-4 --lr 0.0005 --T ${T}
```

**Key arguments:**

| Argument | Description | Default |
|----------|-------------|---------|
| `N_GPU` | Number of GPUs per node | — |
| `NNODES` | Number of nodes | — |
| `MODEL` | Model type (`mar_large`, `fm_large`, `dtm_large`) | — |
| `DIFF_DEPTH` | Diffusion head depth | 6 |
| `DIFF_CH` | Diffusion head channel size | 1024 |
| `EPOCHS` | Training epochs | 500 |
| `T` | Discretized steps for TM | 128 |

### 📊 Inference & Evaluation

```bash
torchrun --nproc_per_node=8 --nnodes=1 main_mar.py \
  --model ${MODEL} --diffloss_d ${DIFF_DEPTH} --diffloss_w ${DIFF_CH} \
  --eval_bsz 128 --num_images 50000 \
  --cfg 4.0 --cfg_schedule constant --temperature 1.0 \
  --data_path ./dataset/imagenet_10k --evaluate \
  --output_dir ${OUTPUT_DIR} --resume ${CKPT_PATH}/checkpoint-400.pth \
  --num_iter ${NUM_ITER} --num_sampling_steps ${NUM_SAMPLING_STEP} --T ${T}
```

| Argument | Description |
|----------|-------------|
| `CKPT_PATH` | Path to model checkpoint |
| `NUM_ITER` | Backbone sampling steps (N) |
| `NUM_SAMPLING_STEP` | Flow head sampling steps (S) |

---

## 🎬 Video Generation (TM-Video)

Navigate to `./TM-Video` for the video generation module, built on top of [Diffusion Forcing Transformer](https://github.com/kwsong0113/diffusion-forcing-transformer). Configuration is managed via [Hydra](https://hydra.cc/).

### Supported Datasets

| Dataset | Config key |
|---------|------------|
| Kinetics-600 | `kinetics_600` |
| RealEstate10K | `realestate10k` |
| Minecraft | `minecraft` |

### 📡 (Optional) Connect to Weights & Biases

We use [Weights & Biases](https://wandb.ai/) for experiment tracking. [Sign up](https://wandb.ai/login?signup=true) if you don't have an account, and modify `wandb.entity` in `config.yaml` to your user/organization name.

### 🏋️ Training

```bash
python -m main +name=${TRAIN_RUNNAME} \
  dataset=kinetics_600 \
  algorithm=token_video \
  experiment=video_generation \
  @DiT/token_XL
```

### 📊 Inference & Evaluation

```bash
python -m main +name=${EVAL_RUNNAME} \
  experiment.ema.enable=True \
  dataset.context_length=1 \
  algorithm.backbone.num_sampling_steps=${NUM_SAMPLING_STEPS} \
  algorithm.diffusion.sampling_timesteps=${SAMPLING_TIMESTEPS} \
  dataset=kinetics_600 \
  algorithm=token_video \
  experiment=video_generation \
  @DiT/token_XL \
  'experiment.tasks=[validation]' \
  experiment.validation.batch_size=50 \
  dataset.num_eval_videos=50000 \
  'algorithm.logging.metrics=[fvd, vbench, is, fid, lpips, mse, ssim, psnr]' \
  load=${CKPT}
```

| Argument | Description |
|----------|-------------|
| `dataset.context_length` | Number of ground-truth frames for context |
| `algorithm.diffusion.sampling_timesteps` | TM backbone sampling steps (N) |
| `algorithm.backbone.num_sampling_steps` | TM flow head sampling steps (S) |
| `load` | Checkpoint file to load |

---

## 📏 Evaluation Metrics

| Metric | Domain | Description |
|--------|--------|-------------|
| FID | Image / Video | Frechet Inception Distance |
| IS | Image / Video | Inception Score |
| FVD | Video | Frechet Video Distance |
| VBench | Video | Comprehensive video quality assessment |
| LPIPS | Video | Learned Perceptual Image Patch Similarity |
| MSE | Video | Mean Squared Error |
| SSIM | Video | Structural Similarity Index |
| PSNR | Video | Peak Signal-to-Noise Ratio |

---

## 🙏 Acknowledgements

The image generation codebase is built upon [MAR](https://github.com/LTH14/mar). We appreciate the authors for releasing their code.

For video generation, the repo uses [Boyuan Chen](https://boyuan.space/)'s research template [repo](https://github.com/buoyancy99/research-template). By its license, we ask you to keep this attribution in `README.md` and the `LICENSE` file to credit the author.

---

## 📄 Citations

If you find this repository useful, please consider citing:

```bibtex
@article{kim2025demystifying,
  title={Demystifying Transition Matching: When and Why It Can Beat Flow Matching},
  author={Kim, Jaihoon and Saha, Rajarshi and Sung, Minhyuk and Park, Youngsuk},
  journal={arXiv preprint arXiv:2510.17991},
  year={2025}
}

@article{li2024autoregressive,
  title={Autoregressive Image Generation without Vector Quantization},
  author={Li, Tianhong and Tian, Yonglong and Li, He and Deng, Mingyang and He, Kaiming},
  journal={arXiv preprint arXiv:2406.11838},
  year={2024}
}

@misc{song2025historyguidedvideodiffusion,
  title={History-Guided Video Diffusion}, 
  author={Kiwhan Song and Boyuan Chen and Max Simchowitz and Yilun Du and Russ Tedrake and Vincent Sitzmann},
  year={2025},
  eprint={2502.06764},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/abs/2502.06764}, 
}
```

---

## 🔒 Security

See [CONTRIBUTING](CONTRIBUTING.md#security-issue-notifications) for more information.

## ⚖️ License

This project is licensed under the Apache-2.0 License.
