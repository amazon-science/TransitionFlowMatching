## Transition Matching
This repository contains codebase for training and generating samples using [Transition Matching](https://arxiv.org/abs/2506.23589). 
For image generation, navigate to `./TM-Image` where we implement Transition Matching on [MAR](https://github.com/LTH14/mar) repository. 
Additionally, for video generation, navigate to `./TM-Video` where we borrow codebase from [Diffusion Forcing Transformer](https://github.com/kwsong0113/diffusion-forcing-transformer). 

### Setup

```bash
conda create python=3.10 -n tm
conda activate tm
pip install -r requirements.txt
```

## Image Generation


### Dataset and Models. 
Download [ImageNet](http://image-net.org/download) dataset, and place it in your `IMAGENET_PATH`. 
You can download the pretrained VAE, run `download_pretrained_vae()` in `download.py`. 


### (Optional) Caching VAE Latents

Given that our data augmentation consists of simple center cropping and random flipping, 
the VAE latents can be pre-computed and saved to `CACHED_PATH` to save computations during MAR training:

```bash
torchrun --nproc_per_node=8 --nnodes=1 --node_rank=0 \
main_cache.py \
--img_size 256 --vae_path pretrained_models/vae/kl16.ckpt --vae_embed_dim 16 \
--batch_size 128 \
--data_path ${IMAGENET_PATH} --cached_path ${CACHED_PATH}
```

### Training
```bash
export NODE_RANK=0
export MASTER_ADDR=compute1c-st-p4der-2
export MASTER_PORT=29500

torchrun --nproc_per_node={$N_GPU} --nnodes={$NNODES} \
  --node_rank=${NODE_RANK} --master_addr=${MASTER_ADDR} --master_port=${MASTER_PORT} \
  main_mar.py --img_size 256 --vae_path pretrained_models/vae/kl16.ckpt --vae_embed_dim 16 --vae_stride 16 --patch_size 1   --model {$MODEL} --diffloss_d {$DIFF_DEPTH} --diffloss_w {$DIFF_CH}   --epochs {$EPOCHS} --warmup_epochs 100 --batch_size 128 --diffusion_batch_mul 1   --output_dir {$OUTPUT_DIR}   --use_cached --cached_path ./dataset/imagenet_10k/latent --save_last_freq 100  --blr 1.0e-4 --lr 0.0005 --T {$T}
```

* `N_GPU`: Number of gpus in a node
* `NNODES`: Number of nodes for training 
* `MODEL`: Model type. Choice of `mar_large`, `fm_large`, `dtm_large`. 
* `DIFF_DEPTH` and `DIFF_CH`: Number of layers and channel size for diffusion head module. Default 6, 1024. 
* `EPOCHS`: Number of traning epochs. Default 500.
* `OUTPUT_DIR`: Output directory 
* `T`: Discretized steps for TM. Default to 128. 


### Inference and Evaluation
```bash
torchrun --nproc_per_node=8 --nnodes=1 main_mar.py \
--model {$MODEL} --diffloss_d {$DIFF_DEPTH} --diffloss_w {$DIFF_CH}\
--eval_bsz 128 --num_images 50000 --cfg 4.0 --cfg_schedule constant --temperature 1.0 \
--data_path ./dataset/imagenet_10k --evaluate \
--output_dir {$OUTPUT_DIR} --resume {$CKPT_PATH/checkpoint-400.pth} \
--num_iter {$NUM_ITER} --num_sampling_steps ${NUM_SAMPLING_STEP} --T {$T}
```

* `CKPT_PATH`: Checkpoint path to load the model. 
* `NUM_ITER`: Number of backbone model sampling steps (N)
* `NUM_SAMPLING_STEP`: Number of flow head sampling steps (S)


## Video Generation

Video generation codebase is provided in `./TM-Video`. 


#### (Optional) Connect to Weights & Biases:
We use Weights & Biases for logging. [Sign up](https://wandb.ai/login?signup=true) if you don't have an account, and *modify `wandb.entity` in `config.yaml` to your user/organization name*.

### Training 
```bash 
python -m main +name={TRAIN_RUNNAME} dataset=kinetics_600 algorithm=token_video experiment=video_generation @DiT/token_XL
```

### Inference and Evaluation 
```bash 
python -m main +name={EVAL_RUNNAME} experiment.ema.enable=True dataset.context_length=1 algorithm.backbone.num_sampling_steps={$NUM_SAMPLING_STEPS} algorithm.diffusion.sampling_timesteps={$SAMPLING_TIMESTEPS} dataset=kinetics_600 algorithm=token_video experiment=video_generation @DiT/token_XL 'experiment.tasks=[validation]' experiment.validation.batch_size=50 dataset.num_eval_videos=50000 'algorithm.logging.metrics=[fvd, vbench, is, fid, lpips, mse, ssim, psnr]'  load={$CKPT}
```

* `dataset.context_length`: GT frame provided for context 
* `algorithm.diffusion.sampling_timesteps`: TM backbone sampling step (N) 
* `algorithm.backbone.num_sampling_steps`: TM flow head sampling step (S)
* `load`: Checkpoint file to load. 


### Acknowledgements
The codebase largely depends on the previous work [MAR](https://github.com/LTH14/mar). We appreciate the authors for releasing the codebase. 

For video generation, the repo is using [Boyuan Chen](https://boyuan.space/)'s research template [repo](https://github.com/buoyancy99/research-template). By its license, we just ask you to keep the above sentence and links in `README.md` and the `LICENSE` file to credit the author. 


### Citations
If you find this repository useful, please consider citing us. 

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

## Security

See [CONTRIBUTING](CONTRIBUTING.md#security-issue-notifications) for more information.

## License

This project is licensed under the Apache-2.0 License.
