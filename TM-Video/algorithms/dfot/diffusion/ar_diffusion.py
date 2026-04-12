# Original copyright 2025 Kiwhan Song. All rights reserved. 
# Modifications Copyright 2026 Amazon.com, Inc. or its affiliates. All Rights Reserved.
# at line 6 and 927, wrapped the added code with
# 2026: Amazon addition.

from typing import Optional, Callable, Literal
from collections import namedtuple
from omegaconf import DictConfig
from tqdm import tqdm
import torch
from torch import nn
from torch.nn import functional as F
import enum
from einops import rearrange, reduce

from ..backbones.tsm import AR
from ..backbones.tsm import DiffHead, DiTHead
from .noise_schedule import make_beta_schedule


class ModelMeanType(enum.Enum):
    """
    Which type of output the model predicts.
    """

    PREVIOUS_X = enum.auto()  # the model predicts x_{t-1}
    START_X = enum.auto()  # the model predicts x_0
    EPSILON = enum.auto()  # the model predicts epsilon


def extract(a, t, x_shape):
    shape = t.shape
    out = a[t]
    return out.reshape(*shape, *((1,) * (len(x_shape) - len(shape))))


ModelPrediction = namedtuple(
    "ModelPrediction", ["pred_noise", "pred_x_start", "model_out"]
)


class ARDiffusion(nn.Module):
    def __init__(
        self,
        cfg: DictConfig,
        backbone_cfg: DictConfig,
        x_shape: torch.Size,
        max_tokens: int,
        external_cond_dim: int,
    ):
        super().__init__()
        self.cfg = cfg
        self.x_shape = x_shape
        self.max_tokens = max_tokens
        self.external_cond_dim = external_cond_dim
        self.timesteps = cfg.timesteps
        self.sampling_timesteps = cfg.sampling_timesteps
        self.beta_schedule = cfg.beta_schedule
        self.schedule_fn_kwargs = cfg.schedule_fn_kwargs
        self.objective = cfg.objective
        self.loss_weighting = cfg.loss_weighting
        self.ddim_sampling_eta = cfg.ddim_sampling_eta
        self.clip_noise = cfg.clip_noise

        self.backbone_cfg = backbone_cfg
        self.use_causal_mask = cfg.use_causal_mask
        self.flow_sampling_step = self.backbone_cfg.num_sampling_steps
        
        self._build_model()
        self._build_buffer()

    def _build_model(self):
        self.ar = AR(
            cfg=self.backbone_cfg,
            x_shape=self.x_shape,
            max_tokens=self.max_tokens,
            external_cond_dim=self.external_cond_dim,
            use_causal_mask=self.use_causal_mask,
        )

        if self.backbone_cfg.diff_head == "mlp":
            self.diffloss = DiffHead(
                target_channels=self.x_shape[0], # token channel size
                z_channels=self.backbone_cfg.latent_size, # h_i channel size
                width=self.backbone_cfg.diffloss_w,
                depth=self.backbone_cfg.diffloss_d,
                num_sampling_steps=self.backbone_cfg.num_sampling_steps,
                grad_checkpointing=self.backbone_cfg.use_gradient_checkpointing,
                use_fm=True, # No learned variance
                x_shape=self.x_shape,
                patch_size=self.backbone_cfg.patch_size,
            )

        elif self.backbone_cfg.diff_head == "dit":
            self.diffloss = DiTHead(
                cfg=self.backbone_cfg,
                x_shape=self.x_shape,
                max_tokens=self.max_tokens,
                external_cond_dim=self.external_cond_dim,
                use_causal_mask=self.use_causal_mask,
            )
        
        else:
            raise NotImplementedError(f"Backbone {self.cfg.backbone.name} is not implemented.")

        _, resolution, *_ = self.x_shape
        num_patches = (resolution // self.backbone_cfg.patch_size) ** 2
        seq_len = num_patches * self.max_tokens

        self.diffusion_pos_embed_learned = nn.Parameter(
            torch.zeros(1, seq_len, self.backbone_cfg.latent_size)
        )

    def _build_buffer(self):
        betas = make_beta_schedule(
            schedule=self.beta_schedule,
            timesteps=self.timesteps,
            zero_terminal_snr=self.objective != "pred_noise",
            **self.schedule_fn_kwargs,
        )

        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        # sampling related parameters
        assert self.sampling_timesteps <= self.timesteps
        self.is_ddim_sampling = self.cfg.is_ddim_sampling

        # helper function to register buffer from float64 to float32
        register_buffer = lambda name, val: self.register_buffer(
            name, val.to(torch.float32), persistent=False
        )

        register_buffer("betas", betas)
        register_buffer("alphas_cumprod", alphas_cumprod)
        register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)

        # calculations for diffusion q(x_t | x_{t-1}) and others

        register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        register_buffer(
            "sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod)
        )
        register_buffer("log_one_minus_alphas_cumprod", torch.log(1.0 - alphas_cumprod))
        # if (
        #     self.objective == "pred_noise"
        #     or self.cfg.reconstruction_guidance is not None
        # ):
        register_buffer("sqrt_recip_alphas_cumprod", torch.sqrt(1.0 / alphas_cumprod))
        register_buffer(
            "sqrt_recipm1_alphas_cumprod", torch.sqrt(1.0 / alphas_cumprod - 1)
        )

        # calculations for posterior q(x_{t-1} | x_t, x_0)

        posterior_variance = (
            betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        )

        # above: equal to 1. / (1. / (1. - alpha_cumprod_tm1) + alpha_t / beta_t)

        register_buffer("posterior_variance", posterior_variance)

        # below: log calculation clipped because the posterior variance is 0 at the beginning of the diffusion chain

        register_buffer(
            "posterior_log_variance_clipped",
            torch.log(posterior_variance.clamp(min=1e-20)),
        )
        register_buffer(
            "posterior_mean_coef1",
            betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod),
        )
        register_buffer(
            "posterior_mean_coef2",
            (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod),
        )

        # snr: signal noise ratio
        snr = alphas_cumprod / (1 - alphas_cumprod)
        register_buffer("snr", snr)
        if self.loss_weighting.strategy in {"min_snr", "fused_min_snr"}:
            clipped_snr = snr.clone()
            clipped_snr.clamp_(max=self.loss_weighting.snr_clip)
            register_buffer("clipped_snr", clipped_snr)
        elif self.loss_weighting.strategy == "sigmoid":
            register_buffer("logsnr", torch.log(snr))

    def add_shape_channels(self, x):
        return rearrange(x, f"... -> ...{' 1' * len(self.x_shape)}")

    def model_predictions(self, x, k, external_cond=None, external_cond_mask=None):
        original_bsz, original_seq_len = x.shape[:2]
        z = self.ar(x, k, external_cond, external_cond_mask)
        bsz, seq_len, *_ = z.shape
        z = z.reshape(bsz * seq_len, -1)

        # NOTE: CFG is not enabled for now
        model_output = self.diffloss.sample(z) # \eps_(x_t)
        model_output = self.diffloss.reshape_unpatchify(model_output, bsz=original_bsz, n_frame=original_seq_len)

        if self.objective == "pred_noise":
            assert self.diffloss.train_diffusion.model_mean_type.value == ModelMeanType.EPSILON.value, \
                f"Expected model to predict noise, but got {self.diffloss.train_diffusion.loss_type}, {ModelMeanType.EPSILON}"
            pred_noise = torch.clamp(model_output, -self.clip_noise, self.clip_noise)
            x_start = self.diffloss.train_diffusion._predict_xstart_from_eps(x, k, pred_noise)

        elif self.objective == "pred_x0":
            assert self.diffloss.train_diffusion.loss_type.value == ModelMeanType.START_X.value, \
                f"Expected model to predict start_x, but got {self.diffloss.train_diffusion.loss_type}, {ModelMeanType.START_X}"
            x_start = model_output
            pred_noise = self.diffloss.train_diffusion._predict_eps_from_xstart(x, k, x_start)

        elif self.objective == "pred_v":
            raise NotImplementedError(f"Not implemented")
            v = model_output
            x_start = self.predict_start_from_v(x, k, v)
            pred_noise = self.predict_noise_from_v(x, k, v)

        model_pred = ModelPrediction(pred_noise, x_start, model_output)

        return model_pred

    def predict_start_from_noise(self, x_k, k, noise):
        return (
            extract(self.sqrt_recip_alphas_cumprod, k, x_k.shape) * x_k
            - extract(self.sqrt_recipm1_alphas_cumprod, k, x_k.shape) * noise
        )

    def predict_noise_from_start(self, x_k, k, x0):
        # return (
        #     extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t - x0
        # ) / extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape)
        return (x_k - extract(self.sqrt_alphas_cumprod, k, x_k.shape) * x0) / extract(
            self.sqrt_one_minus_alphas_cumprod, k, x_k.shape
        )

    def predict_v(self, x_start, k, noise):
        return (
            extract(self.sqrt_alphas_cumprod, k, x_start.shape) * noise
            - extract(self.sqrt_one_minus_alphas_cumprod, k, x_start.shape) * x_start
        )

    def predict_start_from_v(self, x_k, k, v):
        return (
            extract(self.sqrt_alphas_cumprod, k, x_k.shape) * x_k
            - extract(self.sqrt_one_minus_alphas_cumprod, k, x_k.shape) * v
        )

    def predict_noise_from_v(self, x_k, k, v):
        return (
            extract(self.sqrt_alphas_cumprod, k, x_k.shape) * v
            + extract(self.sqrt_one_minus_alphas_cumprod, k, x_k.shape) * x_k
        )

    def q_mean_variance(self, x_start, k):
        mean = extract(self.sqrt_alphas_cumprod, k, x_start.shape) * x_start
        variance = extract(1.0 - self.alphas_cumprod, k, x_start.shape)
        log_variance = extract(self.log_one_minus_alphas_cumprod, k, x_start.shape)
        return mean, variance, log_variance

    def q_posterior(self, x_start, x_k, k):
        posterior_mean = (
            extract(self.posterior_mean_coef1, k, x_k.shape) * x_start
            + extract(self.posterior_mean_coef2, k, x_k.shape) * x_k
        )
        posterior_variance = extract(self.posterior_variance, k, x_k.shape)
        posterior_log_variance_clipped = extract(
            self.posterior_log_variance_clipped, k, x_k.shape
        )
        return posterior_mean, posterior_variance, posterior_log_variance_clipped

    def q_sample(self, x_start, k, noise=None):
        if noise is None:
            noise = torch.randn_like(x_start)
            noise = torch.clamp(noise, -self.clip_noise, self.clip_noise)

        return (
            extract(self.sqrt_alphas_cumprod, k, x_start.shape) * x_start
            + extract(self.sqrt_one_minus_alphas_cumprod, k, x_start.shape) * noise
        )

    def interpolate_xt(self, x_start, k, noise=None):
        raise NotImplementedError(f"DEBUG this")
        if noise is None:
            noise = torch.randn_like(x_start)
            noise = torch.clamp(noise, -self.clip_noise, self.clip_noise)

        original_bsz, original_n_frame = x_start.shape[:2]
        batch_t = (k/self.timesteps).reshape(original_bsz, original_n_frame, 1, 1, 1).to(x_start)

        return batch_t * noise + (1-batch_t) * x_start  # [B, T, C, H, W]

    def p_mean_variance(self, x, k, external_cond=None, external_cond_mask=None):
        model_pred = self.model_predictions(
            x=x, k=k, external_cond=external_cond, external_cond_mask=external_cond_mask
        )
        x_start = model_pred.pred_x_start
        return self.q_posterior(x_start=x_start, x_k=x, k=k)

    

    def compute_loss_weights(
        self,
        k: torch.Tensor,
        strategy: Literal["min_snr", "fused_min_snr", "uniform", "sigmoid"],
    ) -> torch.Tensor:
        if strategy == "uniform":
            return torch.ones_like(k)
        snr = self.snr[k]
        epsilon_weighting = None
        match strategy:
            case "sigmoid":
                logsnr = self.logsnr[k]
                # sigmoid reweighting proposed by https://arxiv.org/abs/2303.00848
                # and adopted by https://arxiv.org/abs/2410.19324
                epsilon_weighting = torch.sigmoid(
                    self.cfg.loss_weighting.sigmoid_bias - logsnr
                )
            case "min_snr":
                # min-SNR reweighting proposed by https://arxiv.org/abs/2303.09556
                clipped_snr = self.clipped_snr[k]
                epsilon_weighting = clipped_snr / snr.clamp(min=1e-8)  # avoid NaN
            case "fused_min_snr":
                # fused min-SNR reweighting proposed by Diffusion Forcing v1
                # with an additional support for bi-directional Fused min-SNR for non-causal models
                snr_clip, cum_snr_decay = (
                    self.loss_weighting.snr_clip,
                    self.loss_weighting.cum_snr_decay,
                )
                clipped_snr = self.clipped_snr[k]
                normalized_clipped_snr = clipped_snr / snr_clip
                normalized_snr = snr / snr_clip

                def compute_cum_snr(reverse: bool = False):
                    new_normalized_clipped_snr = (
                        normalized_clipped_snr.flip(1)
                        if reverse
                        else normalized_clipped_snr
                    )
                    cum_snr = torch.zeros_like(new_normalized_clipped_snr)
                    for t in range(0, k.shape[1]):
                        if t == 0:
                            cum_snr[:, t] = new_normalized_clipped_snr[:, t]
                        else:
                            cum_snr[:, t] = (
                                cum_snr_decay * cum_snr[:, t - 1]
                                + (1 - cum_snr_decay) * new_normalized_clipped_snr[:, t]
                            )
                    cum_snr = F.pad(cum_snr[:, :-1], (1, 0, 0, 0), value=0.0)
                    return cum_snr.flip(1) if reverse else cum_snr

                if self.use_causal_mask:
                    cum_snr = compute_cum_snr()
                else:
                    # bi-directional cum_snr when not using causal mask
                    cum_snr = compute_cum_snr(reverse=True) + compute_cum_snr()
                    cum_snr *= 0.5
                clipped_fused_snr = 1 - (1 - cum_snr * cum_snr_decay) * (
                    1 - normalized_clipped_snr
                )
                fused_snr = 1 - (1 - cum_snr * cum_snr_decay) * (1 - normalized_snr)
                clipped_snr = clipped_fused_snr * snr_clip
                snr = fused_snr * snr_clip
                epsilon_weighting = clipped_snr / snr.clamp(min=1e-8)  # avoid NaN
            case _:
                raise ValueError(f"unknown loss weighting strategy {strategy}")

        match self.objective:
            case "pred_noise":
                return epsilon_weighting
            case "pred_x0":
                return epsilon_weighting * snr
            case "pred_v":
                return epsilon_weighting * snr / (snr + 1)
            case _:
                raise ValueError(f"unknown objective {self.objective}")



    def forward_flow(
        self,
        x_0: torch.Tensor,
        external_cond: Optional[torch.Tensor],
        k: torch.Tensor,
    ):

        device = x_0.device
        original_bsz, original_n_frame = x_0.shape[:2]

        noise = torch.randn_like(x_0)
        noise = torch.clamp(noise, -self.clip_noise, self.clip_noise)

        batch_t = (k/self.timesteps).reshape(original_bsz, original_n_frame, 1, 1, 1).to(device)
        assert torch.all(batch_t >= 0) and torch.all(batch_t <= 1), f"Timestep should be between 0 and 1"

        # 1: Noise, 0: Data
        noised_x = batch_t * noise + (1 - batch_t) * x_0  # [B, T, C, H, W]
        y_0 = noise - x_0 # [B, T, C, H, W]
        y_0 = rearrange(y_0, "b t c h w -> (b t) c h w")
        y_0 = self.diffloss.patchify(y_0) # [B*T, seq_len, C]
        
        z = self.ar(
            noised_x, 
            k, 
            external_cond, 
            external_cond_mask=None,
        ) # [B, T*hidden_size, C]

        z = z + self.diffusion_pos_embed_learned

        bsz, seq_len, _ = z.shape
        z = z.reshape(bsz * seq_len, -1)
        y_0 = y_0.reshape(bsz * seq_len, -1)

        y_T = torch.randn_like(y_0)
        s = torch.rand(bsz * seq_len, device=y_0.device)

        y_s = s.view(-1,1) * y_T + (1-s).view(-1,1) * y_0 

        u = self.diffloss.net(
            y_s, s, c=z,
        )
        
        target = self.diffloss.reshape_unpatchify(
            y_T - y_0, 
            bsz=original_bsz, n_frame=original_n_frame
        )

        pred = self.diffloss.reshape_unpatchify(
            u, 
            bsz=original_bsz, n_frame=original_n_frame
        )

        diff = (target - pred) ** 2
        loss = diff.mean(dim=list(range(2, len(diff.shape)))) # [B, T]

        hat_y = y_s - (s.view(-1, 1) * u) # Tweedie of y: velocity
        hat_y = self.diffloss.reshape_unpatchify(
            hat_y, 
            bsz=original_bsz, n_frame=original_n_frame
        )
        x_pred = noised_x - batch_t * hat_y # Tweedie of x: state

        return x_pred, loss


    def forward_diffusion(
        self,
        x_0: torch.Tensor,
        external_cond: Optional[torch.Tensor],
        k: torch.Tensor,
    ):
        
        original_bsz, original_n_frame = x_0.shape[:2]

        noise = torch.randn_like(x_0)
        noise = torch.clamp(noise, -self.clip_noise, self.clip_noise)

        noised_x = self.q_sample(x_start=x_0, k=k, noise=noise) # [B, T, C, H, W]
        y_0 = self.predict_v(x_start=x_0, k=k, noise=noise) # [B, T, C, H, W]
        y_0 = rearrange(y_0, "b t c h w -> (b t) c h w")
        y_0 = self.diffloss.patchify(y_0) # [B*T, seq_len, C]

        z = self.ar(noised_x, k, external_cond, external_cond_mask=None) # [B, T*hidden_size, C]
        z = z + self.diffusion_pos_embed_learned

        bsz, seq_len, _ = z.shape
        # Reshape sequence for head
        z = z.reshape(bsz * seq_len, -1)
        y_0 = y_0.reshape(bsz * seq_len, -1)

        y_T = torch.randn_like(y_0)
        s = torch.rand(bsz * seq_len, device=y_0.device)

        y_s = s.view(-1,1) * y_T + (1-s).view(-1,1) * y_0 

        u = self.diffloss.net(
            y_s, s, c=z,
        )
        
        target = self.diffloss.reshape_unpatchify(
            y_T - y_0, 
            bsz=original_bsz, n_frame=original_n_frame
        )

        pred = self.diffloss.reshape_unpatchify(
            u, 
            bsz=original_bsz, n_frame=original_n_frame
        )

        diff = (target - pred) ** 2
        loss = diff.mean(dim=list(range(2, len(diff.shape)))) # [B, T]

        hat_y = y_s - (s.view(-1, 1) * u) # Tweedie of y: velocity
        hat_y = self.diffloss.reshape_unpatchify(
            hat_y, 
            bsz=original_bsz, n_frame=original_n_frame
        )

        x_pred = self.predict_start_from_v(noised_x, k, hat_y)

        return x_pred, loss


    def forward_diffusion_dit(
        self,
        x_0: torch.Tensor,
        external_cond: Optional[torch.Tensor],
        k: torch.Tensor,
    ):
        bsz, n_frame = k.shape
        assert x_0.shape[0] == bsz and x_0.shape[1] == n_frame, f"Batch size and num frames of x_0 and k must match. {x_0.shape}, {k.shape}"

        noise = torch.randn_like(x_0)
        noise = torch.clamp(noise, -self.clip_noise, self.clip_noise)

        noised_x = self.q_sample(x_start=x_0, k=k, noise=noise) # [B, T, C, H, W]
        y_0 = self.predict_v(x_start=x_0, k=k, noise=noise) # [B, T, C, H, W]

        z = self.ar(noised_x, k, external_cond, external_cond_mask=None) # [B, T*hidden_size, C]
        z = z + self.diffusion_pos_embed_learned

        y_T = torch.randn_like(y_0) # [B, T, C, H, W]
        s = torch.rand((bsz, n_frame,), device=x_0.device, dtype=x_0.dtype)
        batch_s = s.reshape(bsz, n_frame, *([1] * (y_0.ndim - 2)))

        y_s = batch_s * y_T + (1-batch_s) * y_0

        pred = self.diffloss(x=y_s, noise_levels=s, external_cond=z)
        target = y_T - y_0

        diff = (target - pred) ** 2
        loss = diff.mean(dim=list(range(2, len(diff.shape)))) # [B, T]

        hat_y = y_s - (batch_s * pred) # Tweedie of y: velocity

        x_pred = self.predict_start_from_v(noised_x, k, hat_y)

        return x_pred, loss


    # ===================================================
    # Sampling
    # ===================================================


    def ddim_idx_to_noise_level(self, indices: torch.Tensor):
        shape = indices.shape
        real_steps = torch.linspace(-1, self.timesteps - 1, self.sampling_timesteps + 1)
        real_steps = real_steps.long().to(indices.device)
        k = real_steps[indices.flatten()]
        return k.view(shape)
        

    def ddim_idx_to_noise_level_flow(self, indices: torch.Tensor):
        shape = indices.shape
        real_steps = torch.linspace(0, self.timesteps, self.sampling_timesteps + 1)
        real_steps = real_steps.long().to(indices.device)
        k = real_steps[indices.flatten()]
        return k.view(shape)


    def sample_step_flow(
        self,
        x_t: torch.Tensor, # x_t
        curr_noise_level: torch.Tensor,
        next_noise_level: torch.Tensor,
        external_cond: Optional[torch.Tensor],
        external_cond_mask: Optional[torch.Tensor] = None,
        guidance_fn: Optional[Callable] = None,
    ):
        
        org_x = x_t.clone()
        clipped_curr_noise_level = torch.clamp(curr_noise_level, min=0)
        
        num_iter = self.flow_sampling_step
        original_bsz, original_n_frame = x_t.shape[:2]
        device = x_t.device 

        dt = (curr_noise_level - next_noise_level) / self.timesteps
        assert torch.all(dt >= 0) and torch.all(dt <= 1), f"dt must be non-negative. t - (t-\Delta t) {dt} \
            current noise level: {curr_noise_level} next noise level {next_noise_level}"

        dt = dt.reshape(original_bsz, original_n_frame, 1, 1, 1)
        z = self.ar(x_t, clipped_curr_noise_level, external_cond, external_cond_mask)

        bsz, seq_len, *_ = z.shape
        z = z.reshape(bsz * seq_len, -1)
        
        s_vals = torch.linspace(1.0, 0, num_iter + 1, device=device)
        ds = 1.0 / num_iter

        y_0 = torch.randn_like(x_t)
        y_0 = rearrange(y_0, "b t c h w -> (b t) c h w")
        y_0 = self.diffloss.patchify(y_0) # [B*T, seq_len, C]
        y_s = y_0.reshape(bsz * seq_len, -1)

        for s in s_vals[:-1]:
            s_tensor = torch.full((y_s.shape[0],), s, device=device)
            u = self.diffloss.net(y_s, s_tensor, c=z)

            y_s = y_s - (ds * u)

        y_s = self.diffloss.reshape_unpatchify(
            y_s, 
            bsz=original_bsz, n_frame=original_n_frame
        )
        
        x_pred = x_t - (dt * y_s)

        mask = curr_noise_level == next_noise_level
        x_pred = torch.where(
            self.add_shape_channels(mask),
            org_x,
            x_pred,
        )

        return x_pred
    

    def sample_step_diffusion(
        self,
        x_t: torch.Tensor, # x_t
        curr_noise_level: torch.Tensor,
        next_noise_level: torch.Tensor,
        external_cond: Optional[torch.Tensor],
        external_cond_mask: Optional[torch.Tensor] = None,
        guidance_fn: Optional[Callable] = None,
    ):

        org_x = x_t.clone()
        num_iter = self.flow_sampling_step
        original_bsz, original_n_frame = x_t.shape[:2]
        device = x_t.device 

        clipped_curr_noise_level = torch.clamp(curr_noise_level, min=0)
        alpha = self.alphas_cumprod[clipped_curr_noise_level]
        alpha_next = torch.where(
            next_noise_level < 0,
            torch.ones_like(next_noise_level),
            self.alphas_cumprod[next_noise_level],
        )
        sigma = torch.where(
            next_noise_level < 0,
            torch.zeros_like(next_noise_level),
            self.ddim_sampling_eta
            * ((1 - alpha / alpha_next) * (1 - alpha_next) / (1 - alpha)).sqrt(),
        )
        c = (1 - alpha_next - sigma**2).sqrt()

        alpha = self.add_shape_channels(alpha)
        alpha_next = self.add_shape_channels(alpha_next)
        c = self.add_shape_channels(c)
        sigma = self.add_shape_channels(sigma)

        z = self.ar(x_t, clipped_curr_noise_level, external_cond, external_cond_mask)

        bsz, seq_len, *_ = z.shape
        z = z.reshape(bsz * seq_len, -1)
        
        s_vals = torch.linspace(1.0, 0, num_iter + 1, device=device)
        ds = 1.0 / num_iter

        y_0 = torch.randn_like(x_t)
        y_0 = rearrange(y_0, "b t c h w -> (b t) c h w")
        y_0 = self.diffloss.patchify(y_0) # [B*T, seq_len, C]
        y_s = y_0.reshape(bsz * seq_len, -1)

        for s in s_vals[:-1]:
            s_tensor = torch.full((y_s.shape[0],), s, device=device)
            u = self.diffloss.net(y_s, s_tensor, c=z)

            y_s = y_s - (ds * u)
            
        y_s = self.diffloss.reshape_unpatchify(
            y_s, 
            bsz=original_bsz, n_frame=original_n_frame
        )
        
        
        x_start_pred = self.predict_start_from_v(x_t, clipped_curr_noise_level, y_s)
        noise_pred = self.predict_noise_from_v(x_t, clipped_curr_noise_level, y_s)

        noise = torch.randn_like(x_t)
        noise = torch.clamp(noise, -self.clip_noise, self.clip_noise)

        x_pred = x_start_pred * alpha_next.sqrt() + noise_pred * c + sigma * noise

        mask = curr_noise_level == next_noise_level
        x_pred = torch.where(
            self.add_shape_channels(mask),
            org_x,
            x_pred,
        )

        return x_pred


    def sample_step_diffusion_dit(
        self,
        x_t: torch.Tensor, # x_t
        curr_noise_level: torch.Tensor,
        next_noise_level: torch.Tensor,
        external_cond: Optional[torch.Tensor],
        external_cond_mask: Optional[torch.Tensor] = None,
        guidance_fn: Optional[Callable] = None,
    ):
        
        org_x = x_t.clone()
        num_iter = self.flow_sampling_step
        original_bsz, original_n_frame = x_t.shape[:2]
        device = x_t.device 

        clipped_curr_noise_level = torch.clamp(curr_noise_level, min=0)
        alpha = self.alphas_cumprod[clipped_curr_noise_level]
        alpha_next = torch.where(
            next_noise_level < 0,
            torch.ones_like(next_noise_level),
            self.alphas_cumprod[next_noise_level],
        )
        sigma = torch.where(
            next_noise_level < 0,
            torch.zeros_like(next_noise_level),
            self.ddim_sampling_eta
            * ((1 - alpha / alpha_next) * (1 - alpha_next) / (1 - alpha)).sqrt(),
        )
        c = (1 - alpha_next - sigma**2).sqrt()

        alpha = self.add_shape_channels(alpha)
        alpha_next = self.add_shape_channels(alpha_next)
        c = self.add_shape_channels(c)
        sigma = self.add_shape_channels(sigma)

        z = self.ar(x_t, clipped_curr_noise_level, external_cond, external_cond_mask)

        s_vals = torch.linspace(1.0, 0, num_iter + 1, device=device)
        ds = 1.0 / num_iter

        y_s = torch.randn_like(x_t)
        for s in s_vals[:-1]:
            s_tensor = torch.full((original_bsz, original_n_frame,), s, device=device) # [B, T]
            u = self.diffloss(x=y_s, noise_levels=s_tensor, external_cond=z)

            y_s = y_s - (ds * u)

        x_start_pred = self.predict_start_from_v(x_t, clipped_curr_noise_level, y_s)
        noise_pred = self.predict_noise_from_v(x_t, clipped_curr_noise_level, y_s)

        noise = torch.randn_like(x_t)
        noise = torch.clamp(noise, -self.clip_noise, self.clip_noise)

        x_pred = x_start_pred * alpha_next.sqrt() + noise_pred * c + sigma * noise

        mask = curr_noise_level == next_noise_level
        x_pred = torch.where(
            self.add_shape_channels(mask),
            org_x,
            x_pred,
        )

        return x_pred


    def sample_step(
        self,
        x: torch.Tensor, # x_t
        curr_noise_level: torch.Tensor,
        next_noise_level: torch.Tensor,
        external_cond: Optional[torch.Tensor],
        external_cond_mask: Optional[torch.Tensor] = None,
        guidance_fn: Optional[Callable] = None,
    ):
        if self.is_ddim_sampling:
            return self.ddim_sample_step(
                x=x, # x_t
                curr_noise_level=curr_noise_level,
                next_noise_level=next_noise_level,
                external_cond=external_cond,
                external_cond_mask=external_cond_mask,
                guidance_fn=guidance_fn,
            )

        assert torch.all(
            (curr_noise_level - 1 == next_noise_level)
            | ((curr_noise_level == -1) & (next_noise_level == -1))
        ), "Wrong noise level given for ddpm sampling."

        assert (
            self.sampling_timesteps == self.timesteps
        ), "sampling_timesteps should be equal to timesteps for ddpm sampling."

        return self.ddpm_sample_step(
            x=x,
            curr_noise_level=curr_noise_level,
            external_cond=external_cond,
            external_cond_mask=external_cond_mask,
            guidance_fn=guidance_fn,
        )

    def ddpm_sample_step(
        self,
        x: torch.Tensor,
        curr_noise_level: torch.Tensor,
        external_cond: Optional[torch.Tensor],
        external_cond_mask: Optional[torch.Tensor] = None,
        guidance_fn: Optional[Callable] = None,
    ):
        if guidance_fn is not None:
            raise NotImplementedError("guidance_fn is not yet implmented for ddpm.")

        clipped_curr_noise_level = torch.clamp(curr_noise_level, min=0)

        model_mean, _, model_log_variance = self.p_mean_variance(
            x=x,
            k=clipped_curr_noise_level,
            external_cond=external_cond,
            external_cond_mask=external_cond_mask,
        )

        noise = torch.where(
            self.add_shape_channels(clipped_curr_noise_level > 0),
            torch.randn_like(x),
            0,
        )
        noise = torch.clamp(noise, -self.clip_noise, self.clip_noise)
        x_pred = model_mean + torch.exp(0.5 * model_log_variance) * noise

        return torch.where(self.add_shape_channels(curr_noise_level == -1), x, x_pred)

    def ddim_sample_step(
        self,
        x: torch.Tensor, # x_t
        curr_noise_level: torch.Tensor,
        next_noise_level: torch.Tensor,
        external_cond: Optional[torch.Tensor],
        external_cond_mask: Optional[torch.Tensor] = None,
        guidance_fn: Optional[Callable] = None,
    ):

        clipped_curr_noise_level = torch.clamp(curr_noise_level, min=0)

        alpha = self.alphas_cumprod[clipped_curr_noise_level]
        alpha_next = torch.where(
            next_noise_level < 0,
            torch.ones_like(next_noise_level),
            self.alphas_cumprod[next_noise_level],
        )
        sigma = torch.where(
            next_noise_level < 0,
            torch.zeros_like(next_noise_level),
            self.ddim_sampling_eta
            * ((1 - alpha / alpha_next) * (1 - alpha_next) / (1 - alpha)).sqrt(),
        )
        c = (1 - alpha_next - sigma**2).sqrt()

        alpha = self.add_shape_channels(alpha)
        alpha_next = self.add_shape_channels(alpha_next)
        c = self.add_shape_channels(c)
        sigma = self.add_shape_channels(sigma)

        if guidance_fn is not None:
            with torch.enable_grad():
                x = x.detach().requires_grad_()

                model_pred = self.model_predictions(
                    x=x,
                    k=clipped_curr_noise_level,
                    external_cond=external_cond,
                    external_cond_mask=external_cond_mask,
                )

                guidance_loss = guidance_fn(
                    xk=x, pred_x0=model_pred.pred_x_start, alpha_cumprod=alpha
                )

                grad = -torch.autograd.grad(
                    guidance_loss,
                    x,
                )[0]
                grad = torch.nan_to_num(grad, nan=0.0)

                pred_noise = model_pred.pred_noise + (1 - alpha).sqrt() * grad
                x_start = torch.where(
                    alpha > 0,  # to avoid NaN from zero terminal SNR
                    self.predict_start_from_noise(
                        x, clipped_curr_noise_level, pred_noise
                    ),
                    model_pred.pred_x_start,
                )

        else:
            model_pred = self.model_predictions(
                x=x, # x_t
                k=clipped_curr_noise_level,
                external_cond=external_cond,
                external_cond_mask=external_cond_mask,
            )
            x_start = model_pred.pred_x_start
            pred_noise = model_pred.pred_noise

        noise = torch.randn_like(x)
        noise = torch.clamp(noise, -self.clip_noise, self.clip_noise)

        x_pred = x_start * alpha_next.sqrt() + pred_noise * c + sigma * noise

        mask = curr_noise_level == next_noise_level
        x_pred = torch.where(
            self.add_shape_channels(mask),
            x,
            x_pred,
        )

        return x_pred

    def estimate_noise_level(self, x, mu=None):
        # x ~ ( B, T, C, ...)
        if mu is None:
            mu = torch.zeros_like(x)
        x = x - mu
        mse = reduce(x**2, "b t ... -> b t", "mean")
        ll_except_c = -self.log_one_minus_alphas_cumprod[None, None] - mse[
            ..., None
        ] * self.alphas_cumprod[None, None] / (1 - self.alphas_cumprod[None, None])
        k = torch.argmax(ll_except_c, -1)
        return k
    
# End of Amazon addition.