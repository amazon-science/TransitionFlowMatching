# Original copyright 2025 Kiwhan Song. All rights reserved. 
# Modifications Copyright 2026 Amazon.com, Inc. or its affiliates. All Rights Reserved.
# at line 6 and 166, wrapped the added code with
# 2026: Amazon addition.

from typing import Optional
import torch
from functools import partial
from torch import nn
from omegaconf import DictConfig
from einops import rearrange, repeat
from timm.models.vision_transformer import PatchEmbed
from ..base_backbone import BaseBackbone

from ..dit.dit_base import DiTBase


class DiTHead(BaseBackbone):

    def __init__(
        self,
        cfg: DictConfig,
        x_shape: torch.Size,
        max_tokens: int,
        external_cond_dim: int,
        use_causal_mask=True,
    ):
        if use_causal_mask:
            raise NotImplementedError(
                "Causal masking is not yet implemented for DiT3D backbone"
            )

        super().__init__(
            cfg,
            x_shape,
            max_tokens,
            external_cond_dim,
            use_causal_mask,
        )

        hidden_size = cfg.dit_hidden_size
        self.patch_size = cfg.patch_size
        channels, resolution, *_ = x_shape # [16, 16, 16]
        
        assert (
            resolution % self.patch_size == 0
        ), "Resolution must be divisible by patch size."
        self.num_patches = (resolution // self.patch_size) ** 2
        # out_channels = cfg.latent_size

        self.patch_embedder = PatchEmbed(
            img_size=resolution,
            patch_size=self.patch_size,
            in_chans=self.in_channels,
            embed_dim=hidden_size,
            bias=True,
        )

        self.dit_base = DiTBase(
            num_patches=self.num_patches,
            max_temporal_length=max_tokens,
            out_channels=channels,
            variant=cfg.variant,
            pos_emb_type=cfg.dit_pos_emb_type,
            hidden_size=cfg.dit_hidden_size,
            depth=cfg.dit_depth,
            num_heads=cfg.dit_num_heads,
            mlp_ratio=cfg.dit_mlp_ratio,
            learn_sigma=False,
            use_gradient_checkpointing=cfg.use_gradient_checkpointing,
            zero_init=cfg.dit_zero_init,
        )

        self.cond_embed = nn.Linear(cfg.latent_size, cfg.dit_hidden_size)

        self.initialize_weights()

    @property
    def in_channels(self) -> int:
        return self.x_shape[0]

    @staticmethod
    def _patch_embedder_init(embedder: PatchEmbed) -> None:
        # Initialize patch_embedder like nn.Linear (instead of nn.Conv2d):
        w = embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.zeros_(embedder.proj.bias)

    def initialize_weights(self) -> None:
        self._patch_embedder_init(self.patch_embedder)

        # Initialize noise level embedding and external condition embedding MLPs:
        def _mlp_init(module: nn.Module) -> None:
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        self.noise_level_pos_embedding.apply(_mlp_init)
        self.cond_embed.apply(_mlp_init)

        if self.external_cond_embedding is not None:
            self.external_cond_embedding.apply(_mlp_init)

    @property
    def noise_level_dim(self) -> int:
        return 256

    @property
    def noise_level_emb_dim(self) -> int:
        return self.cfg.dit_hidden_size

    @property
    def external_cond_emb_dim(self) -> int:
        return self.cfg.dit_hidden_size if self.external_cond_dim else 0
    

    def unpatchify(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: patchified tensor of shape (B, num_patches, patch_size**2 * C)
        Returns:
            unpatchified tensor of shape (B, H, W, C)
        """
        return rearrange(
            x,
            "b (h w) (p q c) -> b (h p) (w q) c",
            h=int(self.num_patches**0.5),
            p=self.patch_size,
            q=self.patch_size,
        )

    def forward(
        self,
        x: torch.Tensor, # [B, T, C, H, W]
        noise_levels: torch.Tensor, # [B, T]
        external_cond: Optional[torch.Tensor],
        external_cond_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:

        # B,T from the current batch
        B, _ = noise_levels.shape

        x = rearrange(x, "b t c h w -> (b t) c h w")
        x = self.patch_embedder(x) # [B*T, ]
        x = rearrange(x, "(b t) p c -> b (t p) c", b=B)

        # 1) time embedding: [B,T,C] -> [B,T*P,C]
        time_emb = self.noise_level_pos_embedding(noise_levels)
        time_emb = repeat(time_emb, "b t c -> b (t p) c", p=self.num_patches)
        
        # 2) cond embedding:
        cond_emb = self.cond_embed(external_cond)

        emb = time_emb + cond_emb

        x = self.dit_base(x, emb)  # (B, N=patch_size**2 * T (16*16*5), C)
        
        x = self.unpatchify(
            rearrange(x, "b (t p) c -> (b t) p c", p=self.num_patches)
        )  # (B * T, H, W, C)
        x = rearrange(
            x, "(b t) h w c -> b t c h w", b=B
        )  # (B, T, C, H, W)

        return x

# End of Amazon addition.