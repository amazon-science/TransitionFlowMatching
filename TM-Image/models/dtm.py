# Original copyright 2024 Tianhong Li. All rights reserved. 
# Modifications Copyright 2026 Amazon.com, Inc. or its affiliates. All Rights Reserved.
# at line 6 and 298, wrapped the added code with
# 2026: Amazon addition.

from functools import partial
from typing import Optional, Tuple
from tqdm import tqdm

import torch
import torch.nn as nn

from models.diffloss import DiffLoss
from models.ar_backbone import CausalBackbone
from models.diffloss import TimestepEmbedder

class DTM(nn.Module):
    
    def __init__(
        self, img_size=256, 
        vae_stride=16, 
        patch_size=1,
        encoder_embed_dim=1024, 
        encoder_depth=16, 
        encoder_num_heads=16,
        decoder_embed_dim=1024, 
        mlp_ratio=4., 
        norm_layer=nn.LayerNorm,
        vae_embed_dim=16,
        T=128,
        num_iter=32,
        label_drop_prob=0.1,
        class_num=1000,
        attn_dropout=0.1,
        proj_dropout=0.1,
        buffer_size=64,
        diffloss_d=3,
        diffloss_w=1024,
        num_sampling_steps=100,
        diffusion_batch_mul=4,
        grad_checkpointing=False,
        n_candidate=1,
        scaling_method=None,
        s_grid=None,
        g_t=None,
        diff_norm=1.0,
    ):

        super().__init__()
        self.T = T 
        self.num_iter = num_iter
        self.buffer_size = buffer_size 
        self.num_flow_steps = num_sampling_steps

        self.n_candidate = n_candidate
        self.scaling_method = scaling_method
        if g_t == "constant":
            self.g_t = lambda s: diff_norm
        elif g_t == "linear":
            self.g_t = lambda s: (1.0 - s) * diff_norm
        else:
            raise NotImplementedError(f"g_t {g_t} not implemented.")

        if s_grid == "linear":
            self.s_grid = torch.linspace(0, 1.0, num_sampling_steps + 1)
        elif s_grid == "quadratic":
            self.s_grid = torch.linspace(0, 1.0, num_sampling_steps + 1) ** 2
        else:
            raise NotImplementedError(f"s_grid {s_grid} not implemented.")

        self.vae_embed_dim = vae_embed_dim

        self.img_size = img_size
        self.vae_stride = vae_stride
        self.patch_size = patch_size
        self.seq_h = self.seq_w = img_size // vae_stride // patch_size
        self.seq_len = self.seq_h * self.seq_w
        self.token_embed_dim = vae_embed_dim * patch_size**2
        self.grad_checkpointing = grad_checkpointing

        self.num_classes = class_num
        self.class_emb = nn.Embedding(class_num, encoder_embed_dim)
        self.time_embed = TimestepEmbedder(encoder_embed_dim) # FIXME

        self.backbone = CausalBackbone(
            seq_len=self.seq_len,
            buffer_size=self.buffer_size,
            token_embed_dim=self.token_embed_dim,
            encoder_embed_dim=encoder_embed_dim,
            decoder_embed_dim=decoder_embed_dim,
            encoder_depth=encoder_depth,
            encoder_num_heads=encoder_num_heads,
            mlp_ratio=mlp_ratio,
            norm_layer=norm_layer,
            proj_dropout=proj_dropout,
            attn_dropout=attn_dropout,
            grad_checkpointing=grad_checkpointing,
            T=self.T,
            label_drop_prob=label_drop_prob,
            model="dtm",
        )

        self.initialize_weights()

        self.diffloss = DiffLoss(
            target_channels=self.token_embed_dim,
            z_channels=decoder_embed_dim,
            width=diffloss_w,
            depth=diffloss_d,
            num_sampling_steps=str(num_sampling_steps),
            grad_checkpointing=grad_checkpointing,
            use_fm=True,
        )
        self.diffusion_batch_mul = diffusion_batch_mul

    @property
    def device(self):
        return next(self.parameters()).device


    def initialize_weights(self):
        torch.nn.init.normal_(self.class_emb.weight, std=.02)
        torch.nn.init.normal_(self.backbone.fake_latent, std=.02)
        torch.nn.init.normal_(self.backbone.pos_embed, std=.02)
        torch.nn.init.normal_(self.backbone.diffusion_pos_embed_learned, std=.02)

        nn.init.normal_(self.time_embed.mlp[0].weight, std=0.02) # FIXME
        nn.init.normal_(self.time_embed.mlp[2].weight, std=0.02) # FIXME

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)

        elif isinstance(m, nn.LayerNorm):
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
            if m.weight is not None:
                nn.init.constant_(m.weight, 1.0)

    def patchify(self, x):
        bsz, c, h, w = x.shape
        p = self.patch_size
        h_, w_ = h // p, w // p

        x = x.reshape(bsz, c, h_, p, w_, p)
        x = torch.einsum('nchpwq->nhwcpq', x)
        x = x.reshape(bsz, h_ * w_, c * p ** 2)

        return x  # [n, l, d]

    def unpatchify(self, x):
        bsz = x.shape[0]
        p = self.patch_size
        c = self.vae_embed_dim
        h_, w_ = self.seq_h, self.seq_w

        x = x.reshape(bsz, h_, w_, c, p, p)
        x = torch.einsum('nhwcpq->nchpwq', x)
        x = x.reshape(bsz, c, h_ * p, w_ * p)

        return x  # [n, c, h, w]   



    def forward(self, imgs, labels):
        class_embedding = self.class_emb(labels)
        x_1 = self.patchify(imgs) # [B, L, D]

        bsz, seq_len, d = x_1.shape
        
        noise = torch.randn_like(x_1)
        t = torch.randint(0, self.T, (bsz,)).to(x_1.device)

        time_embedding = self.time_embed(t / self.T)  # FIXME

        x_t = (1-t/self.T).view(-1, 1, 1) * noise + (t/self.T).view(-1, 1, 1) * x_1
        y = x_1 - noise

        z = self.backbone.forward_without_past(
            x_t,
            class_embedding,
            time_embedding,  # FIXME
        ) # [bsz, seq_len, D]

        z = z.reshape(bsz * seq_len, -1)
        y = y.reshape(bsz * seq_len, -1)

        y_0 = torch.randn_like(y)
        s = torch.rand(bsz * seq_len, device=y.device)
        y_s = (1-s).view(-1,1) * y_0 + s.view(-1,1) * y

        u = self.diffloss.net(
            y_s, s, c=z,
        )
        loss = torch.nn.functional.mse_loss(u, y - y_0)

        return loss

    
    def sample_tokens(
        self, 
        bsz, 
        num_iter=64, 
        cfg=1.0, 
        cfg_schedule="linear", 
        labels=None, 
        temperature=1.0, 
        progress=False
    ):
        assert num_iter == self.num_iter, f"num_iter ({num_iter}) must equal self.num_iter ({self.num_iter})"

        print(f"Sampling with num_iter = {num_iter}, flow steps = {self.num_flow_steps}, cfg = {cfg}, temperature = {temperature}")

        bsz = labels.size(0)
        d = self.token_embed_dim
        device = labels.device
        do_cfg = (not cfg == 1.0)
        
        x_t = torch.randn(bsz, self.seq_len, d, device=device)

        if labels is not None:
            class_embedding = self.class_emb(labels)
        else:
            class_embedding = self.backbone.fake_latent.repeat(bsz, 1)

        if do_cfg:
            class_embedding = torch.cat(
                [class_embedding, self.backbone.fake_latent.repeat(bsz, 1)], 
                dim=0
            )

        assert self.T % self.num_iter == 0, f"num_iter ({self.num_iter}) must divide T ({self.T})"
        step_T = self.T // self.num_iter

        t_grid = torch.arange(0, self.T, step_T, device=device)
        dt = step_T / self.T

        for i in tqdm(range(self.num_iter), desc="Sampling"):
            t_i = t_grid[i] 

            if do_cfg:
                cur_input = torch.cat([x_t, x_t], dim=0)
            else:
                cur_input = x_t

            cls_cond = class_embedding
            time_embedding = self.time_embed(torch.full((cur_input.shape[0],), t_i / self.T, device=device))  # FIXME

            z = self.backbone.forward_without_past(
                cur_input,
                class_embedding=cls_cond,
                time_embedding=time_embedding, # FIXME
            )

            if do_cfg:
                z = z.reshape(2 * bsz * self.seq_len, -1) # [bsz * seq_len, embed_dim]
            else:    
                z = z.reshape(bsz * self.seq_len, -1) # [bsz * seq_len, embed_dim]

            y0_i = torch.randn(bsz * self.seq_len, d, device=device)  # [bsz * seq_len, d]
            s_vals = torch.linspace(0, 1.0, self.num_flow_steps + 1, device=device)
            delta = 1.0 / self.num_flow_steps
            y_s = y0_i
            for s in s_vals[:-1]:
                y_s_input = torch.cat([y_s, y_s], dim=0) if do_cfg else y_s
                s_tensor = torch.full((y_s_input.shape[0],), s, device=device)

                u = self.diffloss.net(y_s_input, s_tensor, c=z)

                if do_cfg:
                    cond_u, uncond_u = u.chunk(2, dim=0)
                    u = uncond_u + cfg * (cond_u - uncond_u)

                y_s = y_s + delta * u

            y_s = y_s.reshape(bsz, self.seq_len, d)  # [bsz, seq_len, d]
            x_t = x_t + (dt * y_s)

        x_pred = self.unpatchify(x_t)

        return x_pred


def dtm_large(**kwargs):
    model = DTM(
        encoder_embed_dim=1024, 
        encoder_depth=16, 
        encoder_num_heads=16,
        decoder_embed_dim=1024, 
        norm_layer=partial(nn.LayerNorm, eps=1e-6), 
        **kwargs,
    )
    
    return model

# End of Amazon addition.