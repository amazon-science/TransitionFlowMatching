# Original copyright 2024 Tianhong Li. All rights reserved. 
# Modifications Copyright 2026 Amazon.com, Inc. or its affiliates. All Rights Reserved.
# at line 6 and 298, wrapped the added code with
# 2026: Amazon addition.

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

class Rotary(nn.Module):
    def __init__(self, dim, base=10000):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)
        self.seq_len_cached = None
        self.cos_cached = None
        self.sin_cached = None

    def forward(self, x):
        seq_len = x.size(1)
        if seq_len != self.seq_len_cached:
            self.seq_len_cached = seq_len
            t = torch.arange(seq_len, device=x.device).type_as(self.inv_freq)
            freqs = torch.einsum("i,j->ij", t, self.inv_freq)
            emb = torch.cat((freqs, freqs), dim=-1)
            self.cos_cached = emb.cos()[None, :, None, :]
            self.sin_cached = emb.sin()[None, :, None, :]
        return self.cos_cached, self.sin_cached

def apply_rotary_pos_emb(x, cos, sin):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class CausalSelfAttention(nn.Module):
    def __init__(
        self, 
        embed_dim, 
        num_heads, 
        attn_dropout=0.1, 
        proj_dropout=0.1,
    ):
        
        super().__init__()

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.key = nn.Linear(embed_dim, embed_dim)
        self.query = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)

        self.attn_dropout = nn.Dropout(attn_dropout)
        self.proj_dropout = nn.Dropout(proj_dropout)

        self.out_proj = nn.Linear(embed_dim, embed_dim)


    def forward(self, x, attn_mask=None, layer_past=None):
        B, T, C = x.shape

        k = self.key(x).view(B, T, self.num_heads, C // self.num_heads).transpose(1, 2) # (B, nh, T, hs)
        q = self.query(x).view(B, T, self.num_heads, C // self.num_heads).transpose(1, 2) # (B, nh, T, hs)
        v = self.value(x).view(B, T, self.num_heads, C // self.num_heads).transpose(1, 2) # (B, nh, T, hs)

        present = torch.stack((k, v)) # (2, B, nh, T, hs)
        if layer_past is not None:
            past_key, past_value = layer_past

            k = torch.cat((past_key, k), dim=-2) # (B, nh, T + P, hs)
            v = torch.cat((past_value, v), dim=-2) # (B, nh, T + P, hs)

        attn = (q @ k.transpose(-2, -1)) * (1.0 / k.size(-1) ** 0.5) # (B, nh, T, P)
        if attn_mask is not None:
            assert layer_past is None
            attn = attn.masked_fill(~attn_mask, float('-inf'))

        attn = self.attn_dropout(attn.softmax(dim=-1))
        out = (attn @ v).transpose(1, 2).reshape(B, T, C)

        return self.proj_dropout(self.out_proj(out)), present


class CausalBlock(nn.Module):
    def __init__(
        self, embed_dim, num_heads, 
        mlp_ratio=4.0, 
        attn_dropout=0.1,
        proj_dropout=0.1,
        embd_dropiut=0.1
    ):

        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = CausalSelfAttention(
            embed_dim, num_heads, 
            attn_dropout=attn_dropout, 
            proj_dropout=proj_dropout,
        )

        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, int(embed_dim * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(embed_dim * mlp_ratio), embed_dim),
            nn.Dropout(embd_dropiut),
        )

    
    def forward(self, x, attn_mask=None, layer_past=None, return_present=False):
        attn_output, present = self.attn(self.norm1(x), attn_mask=attn_mask, layer_past=layer_past)
        x = x + attn_output
        x = x + self.mlp(self.norm2(x))

        if layer_past is not None or return_present:
            return x, present

        return x


class CausalBackbone(nn.Module):
    def __init__(
        self,
        seq_len,
        buffer_size,
        token_embed_dim=16,
        encoder_embed_dim=1024, # vae_embed_dim * patch_size**2
        decoder_embed_dim=1024,
        encoder_depth=16,
        encoder_num_heads=16,
        mlp_ratio=4.,
        norm_layer=nn.LayerNorm,
        proj_dropout=0.1,
        attn_dropout=0.1,
        embd_dropiut=0.1,
        grad_checkpointing=False,
        T=4,
        label_drop_prob=0.1, 
        model="fhtm",
    ):
        
        super().__init__()
        
        self.token_embed_dim = token_embed_dim
        self.embed_dim = encoder_embed_dim
        self.encoder_num_heads = encoder_num_heads
        self.seq_len = seq_len
        self.buffer_size = buffer_size
        self.grad_checkpointing = grad_checkpointing
        self.T = T
        self.label_drop_prob = label_drop_prob
        self.model = model

        self.fake_latent = nn.Parameter(torch.zeros(1, encoder_embed_dim))

        self.input_proj = nn.Linear(token_embed_dim, encoder_embed_dim)

        if model == "fhtm":
            self.pos_embed = nn.Parameter(torch.zeros(1, (seq_len * (self.T + 1)) + buffer_size, encoder_embed_dim))
            self.diffusion_pos_embed_learned = nn.Parameter(torch.zeros(1, (seq_len * (self.T + 1)), decoder_embed_dim))
        elif model == "dtm":
            self.pos_embed = nn.Parameter(torch.zeros(1, seq_len + buffer_size, encoder_embed_dim))
            self.diffusion_pos_embed_learned = nn.Parameter(torch.zeros(1, seq_len, decoder_embed_dim))
        else:
            raise NotImplementedError(f"Model {model} is not implemented")


        self.blocks = nn.ModuleList([
            CausalBlock(
                embed_dim=encoder_embed_dim,
                num_heads=encoder_num_heads,
                mlp_ratio=mlp_ratio,
                proj_dropout=proj_dropout,
                attn_dropout=attn_dropout,
                embd_dropiut=embd_dropiut,
            ) for _ in range(encoder_depth)
        ])
        self.norm = norm_layer(encoder_embed_dim)


    def forward_without_past(
        self, x, class_embedding, 
        time_embedding  # FIXME
    ):

        x = self.input_proj(x)
        bsz, _, embed_dim = x.shape

        x = torch.cat([torch.zeros(bsz, self.buffer_size, embed_dim, device=x.device), x], dim=1)

        if self.training:
            drop_latent_mask = torch.rand(bsz) < self.label_drop_prob
            drop_latent_mask = drop_latent_mask.unsqueeze(-1).cuda().to(x.dtype)
            class_embedding = drop_latent_mask * self.fake_latent + (1 - drop_latent_mask) * class_embedding

        x[:, :self.buffer_size] = class_embedding.unsqueeze(1) + time_embedding.unsqueeze(1)  # FIXME

        x = x + self.pos_embed

        if self.model == "fhtm":
            total_len = x.size(1)
            attn_mask = torch.tril(torch.ones((total_len, total_len), device=x.device)).bool()
            attn_mask[:, :self.buffer_size] = True
            attn_mask = attn_mask.unsqueeze(0).unsqueeze(1) # (1, 1, seq_len, seq_len)
        else:
            attn_mask = None

        for block in self.blocks:
            x = checkpoint(block, x, attn_mask) if self.grad_checkpointing else block(x, attn_mask)

        x = self.norm(x)
        x = x[:, self.buffer_size:]
        x = x + self.diffusion_pos_embed_learned

        return x


    def forward(
        self, 
        x, 
        class_embedding=None,
        layer_past=None, 
        past_length=None, 
        start_idx=None, 
        end_idx=None,
    ):

        assert not self.training, "KV caching only enabled for inference mode"
        
        x = self.input_proj(x)
        bsz, seq_len, embed_dim = x.shape

        if class_embedding is not None:
            x = torch.cat([torch.zeros(bsz, self.buffer_size, embed_dim, device=x.device), x], dim=1)
            x[:, :self.buffer_size] = class_embedding.unsqueeze(1)

        attn_mask = None
        if layer_past is not None: 
            assert past_length is not None
            layer_past = torch.cat(layer_past, dim=-2)   # n_layer, 2, b, nh, len_past, dim_head
            past_shape = list(layer_past.shape)
            
            expected_shape = [
                len(self.blocks), # L
                2,  # past_key, past_value
                x.shape[0], # B
                self.encoder_num_heads, # nh 
                past_length, # T
                self.embed_dim//self.encoder_num_heads, # hs
            ]
            assert past_shape == expected_shape, f"{past_shape} =/= {expected_shape}"
        
        else:
            total_len = past_length + 1  # existing + current
            attn_mask = torch.zeros(total_len, total_len, device=x.device).bool()
            attn_mask[:, :self.buffer_size] = True

            attn_mask[self.buffer_size:, self.buffer_size:] = torch.tril(
                torch.ones((total_len - self.buffer_size, total_len - self.buffer_size), device=x.device)
            ).bool()
            

        position_embeddings = self.pos_embed[:, start_idx:end_idx]
        assert x.shape[1] == position_embeddings.shape[1], f"{x.shape[1]} =/= {position_embeddings.shape[1]}"
        x = x + position_embeddings

        presents = []
        for i, block in enumerate(self.blocks):
            if self.grad_checkpointing:
                x, present = checkpoint(
                    block, 
                    x, 
                    attn_mask=attn_mask,
                    layer_past=layer_past[i, ...] if layer_past is not None else None, 
                    return_present=True
                )
                
            else:
                x, present = block(
                    x, 
                    attn_mask=attn_mask,
                    layer_past=layer_past[i, ...] if layer_past is not None else None, 
                    return_present=True
                )

            presents.append(present)

        x = self.norm(x)
        if class_embedding is not None:
            x = x[:, self.buffer_size:]

        token_start_idx = start_idx-self.buffer_size if start_idx > 0 else 0
        token_end_idx = end_idx-self.buffer_size
        assert x.shape[1] == token_end_idx - token_start_idx, f"{x.shape[1]} =/= {token_end_idx - token_start_idx}"
        x = x + self.diffusion_pos_embed_learned[:, token_start_idx:token_end_idx]

        return x, torch.stack(presents) # n_layer, 2, b, nh, 1, dim_head
    
# End of Amazon addition.