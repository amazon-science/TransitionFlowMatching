import torch 
import numpy as np 
from PIL import Image
from torchvision.utils import make_grid

def torch_to_pil(tensor):
    tensor = make_grid(
        tensor, normalize=True, 
        value_range=(-1, 1),
    )

    ndarr = tensor.mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).to("cpu", torch.uint8).numpy()
    im = Image.fromarray(ndarr)

    return im

@torch.no_grad()
def token_to_latent(token, vae):
    """
    Convert token to latent space using VAE decoder.
    Args:
        token (torch.Tensor): Input token tensor of shape (B, num_tokens).
        vae (AutoencoderKL): Pretrained VAE model.
    Returns:
        torch.Tensor: Decoded latent tensor of shape (B, C, H, W).
    """
    _sampled_images = vae.decode(token / 0.2325)

    return _sampled_images