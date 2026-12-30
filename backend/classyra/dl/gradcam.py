"""Grad-CAM: which parts of a picture raised a class score, read from the last convolution stage.

Selvaraju et al., 2017. The map is coarse (the size of that stage) and shows where the network's
score came from, not whether the reason is a good one.
"""

import numpy as np
import torch
from PIL import Image
from torch import nn

# colour stops from cold to hot
_RAMP = np.array([[40, 11, 84], [101, 21, 110], [159, 42, 99], [212, 72, 66], [245, 125, 21], [250, 193, 39],
                  [252, 255, 164]], dtype=np.float32)


def target_layer(model: nn.Module) -> tuple[str, nn.Module]:
    """The last stage that still has a height and a width."""
    for name in ("layer4", "features"):  # ResNet; SmallCNN and MobileNet
        if hasattr(model, name):
            return name, getattr(model, name)
    raise ValueError("This network has no convolution stage over a picture.")


def heatmap(model: nn.Module, pixels: torch.Tensor, output: int, sign: float = 1.0) -> np.ndarray:
    """(height, width) in 0..1 for one normalized picture of shape (3, H, W). All zero when nothing raised the score.

    `output` is the logit to explain; `sign` is -1 for the negative class of a single-logit binary model.
    """
    model.eval()
    _, layer = target_layer(model)
    kept = []
    handle = layer.register_forward_hook(lambda _module, _inputs, made: kept.append(made))
    try:
        with torch.enable_grad():
            # asking for the input's gradient keeps the graph even when the backbone is frozen
            logits = model(pixels.unsqueeze(0).detach().clone().requires_grad_(True))
            activations = kept[0]
            (gradients,) = torch.autograd.grad(sign * logits[0, output], activations)
    finally:
        handle.remove()
    weights = gradients.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * activations).sum(dim=1))[0].detach().float().cpu().numpy()
    peak = float(cam.max())
    return cam / peak if peak > 0 else np.zeros_like(cam)


def overlay(picture: Image.Image, cam: np.ndarray, size: int) -> tuple[Image.Image, Image.Image]:
    """(the picture, the picture with the map over it), both at `size`. Cold places keep the picture visible."""
    base = picture.resize((size, size), Image.Resampling.BILINEAR).convert("RGB")
    grid = Image.fromarray(np.round(cam * 255).astype(np.uint8)).resize((size, size), Image.Resampling.BILINEAR)
    heat = np.asarray(grid, dtype=np.float32) / 255
    place = heat * (len(_RAMP) - 1)
    low = np.floor(place).astype(int).clip(0, len(_RAMP) - 2)
    colours = _RAMP[low] + (_RAMP[low + 1] - _RAMP[low]) * (place - low)[..., None]
    alpha = (0.75 * heat)[..., None]
    mixed = np.asarray(base, dtype=np.float32) * (1 - alpha) + colours * alpha
    return base, Image.fromarray(np.round(mixed).astype(np.uint8))
