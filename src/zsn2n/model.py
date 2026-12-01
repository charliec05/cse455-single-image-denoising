"""ZS-N2N network and fixed paired downsampling."""

import torch
from torch import nn


class NoisePredictor(nn.Module):
    """Predict RGB noise with two spatial convolutions and a linear output layer.

    Width, activation slope, biases, and zero padding are reproduction choices;
    the paper does not specify these implementation details.
    """

    def __init__(self, hidden_channels: int = 48, negative_slope: float = 0.2):
        super().__init__()
        if hidden_channels < 1:
            raise ValueError("hidden_channels must be positive")
        if not 0 <= negative_slope < 1:
            raise ValueError("negative_slope must be in [0, 1)")
        self.conv1 = nn.Conv2d(3, hidden_channels, 3, padding=1, bias=True)
        self.conv2 = nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1, bias=True)
        self.conv3 = nn.Conv2d(hidden_channels, 3, 1, bias=True)
        self.activation = nn.LeakyReLU(negative_slope=negative_slope)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        hidden = self.activation(self.conv1(image))
        hidden = self.activation(self.conv2(hidden))
        return self.conv3(hidden)


def pair_downsample(image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return anti-diagonal and diagonal means of disjoint 2-by-2 blocks."""
    if image.ndim != 4:
        raise ValueError("image must have shape BCHW")
    height, width = image.shape[-2:]
    if height < 2 or width < 2 or height % 2 or width % 2:
        raise ValueError("paired downsampling requires positive even height and width")
    first = (image[..., 0::2, 1::2] + image[..., 1::2, 0::2]) * 0.5
    second = (image[..., 0::2, 0::2] + image[..., 1::2, 1::2]) * 0.5
    return first, second
