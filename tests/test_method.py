import numpy as np
import pytest
import random
import torch
from torch import nn

from zsn2n import DenoiseConfig, NoisePredictor, denoise, loss_components, pair_downsample


def test_downsampling_uses_disjoint_diagonals_per_channel():
    block = torch.tensor([[1.0, 2.0], [3.0, 8.0]])
    image = torch.stack([block, block + 10, block + 20]).unsqueeze(0)
    first, second = pair_downsample(image)
    torch.testing.assert_close(first.flatten(), torch.tensor([2.5, 12.5, 22.5]))
    torch.testing.assert_close(second.flatten(), torch.tensor([4.5, 14.5, 24.5]))


def test_constant_signal_is_preserved_by_downsampling():
    image = torch.full((1, 3, 6, 8), 0.37)
    first, second = pair_downsample(image)
    assert first.shape == (1, 3, 3, 4)
    torch.testing.assert_close(first, torch.full_like(first, 0.37))
    torch.testing.assert_close(second, first)


class ZeroNoise(nn.Module):
    def forward(self, image):
        return torch.zeros_like(image)


def test_zero_noise_prediction_has_expected_losses():
    image = torch.arange(48, dtype=torch.float32).reshape(1, 3, 4, 4).square() / 1000
    first, second = pair_downsample(image)
    terms = loss_components(ZeroNoise(), image)
    torch.testing.assert_close(terms.residual, ((first - second) ** 2).mean())
    torch.testing.assert_close(terms.consistency, torch.tensor(0.0))
    torch.testing.assert_close(terms.total, terms.residual)
    constant_terms = loss_components(ZeroNoise(), torch.full_like(image, 0.4))
    torch.testing.assert_close(constant_terms.total, torch.tensor(0.0))


class SquaredNoise(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.3, dtype=torch.float64))

    def forward(self, image):
        return self.scale * image.square()


def test_consistency_gradient_includes_both_network_paths():
    image = torch.arange(48, dtype=torch.float64).reshape(1, 3, 4, 4) / 47
    model = SquaredNoise()
    terms = loss_components(model, image)
    gradient, = torch.autograd.grad(terms.consistency, model.scale)
    first, second = pair_downsample(image)
    first_square, second_square = pair_downsample(image.square())
    expected = model.scale * (
        (first_square - first.square()).square().mean()
        + (second_square - second.square()).square().mean()
    )
    torch.testing.assert_close(gradient, expected)


def test_zero_consistency_weight_removes_full_resolution_forward():
    class RecordingNoise(nn.Module):
        def __init__(self):
            super().__init__()
            self.shapes = []

        def forward(self, image):
            self.shapes.append(tuple(image.shape[-2:]))
            return image * 0.1

    model = RecordingNoise()
    terms = loss_components(model, torch.ones(1, 3, 8, 8), consistency_weight=0)
    assert model.shapes == [(4, 4), (4, 4)]
    torch.testing.assert_close(terms.total, terms.residual)
    assert terms.consistency.item() == 0


def test_default_network_preserves_shape_and_declared_size():
    model = NoisePredictor()
    assert sum(parameter.numel() for parameter in model.parameters()) == 22275
    assert model(torch.zeros(1, 3, 8, 10)).shape == (1, 3, 8, 10)


def test_cpu_denoising_is_repeatable_and_checkpointed():
    image = np.random.default_rng(7).normal(0.5, 0.15, (8, 8, 3)).astype(np.float32)
    original = image.copy()
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    config = DenoiseConfig(steps=3, hidden_channels=4, seed=17, lr_step=2)
    first = denoise(image, config, checkpoint_steps=(0, 1))
    second = denoise(image, config, checkpoint_steps=(0, 1))
    np.testing.assert_array_equal(image, original)
    np.testing.assert_array_equal(first.output, second.output)
    assert random.getstate() == python_state
    np.testing.assert_equal(np.random.get_state(), numpy_state)
    torch.testing.assert_close(torch.random.get_rng_state(), torch_state)
    assert [item.step for item in first.checkpoints] == [0, 1, 3]
    assert first.checkpoints[-1].learning_rate == pytest.approx(0.0005)
    assert first.output.shape == image.shape
    assert first.output.dtype == np.float32
    times = [item.elapsed_seconds for item in first.checkpoints]
    assert times == sorted(times)
    assert first.elapsed_seconds >= times[-1]


@pytest.mark.parametrize("shape", [(3, 4, 3), (4, 3, 3), (4, 4, 1)])
def test_invalid_image_shapes_are_rejected(shape):
    with pytest.raises(ValueError):
        denoise(np.zeros(shape, dtype=np.float32), DenoiseConfig(steps=1))


def test_invalid_checkpoint_does_not_start_a_run():
    with pytest.raises(ValueError, match="checkpoint"):
        denoise(np.zeros((4, 4, 3), dtype=np.float32), DenoiseConfig(steps=1), (2,))
