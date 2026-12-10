"""EEG augmentations and SimCLR-style contrastive learning."""

import torch
from torch import nn
from torch.nn import functional as F

from model import EEGEncoder


def augment_eeg(
    x: torch.Tensor,
    mask_ratio: float = 0.2,
    noise_std: float = 0.1,
    shift_ratio: float = 0.1,
) -> torch.Tensor:
    """Apply independent element masking, Gaussian noise, and temporal rolls."""
    if x.ndim != 3:
        raise ValueError("EEG batch must have shape (batch, channels, time).")
    if not 0 <= mask_ratio <= 1 or noise_std < 0 or not 0 <= shift_ratio <= 1:
        raise ValueError("Augmentation ratios must be in [0, 1] and noise_std non-negative.")

    mask = torch.rand_like(x) >= mask_ratio
    augmented = x * mask
    if noise_std:
        augmented = augmented + torch.randn_like(augmented) * noise_std

    max_shift = int(x.shape[-1] * shift_ratio)
    if max_shift:
        shifts = torch.randint(
            -max_shift, max_shift + 1, (x.shape[0], 1), device=x.device
        )
        positions = torch.arange(x.shape[-1], device=x.device).unsqueeze(0)
        indices = (positions - shifts) % x.shape[-1]
        augmented = augmented.gather(
            2, indices[:, None, :].expand(-1, x.shape[1], -1)
        )
    return augmented


class ContrastiveEEGModel(nn.Module):
    def __init__(
        self,
        eeg_channels: int = 64,
        projection_dim: int = 128,
        dropout: float = 0.1,
        mask_ratio: float = 0.2,
        noise_std: float = 0.1,
        shift_ratio: float = 0.1,
    ):
        super().__init__()
        self.encoder = EEGEncoder(eeg_channels, dropout)
        self.projection_head = nn.Sequential(
            nn.Linear(self.encoder.embedding_dim, projection_dim),
            nn.BatchNorm1d(projection_dim),
            nn.ReLU(inplace=True),
            nn.Linear(projection_dim, projection_dim),
        )
        self.mask_ratio = mask_ratio
        self.noise_std = noise_std
        self.shift_ratio = shift_ratio

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        view_one = augment_eeg(
            x, self.mask_ratio, self.noise_std, self.shift_ratio
        )
        view_two = augment_eeg(
            x, self.mask_ratio, self.noise_std, self.shift_ratio
        )
        return self.projection_head(self.encoder(view_one)), self.projection_head(
            self.encoder(view_two)
        )


def nt_xent_loss(
    view_one: torch.Tensor,
    view_two: torch.Tensor,
    temperature: float = 0.5,
) -> torch.Tensor:
    """Compute symmetric NT-Xent loss with paired views as positives."""
    if view_one.shape != view_two.shape or view_one.ndim != 2:
        raise ValueError("Contrastive views must have matching (batch, features) shapes.")
    batch_size = view_one.shape[0]
    if batch_size < 2:
        raise ValueError("NT-Xent requires at least two samples per batch.")
    if temperature <= 0:
        raise ValueError("Temperature must be positive.")

    embeddings = F.normalize(torch.cat((view_one, view_two), dim=0), dim=1)
    similarities = embeddings @ embeddings.T / temperature
    diagonal = torch.eye(2 * batch_size, dtype=torch.bool, device=embeddings.device)
    similarities = similarities.masked_fill(diagonal, torch.finfo(similarities.dtype).min)
    positive_indices = torch.cat(
        (
            torch.arange(batch_size, 2 * batch_size, device=embeddings.device),
            torch.arange(batch_size, device=embeddings.device),
        )
    )
    return F.cross_entropy(similarities, positive_indices)
