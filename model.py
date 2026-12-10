"""CNN–Transformer classifier for two-class motor imagery EEG."""

import torch
from torch import nn
from torch.nn import functional as F


class PositionalEncoding(nn.Module):
    def __init__(self, embedding_dim: int, dropout: float, max_length: int = 1000):
        super().__init__()
        positions = torch.arange(max_length, dtype=torch.float32).reshape(-1, 1)
        scales = torch.pow(
            10000,
            torch.arange(0, embedding_dim, 2, dtype=torch.float32) / embedding_dim,
        )
        angles = positions / scales
        encoding = torch.zeros(1, max_length, embedding_dim)
        encoding[:, :, 0::2] = torch.sin(angles)
        encoding[:, :, 1::2] = torch.cos(angles)
        self.register_buffer("encoding", encoding)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] > self.encoding.shape[1]:
            raise ValueError(
                f"Sequence length {x.shape[1]} exceeds positional encoding limit "
                f"{self.encoding.shape[1]}."
            )
        return self.dropout(x + self.encoding[:, : x.shape[1]])


class TransformerBlock(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        feedforward_dim: int,
        dropout: float,
    ):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embedding_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.feedforward = nn.Sequential(
            nn.Linear(embedding_dim, feedforward_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(feedforward_dim, embedding_dim),
        )
        self.norm_attention = nn.LayerNorm(embedding_dim)
        self.norm_feedforward = nn.LayerNorm(embedding_dim)
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attended, _ = self.attention(x, x, x, need_weights=False)
        x = self.norm_attention(
            x + F.dropout(attended, self.dropout, training=self.training)
        )
        transformed = self.feedforward(x)
        return self.norm_feedforward(
            x + F.dropout(transformed, self.dropout, training=self.training)
        )


class EEGEncoder(nn.Module):
    def __init__(self, eeg_channels: int = 64, dropout: float = 0.1):
        super().__init__()
        embedding_dim = eeg_channels * 2
        self.eeg_channels = eeg_channels
        self.dropout_rate = dropout
        self.embedding_dim = embedding_dim
        self.convolution = nn.Sequential(
            nn.Conv1d(eeg_channels, eeg_channels, 11, padding=5, bias=False),
            nn.BatchNorm1d(eeg_channels),
            nn.ReLU(inplace=True),
            nn.Dropout1d(dropout),
            nn.Conv1d(eeg_channels, embedding_dim, 11, padding=5, bias=False),
            nn.BatchNorm1d(embedding_dim),
        )
        self.transformer = nn.Sequential(
            PositionalEncoding(embedding_dim, dropout),
            TransformerBlock(embedding_dim, 4, max(eeg_channels // 8, 8), dropout),
            TransformerBlock(embedding_dim, 4, max(eeg_channels // 8, 8), dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1] != self.eeg_channels:
            raise ValueError(
                f"Expected input shaped (batch, {self.eeg_channels}, time), "
                f"received {tuple(x.shape)}."
            )
        x = self.convolution(x).transpose(1, 2)
        x = self.transformer(x).mean(dim=1)
        return x


class EEGClassifier(nn.Module):
    def __init__(self, eeg_channels: int = 64, dropout: float = 0.1):
        super().__init__()
        self.eeg_channels = eeg_channels
        self.dropout_rate = dropout
        self.encoder = EEGEncoder(eeg_channels, dropout)
        self.classifier = nn.Sequential(
            nn.Linear(self.encoder.embedding_dim, eeg_channels // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(eeg_channels // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.encoder(x))
