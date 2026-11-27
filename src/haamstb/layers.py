"""Train-fitted flow tokenization and the two attention layers specific to HAA."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class FastPerFeaturePLE(nn.Module):
    """Learn a separate ramp embedding per column, then mix columns into tokens."""

    def __init__(
        self, num_features: int, bins: int = 12, embed_dim: int = 12, latent_tokens: int = 32
    ):
        super().__init__()
        self.num_features = num_features
        self.bins = bins
        self.register_buffer("edges", torch.zeros(num_features, bins + 1))
        self.register_buffer("inv_widths", torch.ones(num_features, bins))
        self.register_buffer("active", torch.ones(num_features, bins))
        self.weight = nn.Parameter(torch.empty(num_features, bins + 1, embed_dim))
        self.bias = nn.Parameter(torch.zeros(1, num_features, embed_dim))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.token_mixer = nn.Linear(num_features, latent_tokens)
        self.bn = nn.BatchNorm1d(embed_dim)

    @torch.no_grad()
    def fit_bins(self, x_train):
        """Fit empirical quantiles; constant columns have no active ramp bins."""
        if torch.is_tensor(x_train):
            x_train = x_train.detach().cpu().numpy()
        values = np.asarray(x_train)
        if values.ndim != 2 or values.shape[1] != self.num_features or not len(values):
            raise ValueError("Expected a nonempty training matrix with one column per feature")
        if not np.isfinite(values).all():
            raise ValueError("Fit bins after imputation and scaling")
        edges = np.quantile(values, np.linspace(0, 1, self.bins + 1), axis=0).T.astype(np.float32)
        for row in edges:
            unique = np.unique(row)
            row[: len(unique)] = unique
            row[len(unique) :] = unique[-1]
        self.edges.copy_(torch.as_tensor(edges))
        widths = self.edges[:, 1:] - self.edges[:, :-1]
        active = widths > 1e-7
        self.active.copy_(active)
        self.inv_widths.copy_(torch.where(active, widths.clamp_min(1e-7).reciprocal(), 0.0))
        return self

    def feature_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        """Return the per-column embeddings [batch, channels, features] before mixing."""
        ramps = ((x.unsqueeze(-1) - self.edges[:, :-1]) * self.inv_widths).clamp(0, 1) * self.active
        basis = torch.cat((x.unsqueeze(-1), ramps), dim=-1)
        embedded = torch.bmm(basis.transpose(0, 1), self.weight).transpose(0, 1)
        return F.relu(embedded + self.bias).transpose(1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(self.token_mixer(self.feature_embeddings(x)))


class ResidualCBAM1D(nn.Module):
    """Channel and spatial gating with an identity residual and batch normalization."""

    def __init__(self, channels: int = 64, reduction: int = 8, kernel: int = 7):
        super().__init__()
        self.channel = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(),
            nn.Linear(channels // reduction, channels),
        )
        self.spatial = nn.Conv1d(2, 1, kernel_size=kernel, padding=kernel // 2)
        self.norm = nn.BatchNorm1d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = torch.sigmoid(self.channel(x.mean(2)) + self.channel(x.amax(2)))
        gated = x * gate.unsqueeze(2)
        pooled = torch.stack((gated.mean(1), gated.amax(1)), dim=1)
        return self.norm(x + gated * torch.sigmoid(self.spatial(pooled)))


class SmoothedSAP(nn.Module):
    """Linear self-attention pooling with shrinkage toward a uniform token prior."""

    def __init__(self, channels: int = 64, gamma: float = 0.25):
        super().__init__()
        if not 0 <= gamma <= 1:
            raise ValueError("gamma must be between 0 and 1")
        self.scorer = nn.Linear(channels, 1)
        self.temperature = math.sqrt(channels)
        self.gamma = gamma

    def weights(self, seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw = (self.scorer(seq).squeeze(-1) / self.temperature).softmax(dim=1)
        smoothed = (1.0 - self.gamma) / seq.size(1) + self.gamma * raw
        return raw, smoothed

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        _, smoothed = self.weights(seq)
        return (seq * smoothed.unsqueeze(-1)).sum(1)
