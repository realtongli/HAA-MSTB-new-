"""Hierarchical attentive aggregation with a multi-scale token backbone."""

import torch
from torch import nn

from .layers import FastPerFeaturePLE, ResidualCBAM1D, SmoothedSAP


class HAAMSTB(nn.Module):
    """Unified flow classifier and its parameter-matched placement controls."""

    VARIANTS = ("haa", "post_cbam", "wo_cbam", "wo_mhsa", "wo_sap", "se", "gap", "transformer")

    def __init__(
        self,
        num_features: int,
        num_classes: int,
        variant: str = "haa",
        feat_drop: float = 0.05,
        gamma: float = 0.25,
    ):
        super().__init__()
        if variant not in self.VARIANTS:
            raise ValueError(f"Unknown model variant {variant!r}. Choices are {self.VARIANTS}")
        self.variant = variant
        self.feat_drop = feat_drop
        self.enc = FastPerFeaturePLE(num_features)
        self.branches = nn.ModuleList(
            nn.Sequential(nn.Conv1d(12, 32, k, padding=k // 2), nn.BatchNorm1d(32), nn.ReLU())
            for k in (3, 5, 7)
        )
        self.fusion = nn.Sequential(
            nn.Conv1d(96, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.15)
        )
        self.cbam = (
            ResidualCBAM1D() if variant in ("haa", "post_cbam", "wo_mhsa", "wo_sap") else None
        )
        self.se = (
            nn.Sequential(nn.Linear(64, 8), nn.ReLU(), nn.Linear(8, 64), nn.Sigmoid())
            if variant == "se"
            else None
        )
        self.bilstm = nn.LSTM(64, 32, bidirectional=True, batch_first=True)
        self.lstm_drop = nn.Dropout(0.20)
        if variant in ("haa", "post_cbam", "wo_cbam", "wo_sap", "transformer"):
            self.mhsa = nn.MultiheadAttention(64, 4, dropout=0.10, batch_first=True)
            self.norm = nn.LayerNorm(64)
        else:
            self.mhsa = None
            self.norm = None
        self.sap = (
            SmoothedSAP(64, gamma)
            if variant in ("haa", "post_cbam", "wo_cbam", "wo_mhsa")
            else None
        )
        self.head = nn.Sequential(
            nn.Linear(64, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(64, num_classes),
        )

    def fit_bins(self, x_train):
        self.enc.fit_bins(x_train)
        return self

    def _sequence(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and self.feat_drop > 0:
            x = x * (torch.rand_like(x) >= self.feat_drop).to(x.dtype)
        tokens = self.enc(x)
        conv = self.fusion(torch.cat([branch(tokens) for branch in self.branches], dim=1))
        if self.cbam is not None and self.variant != "post_cbam":
            conv = self.cbam(conv)
        seq, _ = self.bilstm(conv.transpose(1, 2))
        seq = self.lstm_drop(seq)
        if self.cbam is not None and self.variant == "post_cbam":
            seq = self.cbam(seq.transpose(1, 2)).transpose(1, 2)
        if self.se is not None:
            seq = seq * self.se(seq.mean(1)).unsqueeze(1)
        if self.mhsa is not None:
            attended, _ = self.mhsa(seq, seq, seq, need_weights=False)
            seq = self.norm(seq + attended)
        return seq

    def attention_weights(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return raw and uniform-smoothed SAP weights, both shaped [batch, tokens]."""
        if self.sap is None:
            raise ValueError(f"The {self.variant!r} variant uses mean pooling")
        return self.sap.weights(self._sequence(x))

    def selective_weights(self, x: torch.Tensor) -> torch.Tensor:
        """Softmax of the SAP scores without the temperature, the distribution shown in the paper's
        pooling figure (the classifier itself uses the temperature-scaled, smoothed weights)."""
        if self.sap is None:
            raise ValueError(f"The {self.variant!r} variant uses mean pooling")
        return self.sap.scorer(self._sequence(x)).squeeze(-1).softmax(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq = self._sequence(x)
        embedding = self.sap(seq) if self.sap is not None else seq.mean(dim=1)
        return self.head(embedding)
