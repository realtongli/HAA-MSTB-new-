"""Classical and neural controls for within-dataset benchmarks and CPU/GPU profiling."""

import torch
from torch import nn
from sklearn.ensemble import RandomForestClassifier


class MLPBaseline(nn.Module):
    def __init__(self, d, K):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, K),
        )

    def forward(self, x):
        return self.net(x)


class InputBlock(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.fc = nn.Linear(d, 128)
        self.bn = nn.BatchNorm1d(128)

    def forward(self, x):
        return self.bn(torch.relu(self.fc(x))).view(-1, 8, 16)


class CNNOnly(nn.Module):
    def __init__(self, d, K):
        super().__init__()
        self.inp = InputBlock(d)
        self.c1 = nn.Sequential(nn.Conv1d(8, 64, 1), nn.ReLU(), nn.BatchNorm1d(64))
        self.c3 = nn.Sequential(nn.Conv1d(8, 64, 3, padding=1), nn.ReLU(), nn.BatchNorm1d(64))
        self.fus = nn.Sequential(nn.Conv1d(128, 128, 3, padding=1), nn.ReLU(), nn.BatchNorm1d(128))
        self.head = nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, K))

    def forward(self, x):
        s = self.inp(x)
        h = self.fus(torch.cat([self.c1(s), self.c3(s)], 1))
        return self.head(h.mean(2))


class BiLSTMOnly(nn.Module):
    def __init__(self, d, K):
        super().__init__()
        self.inp = InputBlock(d)
        self.proj = nn.Linear(8, 128)
        self.lstm = nn.LSTM(128, 64, batch_first=True, bidirectional=True)
        self.bn = nn.BatchNorm1d(128)
        self.head = nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, K))

    def forward(self, x):
        s = self.proj(self.inp(x).transpose(1, 2))
        h = self.bn(self.lstm(s)[0].transpose(1, 2))
        return self.head(h.mean(2))


class MSCNNBiLSTM(nn.Module):
    def __init__(self, d, K, attn="none"):
        super().__init__()
        self.attn = attn
        self.inp = InputBlock(d)
        bn = attn != "none"
        self.c1 = nn.Sequential(
            nn.Conv1d(8, 64, 1), nn.ReLU(), *([nn.BatchNorm1d(64)] if bn else [])
        )
        self.c3 = nn.Sequential(
            nn.Conv1d(8, 64, 3, padding=1), nn.ReLU(), *([nn.BatchNorm1d(64)] if bn else [])
        )
        if attn == "se":
            self.se = nn.Sequential(nn.Linear(128, 16), nn.ReLU(), nn.Linear(16, 128), nn.Sigmoid())
        self.fus = nn.Sequential(nn.Conv1d(128, 128, 3, padding=1), nn.ReLU(), nn.BatchNorm1d(128))
        self.lstm = nn.LSTM(128, 64, batch_first=True, bidirectional=True)
        self.bn = nn.BatchNorm1d(128)
        if attn == "tf":
            self.mhsa = nn.MultiheadAttention(128, 4, batch_first=True)
            self.ln = nn.LayerNorm(128)
        self.head = nn.Sequential(nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, K))

    def forward(self, x):
        s = self.inp(x)
        h = torch.cat([self.c1(s), self.c3(s)], 1)
        if self.attn == "se":
            w = self.se(h.mean(2)) + self.se(h.amax(2))
            h = h * w.unsqueeze(2)
        h = self.fus(h).transpose(1, 2)
        h = self.bn(self.lstm(h)[0].transpose(1, 2)).transpose(1, 2)
        if self.attn == "tf":
            h = self.ln(h + self.mhsa(h, h, h, need_weights=False)[0])
        z = torch.cat([h.mean(1), h.amax(1)], 1)
        return self.head(z)


class CNNBiLSTM(nn.Module):
    """Single-scale convolution followed by a bidirectional LSTM and mean/max pooling."""

    def __init__(self, d, k):
        super().__init__()
        self.inp = InputBlock(d)
        self.conv = nn.Sequential(nn.Conv1d(8, 128, 3, padding=1), nn.ReLU(), nn.BatchNorm1d(128))
        self.lstm = nn.LSTM(128, 64, batch_first=True, bidirectional=True)
        self.norm = nn.BatchNorm1d(128)
        self.head = nn.Sequential(nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, k))

    def forward(self, x):
        conv = self.conv(self.inp(x)).transpose(1, 2)
        seq = self.norm(self.lstm(conv)[0].transpose(1, 2))
        return self.head(torch.cat((seq.mean(2), seq.amax(2)), dim=1))


BASELINE_NAMES = (
    "RF",
    "XGBoost",
    "MLP",
    "CNN-Only",
    "BiLSTM-Only",
    "CNN-BiLSTM",
    "MSCNN-BiLSTM",
    "MSCNN-BiLSTM+SE",
    "MSCNN-BiLSTM+Transformer",
)


def make_baseline(name, d, k, seed=42):
    """Return a neural classifier or a scikit-learn-compatible CPU estimator."""
    key = name.lower().replace(" ", "")
    if key in ("rf", "randomforest"):
        return RandomForestClassifier(n_estimators=100, max_depth=20, n_jobs=-1, random_state=seed)
    if key == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=128,
            max_depth=6,
            learning_rate=0.1,
            random_state=seed,
            n_jobs=4,
            eval_metric="mlogloss" if k > 2 else "logloss",
        )
    choices = {
        "mlp": MLPBaseline,
        "cnn-only": CNNOnly,
        "cnnonly": CNNOnly,
        "bilstm-only": BiLSTMOnly,
        "bilstmonly": BiLSTMOnly,
        "cnn-bilstm": CNNBiLSTM,
        "mscnn-bilstm": MSCNNBiLSTM,
        "mscnn-bilstm+se": lambda d, k: MSCNNBiLSTM(d, k, "se"),
        "mscnn-bilstm+transformer": lambda d, k: MSCNNBiLSTM(d, k, "tf"),
    }
    if key not in choices:
        raise ValueError(f"Unknown baseline {name!r}. Choices are {BASELINE_NAMES}")
    return choices[key](d, k)
