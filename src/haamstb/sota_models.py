"""Flow-based comparator models and model-side deployment workloads.

Packet image and token inputs for the profiler use synthetic data.
"""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB

from .model import HAAMSTB


class MLPMixerIDS(nn.Module):
    """Zheng et al. (Computer Networks 2024): Patch/Token & Channel MLP-Mixer for flow classification."""

    def __init__(
        self, in_dim: int, num_classes: int, patch_size: int = 4, dim: int = 64, depth: int = 3
    ):
        super().__init__()
        self.patch_size = patch_size
        self.n_patches = int(math.ceil(in_dim / patch_size))
        self.pad = self.n_patches * patch_size - in_dim
        self.stem = nn.Linear(patch_size, dim)
        self.blocks = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "ln1": nn.LayerNorm(dim),
                        "tok": nn.Sequential(
                            nn.Linear(self.n_patches, self.n_patches * 2),
                            nn.GELU(),
                            nn.Dropout(0.15),
                            nn.Linear(self.n_patches * 2, self.n_patches),
                        ),
                        "ln2": nn.LayerNorm(dim),
                        "chn": nn.Sequential(
                            nn.Linear(dim, dim * 2),
                            nn.GELU(),
                            nn.Dropout(0.15),
                            nn.Linear(dim * 2, dim),
                        ),
                    }
                )
                for _ in range(depth)
            ]
        )
        self.ln_out = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad > 0:
            x = F.pad(x, (0, self.pad))
        h = self.stem(x.view(x.size(0), self.n_patches, self.patch_size))
        for blk in self.blocks:
            h = h + blk["tok"](blk["ln1"](h).transpose(1, 2)).transpose(1, 2)
            h = h + blk["chn"](blk["ln2"](h))
        return self.head(self.ln_out(h).mean(dim=1))


class CNNLSTM_Bamber2025(nn.Module):
    """Bamber et al. (Computers & Security 2025): Stacked 1D-CNN + MaxPool + LSTM hybrid detector."""

    def __init__(self, in_dim: int, num_classes: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Dropout(0.20),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Dropout(0.20),
        )
        self.lstm = nn.LSTM(128, 64, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(64, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x.unsqueeze(1)).transpose(1, 2)
        out, _ = self.lstm(h)
        return self.head(out[:, -1, :])


class CNNBiLSTMTrans_Zhang2025(nn.Module):
    """Zhang et al. (2025): Single-scale 1D-CNN + BiLSTM + Transformer encoder + GAP."""

    def __init__(self, in_dim: int, num_classes: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.20),
        )
        self.bilstm = nn.LSTM(64, 32, bidirectional=True, batch_first=True)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=64, nhead=4, dim_feedforward=128, dropout=0.15, batch_first=True
        )
        self.trans = nn.TransformerEncoder(enc_layer, num_layers=1)
        self.head = nn.Sequential(
            nn.Linear(64, 64), nn.ReLU(inplace=True), nn.Dropout(0.20), nn.Linear(64, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x.unsqueeze(1)).transpose(1, 2)
        seq, _ = self.bilstm(h)
        seq = self.trans(seq)
        return self.head(seq.mean(dim=1))


class ResNeXtBlock2D(nn.Module):
    def __init__(self, ch: int = 32, groups: int = 8):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(ch, ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, kernel_size=3, padding=1, groups=groups, bias=False),
            nn.BatchNorm2d(ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(x + self.block(x), inplace=True)


class FLSPPMRXt_Zhao2026(nn.Module):
    """Zhao et al. (Computers & Security 2026): Flow-to-2D-Image + Multi-Scale SPP + ResNeXt."""

    def __init__(self, in_dim: int, num_classes: int):
        super().__init__()
        self.side = int(math.ceil(math.sqrt(in_dim)))
        self.pad = self.side * self.side - in_dim
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.rx1 = ResNeXtBlock2D(32, groups=8)
        self.rx2 = ResNeXtBlock2D(32, groups=8)
        # Spatial Pyramid Pooling (1x1, 2x2, 3x3 -> 14 bins * 32 ch = 448)
        self.head = nn.Sequential(
            nn.Linear(32 * (1 + 4 + 9), 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad > 0:
            x = F.pad(x, (0, self.pad))
        img = x.view(x.size(0), 1, self.side, self.side)
        f = self.rx2(self.rx1(self.stem(img)))
        p1 = F.adaptive_avg_pool2d(f, (1, 1)).flatten(1)
        p2 = F.adaptive_avg_pool2d(f, (2, 2)).flatten(1)
        p3 = F.adaptive_avg_pool2d(f, (3, 3)).flatten(1)
        return self.head(torch.cat([p1, p2, p3], dim=1))


class MAFFlow_Saidane2026(nn.Module):
    """Saidane et al. (Computer Networks 2026, flow-adapted):
    Token embedding -> FNet Fourier mixing encoder -> Short/Long/Global Multi-Scale Attention Fusion.
    """

    def __init__(self, in_dim: int, num_classes: int, dim: int = 64):
        super().__init__()
        self.embed = nn.Linear(1, dim)
        self.pos = nn.Parameter(torch.zeros(1, in_dim, dim))
        self.ln1 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2), nn.GELU(), nn.Dropout(0.15), nn.Linear(dim * 2, dim)
        )
        self.ln2 = nn.LayerNorm(dim)
        self.short_attn = nn.MultiheadAttention(dim, 4, dropout=0.10, batch_first=True)
        self.long_attn = nn.MultiheadAttention(dim, 4, dropout=0.10, batch_first=True)
        self.glob_attn = nn.MultiheadAttention(dim, 4, dropout=0.10, batch_first=True)
        self.scale_gate = nn.Linear(dim * 3, 3)
        idx = torch.arange(in_dim)
        self.register_buffer("local_mask", (idx[:, None] - idx[None, :]).abs() > 3)
        self.head = nn.Sequential(
            nn.Linear(dim, 64), nn.GELU(), nn.Dropout(0.20), nn.Linear(64, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embed(x.unsqueeze(-1)) + self.pos
        # FNet Fourier mixing block (cast to fp32 for non-power-of-2 cuFFT support)
        h = self.ln1(h + torch.fft.fft2(h.float()).real.to(h.dtype))
        h = self.ln2(h + self.ffn(h))
        # Three-scale attention branches (short local, downsampled long, global summary)
        s_short = self.short_attn(h, h, h, attn_mask=self.local_mask, need_weights=False)[0].mean(1)
        h_down = F.avg_pool1d(h.transpose(1, 2), kernel_size=4, stride=4, ceil_mode=True).transpose(
            1, 2
        )
        s_long = self.long_attn(h_down, h_down, h_down, need_weights=False)[0].mean(1)
        s_glob = self.glob_attn(h.mean(1, keepdim=True), h, h, need_weights=False)[0][:, 0]
        stack = torch.stack([s_short, s_long, s_glob], dim=1)  # [B, 3, D]
        w = self.scale_gate(stack.flatten(1)).softmax(dim=1).unsqueeze(-1)
        return self.head((stack * w).sum(dim=1))


class CBAM2D(nn.Module):
    def __init__(self, ch: int, r: int = 8):
        super().__init__()
        mid = max(4, ch // r)
        self.mlp = nn.Sequential(nn.Linear(ch, mid), nn.ReLU(inplace=True), nn.Linear(mid, ch))
        self.sp = nn.Conv2d(2, 1, kernel_size=7, padding=3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cg = (
            torch.sigmoid(self.mlp(x.mean((2, 3))) + self.mlp(x.amax((2, 3))))
            .unsqueeze(-1)
            .unsqueeze(-1)
        )
        x = x * cg
        sg = torch.sigmoid(self.sp(torch.stack([x.mean(1), x.amax(1)], dim=1)))
        return x * sg


class MFRAutoEncoder(nn.Module):
    """Single frequency-branch CBAM-CNN Autoencoder on 8x40x40 flow grayscale tensor (Lian et al., PR 2025)."""

    def __init__(self, in_ch: int = 8):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            CBAM2D(32),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            CBAM2D(64),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            CBAM2D(128),
        )
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, in_ch, 3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rec = self.dec(self.enc(x))
        return (x - rec).abs().mean((1, 2, 3))


class MFR_PR2025(nn.Module):
    """5-branch Multi-Frequency Reconstruction (original + D_r in {4, 8, 12, 16}, Sec. 3.2-3.3 of Lian et al., PR'25)."""

    def __init__(self):
        super().__init__()
        self.branches = nn.ModuleList([MFRAutoEncoder(8) for _ in range(5)])
        yy, xx = torch.meshgrid(torch.arange(40) - 20.0, torch.arange(40) - 20.0, indexing="ij")
        dist = torch.sqrt(yy**2 + xx**2)
        masks = torch.stack(
            [(dist <= r).float() for r in (4.0, 8.0, 12.0, 16.0)], dim=0
        )  # [4, 40, 40]
        self.register_buffer("masks", masks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 8, 40, 40]
        spec = torch.fft.fftshift(torch.fft.fft2(x), dim=(-2, -1))
        scores = self.branches[0](x)
        for idx in range(4):
            filt = torch.fft.ifft2(torch.fft.ifftshift(spec * self.masks[idx], dim=(-2, -1))).real
            scores = scores + self.branches[idx + 1](filt)
        return scores / 5.0


class UnDiff_WWW2025(nn.Module):
    """UnDiff (Lian et al., WWW 2025): 8x40x40 multi-channel packet image + 2D FFT low-pass + CBAM-AE + Evidential head."""

    def __init__(self):
        super().__init__()
        self.ae_enc = nn.Sequential(
            nn.Conv2d(8, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            CBAM2D(32),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            CBAM2D(64),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            CBAM2D(128),
        )
        self.ae_dec = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 8, 3, padding=1),
            nn.Sigmoid(),
        )
        self.unc_enc = nn.Sequential(
            nn.Conv2d(8, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 4),
        )
        yy, xx = torch.meshgrid(torch.arange(40) - 20.0, torch.arange(40) - 20.0, indexing="ij")
        self.register_buffer("lpf", (torch.sqrt(yy**2 + xx**2) <= 10.0).float())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        spec = torch.fft.fftshift(torch.fft.fft2(x), dim=(-2, -1))
        xf = torch.fft.ifft2(torch.fft.ifftshift(spec * self.lpf, dim=(-2, -1))).real
        z = self.ae_enc(xf)
        rec = self.ae_dec(z)
        nig = F.softplus(self.unc_enc(xf)) + 1e-3
        # Epistemic uncertainty beta / (v * (alpha - 1)) + reconstruction score
        epistemic = nig[:, 3] / (nig[:, 1] * (nig[:, 2] + 1.0))
        return epistemic + (xf - rec).pow(2).mean((1, 2, 3))


class LocalGlobalWindowAttn(nn.Module):
    def __init__(self, ch: int, heads: int = 4):
        super().__init__()
        self.local_conv = nn.Conv2d(ch, ch, 3, padding=1)
        self.ln = nn.LayerNorm(ch)
        self.mha = nn.MultiheadAttention(ch, heads, batch_first=True)
        self.proj = nn.Linear(ch, ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        loc = F.gelu(self.local_conv(x))
        B, C, H, W = loc.shape
        tok = self.ln(loc.flatten(2).transpose(1, 2))
        glo = (
            self.proj(self.mha(tok, tok, tok, need_weights=False)[0])
            .transpose(1, 2)
            .view(B, C, H, W)
        )
        return x + loc + glo


class ConMD_TIFS2026(nn.Module):
    """ConMD (Lian et al., IEEE TIFS 2026): 8x40x40 PCAP byte image + Teacher & Student Local-Global Attention AE."""

    def __init__(self):
        super().__init__()
        self.t_enc = nn.Sequential(
            nn.Conv2d(8, 32, 3, padding=1),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.GELU(),
        )
        self.t_dec = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1),
            nn.GELU(),
            nn.Conv2d(32, 8, 3, padding=1),
            nn.Sigmoid(),
        )
        self.s_c1 = nn.Conv2d(8, 32, 3, padding=1)
        self.s_a1 = LocalGlobalWindowAttn(32, 2)
        self.s_c2 = nn.Conv2d(32, 64, 3, padding=1)
        self.s_a2 = LocalGlobalWindowAttn(64, 4)
        self.s_c3 = nn.Conv2d(64, 128, 3, padding=1)
        self.s_dec = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1),
            nn.GELU(),
            nn.Conv2d(32, 8, 3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tl = self.t_enc(x)
        tr = self.t_dec(tl)
        s = F.max_pool2d(self.s_a1(F.gelu(self.s_c1(x))), 2)
        s = F.max_pool2d(self.s_a2(F.gelu(self.s_c2(s))), 2)
        sl = F.gelu(self.s_c3(s))
        sr = self.s_dec(sl)
        return (
            (x - sr).pow(2).mean((1, 2, 3))
            + 0.25 * (tl - sl).pow(2).mean((1, 2, 3))
            + 0.1 * (tr - sr).pow(2).mean((1, 2, 3))
        )


class MixerBlock(nn.Module):
    def __init__(self, n_tok: int, dim: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.tok = nn.Sequential(
            nn.Linear(n_tok, n_tok * 2), nn.GELU(), nn.Linear(n_tok * 2, n_tok)
        )
        self.ln2 = nn.LayerNorm(dim)
        self.chn = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.tok(self.ln1(x).transpose(1, 2)).transpose(1, 2)
        return x + self.chn(self.ln2(x))


class MultiViewMixer_COMNET2024(nn.Module):
    """Zheng et al. (Comput. Netw. 2024): 3-view packet (1500-B) + flow (101-D) hierarchical MLP-Mixer."""

    def __init__(self, flow_dim: int = 101, K: int = 11, dim: int = 128):
        super().__init__()
        if flow_dim != 101:
            raise ValueError("The multiview workload expects 101 flow features")
        # View 1: Header bytes (64->16 patches), View 2: Payload bytes (1436->64 patches), View 3: Flow stats (101->15 patches)
        self.v1 = nn.Linear(4, dim)
        self.v2 = nn.Linear(23, dim)
        self.v3 = nn.Linear(7, dim)
        n_tok = 16 + 64 + 15  # 95 multi-view tokens
        self.shared_mixer = MixerBlock(n_tok, dim)
        self.parent_mixer = MixerBlock(n_tok, dim)
        self.child_mixer = MixerBlock(n_tok, dim)
        self.parent_head = nn.Linear(dim, 2)
        self.child_head = nn.Linear(dim, K)

    def forward(self, pkt_and_flow: torch.Tensor) -> torch.Tensor:
        # pkt_and_flow: [B, 1601] (1500 packet bytes + 101 flow stats)
        hdr = self.v1(pkt_and_flow[:, :64].view(-1, 16, 4))
        pay = self.v2(F.pad(pkt_and_flow[:, 64:1500], (0, 36)).view(-1, 64, 23))
        flw = self.v3(F.pad(pkt_and_flow[:, 1500:], (0, 4)).view(-1, 15, 7))
        h = self.shared_mixer(torch.cat([hdr, pay, flw], dim=1))
        hp = self.parent_mixer(h)
        hc = self.child_mixer(h + hp)
        return self.child_head(hc.mean(1))


class FNetBlock(nn.Module):
    def __init__(self, d: int = 768, dff: int = 3072):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, dff), nn.GELU(), nn.Linear(dff, d))
        self.ln2 = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ln1(x + torch.fft.fft2(x).real)
        return self.ln2(x + self.ff(x))


class FNetMAF_COMNET2026(nn.Module):
    """Saidane et al. (Comput. Netw. 2026): 12-layer FNet-base (d=768, L=80 subword tokens) + 3-scale MAF."""

    def __init__(self, vocab: int = 32000, d: int = 768, L: int = 80, K: int = 11):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Parameter(torch.zeros(1, L, d))
        self.layers = nn.ModuleList([FNetBlock(d, 3072) for _ in range(12)])
        self.maf = TextMultiScaleFusion(d, heads=12)
        self.cls = nn.Linear(d, K)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.emb(ids) + self.pos[:, : ids.size(1)]
        for lyr in self.layers:
            h = lyr(h)
        f, _ = self.maf(h)
        return self.cls(f[:, 0])


class BorutaNB:
    """Shadow-feature random-forest filter followed by Gaussian naive Bayes."""

    def __init__(self, seed=42):
        self.seed = seed

    def fit(self, x, y):
        x, y = np.asarray(x), np.asarray(y)
        rng = np.random.default_rng(self.seed)
        rows = np.arange(len(x)) if len(x) <= 20000 else rng.choice(len(x), 20000, replace=False)
        subset = x[rows]
        shadow = np.column_stack([rng.permutation(col) for col in subset.T])
        forest = RandomForestClassifier(
            n_estimators=80, max_depth=12, random_state=self.seed, n_jobs=4
        )
        forest.fit(np.hstack((subset, shadow)), y[rows])
        real, shadow_importance = np.split(forest.feature_importances_, 2)
        selected = np.flatnonzero(real > np.percentile(shadow_importance, 90))
        if len(selected) < 5:
            selected = np.argsort(real)[-max(5, x.shape[1] // 2) :]
        self.selected_ = selected
        self.nb_ = GaussianNB(var_smoothing=1e-6).fit(x[:, selected], y)
        self.classes_ = self.nb_.classes_
        return self

    def predict_proba(self, x):
        return self.nb_.predict_proba(np.asarray(x)[:, self.selected_])

    def predict(self, x):
        return self.classes_[self.predict_proba(x).argmax(1)]


SOTA_NAMES = ("Boruta+NB", "MLP-Mixer", "CNN-LSTM", "CNN-BiLSTM-Tr", "FLSPPMRXt", "MAF-Flow")


def make_sota(name, d, k, seed=42):
    """Build the flow-adapted comparators from the common-input experiment."""
    if name == "Boruta+NB":
        return BorutaNB(seed)
    models = {
        "MLP-Mixer": MLPMixerIDS,
        "CNN-LSTM": CNNLSTM_Bamber2025,
        "CNN-BiLSTM-Tr": CNNBiLSTMTrans_Zhang2025,
        "FLSPPMRXt": FLSPPMRXt_Zhao2026,
        "MAF-Flow": MAFFlow_Saidane2026,
        "HAA-MSTB": HAAMSTB,
    }
    if name not in models:
        raise ValueError(f"Unknown comparator {name!r}. Choices are {SOTA_NAMES}")
    return models[name](d, k)


class TextMultiScaleFusion(nn.Module):
    """Independent token-scale reimplementation using the three flow-comparison branches."""

    def __init__(self, d, heads=12):
        super().__init__()
        self.short = nn.MultiheadAttention(d, heads, batch_first=True)
        self.long = nn.MultiheadAttention(d, heads, batch_first=True)
        self.global_attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.scale_gate = nn.Linear(3 * d, 3)

    def forward(self, seq):
        positions = torch.arange(seq.size(1), device=seq.device)
        mask = (positions[:, None] - positions[None, :]).abs() > 3
        short = self.short(seq, seq, seq, attn_mask=mask, need_weights=False)[0].mean(1)
        coarse = F.avg_pool1d(seq.transpose(1, 2), 4, stride=4, ceil_mode=True).transpose(1, 2)
        long = self.long(coarse, coarse, coarse, need_weights=False)[0].mean(1)
        summary = self.global_attn(seq.mean(1, keepdim=True), seq, seq, need_weights=False)[0][:, 0]
        branches = torch.stack((short, long, summary), dim=1)
        weights = self.scale_gate(branches.flatten(1)).softmax(dim=1)
        return (branches * weights.unsqueeze(-1)).sum(1, keepdim=True), weights


class GroupedBottleneck(nn.Module):
    """ResNeXt-50 bottleneck with 32 groups and a base width of four."""

    def __init__(self, in_channels, planes, stride):
        super().__init__()
        width = 32 * (planes * 4 // 64)
        out_channels = planes * 4
        self.main = nn.Sequential(
            nn.Conv2d(in_channels, width, 1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1, stride=stride, groups=32, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(),
            nn.Conv2d(width, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.skip = (
            nn.Identity()
            if in_channels == out_channels and stride == 1
            else nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        )

    def forward(self, x):
        return F.relu(self.main(x) + self.skip(x))


class GridFLSPPMRXt(nn.Module):
    """Independent image-workload reconstruction using a 6x17 grid and soft spatial pooling."""

    def __init__(self, classes):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 64, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(3, 2, 1),
        )
        stages = []
        channels = 64
        for stage, (planes, depth) in enumerate(zip((64, 128, 256, 512), (3, 4, 6, 3))):
            for block in range(depth):
                stages.append(GroupedBottleneck(channels, planes, 2 if stage and block == 0 else 1))
                channels = 4 * planes
        self.stages = nn.Sequential(*stages)
        self.head = nn.Sequential(nn.Linear(channels * 14, 128), nn.ReLU(), nn.Linear(128, classes))

    def forward(self, image):
        features = self.stages(self.stem(image))
        weights = torch.exp(features - features.amax(dim=(2, 3), keepdim=True))
        pooled = []
        for scale in (1, 2, 3):
            weighted_sum = F.adaptive_avg_pool2d(features * weights, (scale, scale))
            weight_sum = F.adaptive_avg_pool2d(weights, (scale, scale))
            pooled.append((weighted_sum / weight_sum.clamp_min(1e-12)).flatten(1))
        return self.head(torch.cat(pooled, dim=1))


DEPLOYMENT_NAMES = ("MFR", "UnDiff", "ConMD", "MV-Mixer", "FLSPPMRXt", "FNet+MAF", "HAA-MSTB")
# Full image-backbone and text-fusion source modules were absent from the comparison scripts.
# Their independent implementations have different parameter counts than the archived rows.
RECONSTRUCTED_DEPLOYMENT = frozenset(("FLSPPMRXt", "FNet+MAF"))


def make_deployment(name, d=101, k=11):
    """Build the modality-specific Table 8 workload. See RECONSTRUCTED_DEPLOYMENT."""
    models = {
        "MFR": MFR_PR2025,
        "UnDiff": UnDiff_WWW2025,
        "ConMD": ConMD_TIFS2026,
        "MV-Mixer": lambda: MultiViewMixer_COMNET2024(d, k),
        "FLSPPMRXt": lambda: GridFLSPPMRXt(k),
        "FNet+MAF": lambda: FNetMAF_COMNET2026(K=k),
        "HAA-MSTB": lambda: HAAMSTB(d, k),
    }
    if name not in models:
        raise ValueError(f"Unknown workload {name!r}. Choices are {DEPLOYMENT_NAMES}")
    return models[name]()


def deployment_input(name, batch, device, d=101):
    """Generate model-side inputs at the dimensions used by each representation."""
    if name in ("MFR", "UnDiff", "ConMD"):
        return torch.rand(batch, 8, 40, 40, device=device)
    if name == "MV-Mixer":
        if d != 101:
            raise ValueError("The multiview workload expects 101 flow features")
        return torch.rand(batch, 1500 + d, device=device)
    if name == "FLSPPMRXt":
        return torch.rand(batch, 1, 6, 17, device=device)
    if name == "FNet+MAF":
        return torch.randint(0, 30000, (batch, 80), device=device)
    if name == "HAA-MSTB":
        return torch.rand(batch, d, device=device)
    raise ValueError(f"Unknown workload {name!r}")
