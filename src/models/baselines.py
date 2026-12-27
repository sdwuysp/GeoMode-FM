"""
Fair, Strong Baseline Suite for GeoMode-FM Evaluation.

Includes:
1. ScalpPSDFeatures (Welch PSD 5 bands + spectral entropy + Hjorth descriptors) for LR/SVM/RF.
2. EEGNet (Lawhern et al., 2018) — compact deep BCI specialist.
3. StaticGBFDecoder — pure analytical Laplace-Beltrami eigenmode features + MLP (no temporal SSL, no residual).
4. sLORETAROIDecoder — 10-lobe minimum-norm source-space features + MLP (quantifies source-space dilution).
5. REVEStyleFM — Parameter-matched sensor-space MAE Transformer with 4D Fourier spatio-temporal PE over 3D coords.
6. LUNAStyleFM — Parameter-matched topology-agnostic Latent-Query Cross-Attention Transformer (O(C)).
7. CBraModStyleFM — Parameter-matched Criss-Cross (parallel spatial + temporal) Transformer.
"""

import math
import numpy as np
from scipy.signal import welch
import torch
import torch.nn as nn
import torch.nn.functional as F
from .geomode_fm import MultiScalePatchEncoder


# ---------------------------------------------------------------------------
# 1. Classical Strong Baseline: Scalp Welch PSD + Spectral Entropy + Hjorth
# ---------------------------------------------------------------------------

def extract_scalp_psd_features(X: np.ndarray, sfreq: float = 200.0) -> np.ndarray:
    """
    X: (N, C, T)
    Returns (N, C * 9): 5 log bandpowers (delta, theta, alpha, beta, gamma),
    relative alpha/theta ratio, spectral entropy, Hjorth mobility, Hjorth complexity.
    """
    N, C, T = X.shape
    freqs, psd = welch(X, fs=sfreq, nperseg=min(256, T), axis=-1)  # (N, C, F)
    psd = np.maximum(psd, 1e-12)
    bands = [(1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0)]
    feats = []
    band_pows = []
    for lo, hi in bands:
        mask = (freqs >= lo) & (freqs < hi)
        bp = np.mean(psd[:, :, mask], axis=-1)  # (N, C)
        band_pows.append(bp)
        feats.append(np.log1p(bp))

    # Alpha / Theta ratio (classic AD/PD/MDD biomarker)
    feats.append(np.log((band_pows[2] + 1e-8) / (band_pows[1] + 1e-8)))

    # Spectral entropy (1-45 Hz)
    m_all = (freqs >= 1.0) & (freqs <= 45.0)
    p_norm = psd[:, :, m_all] / (np.sum(psd[:, :, m_all], axis=-1, keepdims=True) + 1e-12)
    spec_ent = -np.sum(p_norm * np.log(p_norm + 1e-12), axis=-1) / math.log(int(m_all.sum()) + 1e-8)
    feats.append(spec_ent)

    # Hjorth mobility & complexity
    dx = np.diff(X, axis=-1)
    ddx = np.diff(dx, axis=-1)
    var0 = np.var(X, axis=-1) + 1e-8
    var1 = np.var(dx, axis=-1) + 1e-8
    var2 = np.var(ddx, axis=-1) + 1e-8
    mob = np.sqrt(var1 / var0)
    comp = np.sqrt(var2 / var1) / (mob + 1e-8)
    feats.append(np.log1p(mob))
    feats.append(np.log1p(comp))

    out = np.stack(feats, axis=-1).reshape(N, -1)  # (N, C * 9)
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Compact Deep BCI Specialist: EEGNet
# ---------------------------------------------------------------------------

class EEGNet(nn.Module):
    def __init__(self, n_channels: int, n_times: int, n_classes: int, F1: int = 16, D: int = 2, F2: int = 32, dropout: float = 0.25):
        super().__init__()
        self.n_channels = n_channels
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, (1, 64), padding=(0, 32), bias=False),
            nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F1 * D, (n_channels, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropout),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, (1, 1), bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(dropout),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_times)
            feat_dim = self.block2(self.block1(dummy)).flatten(1).shape[1]
        self.head = nn.Linear(feat_dim, n_classes)

    def forward(self, x: torch.Tensor):
        # x: (B, C, T)
        h = self.block2(self.block1(x.unsqueeze(1)))
        return self.head(h.flatten(1))


# ---------------------------------------------------------------------------
# 3. Pure Source-Space Baselines: Static-GBF & sLORETA-ROI
# ---------------------------------------------------------------------------

class SpectralSourceMLP(nn.Module):
    """
    Pure source-space spectral-temporal baseline (used for both Static-GBF and sLORETA-ROI).
    Maps source trajectory Z (B, K, T) -> log bandpowers (5 bands) + log RMS -> MLP classifier.
    """

    def __init__(self, n_sources: int, n_classes: int, sfreq: float = 200.0, n_times: int = 800, hidden: int = 192, dropout: float = 0.2):
        super().__init__()
        freqs = torch.fft.rfftfreq(n_times, d=1.0 / sfreq)
        bands = [(1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0)]
        masks = []
        for lo, hi in bands:
            m = ((freqs >= lo) & (freqs < hi)).float()
            masks.append(m / (m.sum() + 1e-8))
        self.register_buffer("band_masks", torch.stack(masks, dim=0))  # (5, F)
        in_dim = n_sources * 6
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, n_classes),
        )

    def forward(self, x: torch.Tensor, W_src: torch.Tensor):
        # x: (B, C, T), W_src: (K, C)
        z = torch.einsum("kc,bct->bkt", W_src, x)
        psd = torch.abs(torch.fft.rfft(z, dim=-1)) ** 2
        bp = torch.log1p(torch.einsum("bkf,mf->bkm", psd, self.band_masks))
        rms = torch.log1p(torch.sqrt(torch.mean(z ** 2, dim=-1, keepdim=True) + 1e-8))
        feats = torch.cat([bp, rms], dim=-1).flatten(1)
        return self.net(feats)


# ---------------------------------------------------------------------------
# 4. REVE-Style Sensor-Space 4D-PE MAE Foundation Model (Parameter-Matched)
# ---------------------------------------------------------------------------

class Fourier4DPE(nn.Module):
    """4D Spatio-Temporal Fourier + Linear Positional Encoding over (x, y, z, t) (REVE-style)."""

    def __init__(self, d_model: int, n_freqs: int = 8):
        super().__init__()
        freqs = torch.exp(torch.linspace(0.0, math.log(20.0), n_freqs))
        self.register_buffer("freqs", freqs)
        in_dim = 4 + 4 * 2 * n_freqs
        self.proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, ch_coords: torch.Tensor, P: int) -> torch.Tensor:
        # ch_coords: (C, 3) in meters -> normalize to ~[-1, 1]
        C = ch_coords.shape[0]
        xyz = ch_coords / (ch_coords.abs().max() + 1e-6)  # (C, 3)
        t = torch.linspace(-1.0, 1.0, P, device=ch_coords.device)  # (P,)
        xyz_g = xyz.unsqueeze(0).expand(P, C, 3)
        t_g = t.view(P, 1, 1).expand(P, C, 1)
        coords4d = torch.cat([xyz_g, t_g], dim=-1)  # (P, C, 4)
        ang = coords4d.unsqueeze(-1) * self.freqs.view(1, 1, 1, -1) * math.pi
        feats = torch.cat([coords4d, torch.sin(ang).flatten(-2), torch.cos(ang).flatten(-2)], dim=-1)
        return self.proj(feats)  # (P, C, D)


class REVEStyleFM(nn.Module):
    """
    Parameter-matched sensor-space MAE Transformer with 4D Fourier PE (REVE-style).
    Handles arbitrary channel montages via 3D electrode coordinates.
    """

    def __init__(self, d_model: int = 192, n_layers: int = 6, n_heads: int = 6, patch_len: int = 100, sfreq: float = 200.0, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.patch_len = patch_len
        self.patch_enc = MultiScalePatchEncoder(patch_len, d_model, sfreq=sfreq)
        self.pe4d = Fourier4DPE(d_model)
        self.mask_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 3,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.decoder = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, patch_len))
        self.pool_q = nn.Linear(d_model, 1)

    def encode(self, x: torch.Tensor, ch_coords: torch.Tensor, mask_ratio: float = 0.0):
        B, C, T = x.shape
        P = T // self.patch_len
        patches = x[:, :, :P * self.patch_len].reshape(B, C, P, self.patch_len).permute(0, 2, 1, 3).contiguous()
        h = self.patch_enc(patches.reshape(B * P * C, self.patch_len)).reshape(B, P * C, self.d_model)
        mask = None
        if mask_ratio > 0.0 and self.training:
            mask = (torch.rand(B, P * C, device=h.device) < mask_ratio)
            h = torch.where(mask.unsqueeze(-1), self.mask_token.expand_as(h), h)
        pe = self.pe4d(ch_coords, P).reshape(1, P * C, self.d_model)
        h = self.norm(self.encoder(h + pe))
        return h, mask, P

    def forward_ssl(self, x: torch.Tensor, ch_coords: torch.Tensor, mask_ratio: float = 0.5):
        B, C, T = x.shape
        h, mask, P = self.encode(x, ch_coords, mask_ratio=mask_ratio)
        rec = self.decoder(h).reshape(B, P, C, self.patch_len).permute(0, 2, 1, 3).reshape(B, C, P * self.patch_len)
        return rec, mask

    def extract_features(self, x: torch.Tensor, ch_coords: torch.Tensor):
        h, _, _ = self.encode(x, ch_coords, mask_ratio=0.0)
        w = torch.softmax(self.pool_q(h), dim=1)
        return torch.sum(h * w, dim=1)


# ---------------------------------------------------------------------------
# 5. LUNA-Style Topology-Agnostic Latent-Query FM (Parameter-Matched)
# ---------------------------------------------------------------------------

class LUNAStyleFM(nn.Module):
    """
    Parameter-matched topology-agnostic Latent-Query Cross-Attention FM (LUNA-style).
    Compresses arbitrary C channels per time patch into Q=16 learned latent queries (O(C) complexity).
    """

    def __init__(self, n_queries: int = 16, d_model: int = 192, n_layers: int = 6, n_heads: int = 6, patch_len: int = 100, n_patches: int = 8, sfreq: float = 200.0, dropout: float = 0.1):
        super().__init__()
        self.n_queries = n_queries
        self.d_model = d_model
        self.patch_len = patch_len
        self.patch_enc = MultiScalePatchEncoder(patch_len, d_model, sfreq=sfreq)
        self.coord_proj = nn.Sequential(nn.Linear(3, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.queries = nn.Parameter(torch.randn(1, n_queries, d_model) * 0.02)
        self.cross_in = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm_in = nn.LayerNorm(d_model)
        self.time_pe = nn.Parameter(torch.randn(1, n_patches, 1, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 3,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.norm_out = nn.LayerNorm(d_model)
        self.cross_out = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.decoder = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, patch_len))
        self.pool_q = nn.Linear(d_model, 1)

    def encode(self, x: torch.Tensor, ch_coords: torch.Tensor, mask_ratio: float = 0.0):
        B, C, T = x.shape
        P = T // self.patch_len
        patches = x[:, :, :P * self.patch_len].reshape(B, C, P, self.patch_len).permute(0, 2, 1, 3).contiguous()
        h_ch = self.patch_enc(patches.reshape(B * P * C, self.patch_len)).reshape(B * P, C, self.d_model)
        c_pe = self.coord_proj(ch_coords / (ch_coords.abs().max() + 1e-6)).unsqueeze(0)  # (1, C, D)
        h_ch = h_ch + c_pe
        if mask_ratio > 0.0 and self.training:
            drop = (torch.rand(B * P, C, 1, device=h_ch.device) < mask_ratio)
            h_ch = h_ch.masked_fill(drop, 0.0)
        q = self.queries.expand(B * P, -1, -1)
        lat, _ = self.cross_in(q, h_ch, h_ch, need_weights=False)
        lat = self.norm_in(q + lat).reshape(B, P, self.n_queries, self.d_model)
        lat = (lat + self.time_pe[:, :P, :, :]).reshape(B, P * self.n_queries, self.d_model)
        lat = self.norm_out(self.encoder(lat))
        return lat, c_pe, P

    def forward_ssl(self, x: torch.Tensor, ch_coords: torch.Tensor, mask_ratio: float = 0.5):
        B, C, T = x.shape
        lat, c_pe, P = self.encode(x, ch_coords, mask_ratio=mask_ratio)
        lat_p = lat.reshape(B * P, self.n_queries, self.d_model)
        q_ch = c_pe.expand(B * P, -1, -1)
        out, _ = self.cross_out(q_ch, lat_p, lat_p, need_weights=False)
        rec = self.decoder(out).reshape(B, P, C, self.patch_len).permute(0, 2, 1, 3).reshape(B, C, P * self.patch_len)
        return rec, None

    def extract_features(self, x: torch.Tensor, ch_coords: torch.Tensor):
        lat, _, _ = self.encode(x, ch_coords, mask_ratio=0.0)
        w = torch.softmax(self.pool_q(lat), dim=1)
        return torch.sum(lat * w, dim=1)


# ---------------------------------------------------------------------------
# 6. CBraMod-Style Criss-Cross Spatio-Temporal FM (Parameter-Matched)
# ---------------------------------------------------------------------------

class CrissCrossBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 6, dropout: float = 0.1):
        super().__init__()
        half = d_model // 2
        self.half = half
        self.norm1 = nn.LayerNorm(d_model)
        self.attn_t = nn.MultiheadAttention(half, n_heads // 2, dropout=dropout, batch_first=True)
        self.attn_s = nn.MultiheadAttention(half, n_heads // 2, dropout=dropout, batch_first=True)
        self.proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 3), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model * 3, d_model), nn.Dropout(dropout),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: (B, P, C, D)
        B, P, C, D = h.shape
        hn = self.norm1(h)
        ht, hs = hn[..., :self.half], hn[..., self.half:]
        ht = ht.permute(0, 2, 1, 3).reshape(B * C, P, self.half)
        ht_out, _ = self.attn_t(ht, ht, ht, need_weights=False)
        ht_out = ht_out.reshape(B, C, P, self.half).permute(0, 2, 1, 3)

        hs = hs.reshape(B * P, C, self.half)
        hs_out, _ = self.attn_s(hs, hs, hs, need_weights=False)
        hs_out = hs_out.reshape(B, P, C, self.half)

        h = h + self.proj(torch.cat([ht_out, hs_out], dim=-1))
        h = h + self.ffn(self.norm2(h))
        return h


class CBraModStyleFM(nn.Module):
    """Parameter-matched Criss-Cross Transformer (CBraMod-style) with parallel spatial & temporal attention."""

    def __init__(self, d_model: int = 192, n_layers: int = 6, n_heads: int = 6, patch_len: int = 100, n_patches: int = 8, sfreq: float = 200.0, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.patch_len = patch_len
        self.patch_enc = MultiScalePatchEncoder(patch_len, d_model, sfreq=sfreq)
        self.coord_proj = nn.Sequential(nn.Linear(3, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.time_pe = nn.Parameter(torch.randn(1, n_patches, 1, d_model) * 0.02)
        self.mask_token = nn.Parameter(torch.randn(1, 1, 1, d_model) * 0.02)
        self.blocks = nn.ModuleList([CrissCrossBlock(d_model, n_heads=n_heads, dropout=dropout) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.decoder = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, patch_len))
        self.pool_q = nn.Linear(d_model, 1)

    def encode(self, x: torch.Tensor, ch_coords: torch.Tensor, mask_ratio: float = 0.0):
        B, C, T = x.shape
        P = T // self.patch_len
        patches = x[:, :, :P * self.patch_len].reshape(B, C, P, self.patch_len).permute(0, 2, 1, 3).contiguous()
        h = self.patch_enc(patches.reshape(B * P * C, self.patch_len)).reshape(B, P, C, self.d_model)
        mask = None
        if mask_ratio > 0.0 and self.training:
            mask = (torch.rand(B, P, C, device=h.device) < mask_ratio)
            h = torch.where(mask.unsqueeze(-1), self.mask_token.expand_as(h), h)
        c_pe = self.coord_proj(ch_coords / (ch_coords.abs().max() + 1e-6)).view(1, 1, C, self.d_model)
        h = h + c_pe + self.time_pe[:, :P, :, :]
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h)
        return h, mask, P

    def forward_ssl(self, x: torch.Tensor, ch_coords: torch.Tensor, mask_ratio: float = 0.5):
        B, C, T = x.shape
        h, mask, P = self.encode(x, ch_coords, mask_ratio=mask_ratio)
        rec = self.decoder(h).permute(0, 2, 1, 3).reshape(B, C, P * self.patch_len)
        return rec, mask

    def extract_features(self, x: torch.Tensor, ch_coords: torch.Tensor):
        h, _, _ = self.encode(x, ch_coords, mask_ratio=0.0)
        h_flat = h.reshape(h.shape[0], -1, self.d_model)
        w = torch.softmax(self.pool_q(h_flat), dim=1)
        return torch.sum(h_flat * w, dim=1)


class SensorFMClassifier(nn.Module):
    """Unified classification head for REVEStyleFM, LUNAStyleFM, and CBraModStyleFM."""

    def __init__(self, backbone: nn.Module, n_classes: int, dropout: float = 0.2):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(backbone.d_model, n_classes))

    def forward(self, x: torch.Tensor, ch_coords: torch.Tensor):
        z = self.backbone.extract_features(x, ch_coords)
        return self.head(z)
