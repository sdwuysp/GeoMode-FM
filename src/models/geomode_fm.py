"""
GeoMode-FM: Physics-Guided Cortical Eigenmode Foundation Model with
Orthogonal Residual Preservation and Cross-Montage Virtual Forward-Projection SSL.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class EigenvaluePositionalEncoding(nn.Module):
    """Continuous Fourier + MLP positional encoding of Laplace-Beltrami eigenvalues lambda_k."""

    def __init__(self, d_model: int, n_freqs: int = 16):
        super().__init__()
        self.n_freqs = n_freqs
        freqs = torch.exp(torch.linspace(0.0, math.log(50.0), n_freqs))
        self.register_buffer("freqs", freqs)
        self.proj = nn.Sequential(
            nn.Linear(2 * n_freqs + 1, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, evals: torch.Tensor) -> torch.Tensor:
        # evals: (S,) non-negative Laplace-Beltrami eigenvalues
        log_lam = torch.log1p(evals)
        lam_norm = (log_lam - log_lam.min()) / (log_lam.max() - log_lam.min() + 1e-8)
        angles = lam_norm.unsqueeze(-1) * self.freqs.unsqueeze(0) * math.pi  # (S, n_freqs)
        feats = torch.cat([lam_norm.unsqueeze(-1), torch.sin(angles), torch.cos(angles)], dim=-1)
        return self.proj(feats)  # (S, d_model)


class MultiScalePatchEncoder(nn.Module):
    """Multi-scale temporal conv + spectral patch encoder (used by sensor-space FM baselines)."""

    def __init__(self, patch_len: int, d_model: int, sfreq: float = 200.0):
        super().__init__()
        self.patch_len = patch_len
        self.sfreq = sfreq
        c_branch = d_model // 4
        self.conv_s = nn.Conv1d(1, c_branch, kernel_size=7, padding=3)
        self.conv_m = nn.Conv1d(1, c_branch, kernel_size=15, padding=7)
        self.conv_l = nn.Conv1d(1, c_branch, kernel_size=31, padding=15)
        self.spec_proj = nn.Linear(patch_len // 2 + 1, c_branch)
        self.out_proj = nn.Sequential(
            nn.Linear(4 * c_branch, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = x.unsqueeze(1)
        f_s = F.gelu(self.conv_s(x1)).mean(dim=-1)
        f_m = F.gelu(self.conv_m(x1)).mean(dim=-1)
        f_l = F.gelu(self.conv_l(x1)).mean(dim=-1)
        spec = torch.log1p(torch.abs(torch.fft.rfft(x, dim=-1)))
        f_spec = F.gelu(self.spec_proj(spec))
        return self.out_proj(torch.cat([f_s, f_m, f_l, f_spec], dim=-1))


class PhasePreservingPatchEncoder(nn.Module):
    """Encodes each 1D mode time-series patch (L_p samples) while preserving exact temporal phase + multi-scale spectral structure."""

    def __init__(self, patch_len: int, d_model: int, sfreq: float = 200.0):
        super().__init__()
        self.patch_len = patch_len
        self.sfreq = sfreq
        c_branch = d_model // 4
        self.phase_proj = nn.Linear(patch_len, c_branch * 2)
        self.conv_m = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=15, stride=4, padding=7),
            nn.GELU(),
            nn.Flatten(),
            nn.Linear(16 * ((patch_len + 3) // 4), c_branch),
        )
        self.spec_proj = nn.Linear(patch_len // 2 + 1, c_branch)
        self.out_proj = nn.Sequential(
            nn.Linear(4 * c_branch, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f_phase = F.gelu(self.phase_proj(x))
        f_conv = F.gelu(self.conv_m(x.unsqueeze(1)))
        spec = torch.log1p(torch.abs(torch.fft.rfft(x, dim=-1)))
        f_spec = F.gelu(self.spec_proj(spec))
        return self.out_proj(torch.cat([f_phase, f_conv, f_spec], dim=-1))


class FactorizedEigenmodeBlock(nn.Module):
    """Alternating Temporal Attention (across P patches) and Cortical-Mode Attention (across S modes)."""

    def __init__(self, d_model: int, n_heads: int = 8, mlp_ratio: float = 3.0, dropout: float = 0.1):
        super().__init__()
        self.norm_t = nn.LayerNorm(d_model)
        self.attn_t = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm_m = nn.LayerNorm(d_model)
        self.attn_m = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm_ffn = nn.LayerNorm(d_model)
        hidden = int(d_model * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: (B, P, S, D)
        B, P, S, D = h.shape
        # 1. Temporal attention per cortical mode
        ht = h.permute(0, 2, 1, 3).reshape(B * S, P, D)
        ht_n = self.norm_t(ht)
        ht_out, _ = self.attn_t(ht_n, ht_n, ht_n, need_weights=False)
        ht = ht + ht_out
        h = ht.reshape(B, S, P, D).permute(0, 2, 1, 3)

        # 2. Cortical-mode attention per time patch
        hm = h.reshape(B * P, S, D)
        hm_n = self.norm_m(hm)
        hm_out, _ = self.attn_m(hm_n, hm_n, hm_n, need_weights=False)
        hm = hm + hm_out
        h = hm.reshape(B, P, S, D)

        # 3. Feed-forward
        h = h + self.ffn(self.norm_ffn(h))
        return h


class OrthogonalResidualEncoder(nn.Module):
    """
    Montage-agnostic encoder for the orthogonal physics residual r_perp = y - L_M @ theta_hat.
    Summarizes 5 canonical EEG bands + RMS + residual-to-signal ratio projected via P_lobe (10, C)
    into 10 canonical cortical macro-lobes (fixed 70-dim per temporal patch regardless of montage C).
    """

    def __init__(self, d_model: int, patch_len: int = 100, sfreq: float = 200.0, n_lobes: int = 10, dropout: float = 0.1):
        super().__init__()
        self.patch_len = patch_len
        self.sfreq = sfreq
        self.n_lobes = n_lobes
        freqs = torch.fft.rfftfreq(patch_len, d=1.0 / sfreq)
        bands = [(1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0)]
        band_masks = []
        for lo, hi in bands:
            mask = ((freqs >= lo) & (freqs < hi)).float()
            band_masks.append(mask / (mask.sum() + 1e-8))
        self.register_buffer("band_masks", torch.stack(band_masks, dim=0))  # (5, F)

        in_dim = n_lobes * 7  # 5 bands + log-rms + residual energy ratio
        self.in_proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.temporal_enc = nn.TransformerEncoder(encoder_layer, num_layers=2)

    def forward(self, r_perp: torch.Tensor, x_raw: torch.Tensor, P_lobe: torch.Tensor) -> torch.Tensor:
        # r_perp, x_raw: (B, C, T); P_lobe: (10, C)
        B, C, T = r_perp.shape
        P = T // self.patch_len
        r_p = r_perp[:, :, :P * self.patch_len].reshape(B, C, P, self.patch_len).permute(0, 2, 1, 3)  # (B, P, C, L_p)
        x_p = x_raw[:, :, :P * self.patch_len].reshape(B, C, P, self.patch_len).permute(0, 2, 1, 3)

        # Spectral power per channel per patch
        psd = torch.abs(torch.fft.rfft(r_p, dim=-1)) ** 2  # (B, P, C, F)
        band_pow = torch.einsum("bpcf,kf->bpck", psd, self.band_masks)  # (B, P, C, 5)
        log_band = torch.log1p(band_pow)

        r_rms = torch.sqrt(torch.mean(r_p ** 2, dim=-1, keepdim=True) + 1e-8)
        x_rms = torch.sqrt(torch.mean(x_p ** 2, dim=-1, keepdim=True) + 1e-8)
        log_rms = torch.log1p(r_rms)
        ratio = r_rms / (x_rms + 1e-6)

        ch_feats = torch.cat([log_band, log_rms, ratio], dim=-1)  # (B, P, C, 7)
        # Non-negative cortical-sensitivity projection onto 10 macro-lobes -> montage-invariant!
        lobe_feats = torch.einsum("lc,bpcf->bplf", P_lobe, ch_feats)  # (B, P, 10, 7)
        lobe_flat = lobe_feats.reshape(B, P, self.n_lobes * 7)
        h_res = self.in_proj(lobe_flat)  # (B, P, D)
        h_res = self.temporal_enc(h_res)  # (B, P, D)
        return h_res


class GeoModeFM(nn.Module):
    """
    GeoMode-FM:
      1. Physics-guided GBF-MAP lift: y -> theta_hat (B, S, T)
      2. Orthogonal residual decomposition: r_perp = y - L_M @ theta_hat
      3. Factorized Spatio-Temporal Eigenmode Transformer over (P, S)
      4. VM-SSL Decoder: reconstructs refined cortical trajectory theta_tilde (B, S, T)
         for both mode loss and virtual-montage BEM forward-projection loss L_M2 @ theta_tilde.
      5. Gated Orthogonal Residual Fusion for downstream classification/regression.
    """

    def __init__(
        self,
        n_modes: int = 64,
        d_model: int = 192,
        n_layers: int = 6,
        n_heads: int = 6,
        patch_len: int = 100,
        n_patches: int = 8,
        sfreq: float = 200.0,
        dropout: float = 0.1,
        use_residual: bool = True,
        residual_only: bool = False,
    ):
        super().__init__()
        self.n_modes = n_modes
        self.d_model = d_model
        self.patch_len = patch_len
        self.n_patches = n_patches
        self.use_residual = use_residual
        self.residual_only = residual_only

        self.patch_enc = PhasePreservingPatchEncoder(patch_len, d_model, sfreq=sfreq)
        self.eigen_pe = EigenvaluePositionalEncoding(d_model)
        self.time_pe = nn.Parameter(torch.randn(1, n_patches, 1, d_model) * 0.02)
        self.mask_token = nn.Parameter(torch.randn(1, 1, 1, d_model) * 0.02)

        self.blocks = nn.ModuleList([
            FactorizedEigenmodeBlock(d_model, n_heads=n_heads, mlp_ratio=3.0, dropout=dropout)
            for _ in range(n_layers)
        ])
        self.norm_out = nn.LayerNorm(d_model)

        # SSL physics-residual trajectory refinement decoder: (B, P, S, D) -> delta_theta (B, S, P*L_p)
        self.mode_decoder = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, patch_len),
        )
        # Zero-init final decoder layer so refinement starts smoothly at the analytical GBF-MAP solution
        nn.init.zeros_(self.mode_decoder[-1].weight)
        nn.init.zeros_(self.mode_decoder[-1].bias)

        # Attention pooling across modes & patches for global cortical representation
        self.mode_pool_q = nn.Linear(d_model, 1)
        self.time_pool_q = nn.Linear(d_model, 1)

        # Orthogonal residual stream + gated fusion
        if use_residual:
            self.res_encoder = OrthogonalResidualEncoder(
                d_model=d_model, patch_len=patch_len, sfreq=sfreq, n_lobes=10, dropout=dropout
            )
            self.res_pool_q = nn.Linear(d_model, 1)
            self.fusion_gate = nn.Sequential(
                nn.Linear(2 * d_model, d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
                nn.Sigmoid(),
            )
            self.fused_norm = nn.LayerNorm(d_model)

    def physics_decompose(self, x: torch.Tensor, L_M: torch.Tensor, W_M: torch.Tensor):
        """
        x: (B, C, T), L_M: (C, S), W_M: (S, C)
        Returns theta_hat (B, S, T) and orthogonal residual r_perp (B, C, T).
        """
        theta_hat = torch.einsum("sc,bct->bst", W_M, x)
        x_proj = torch.einsum("cs,bst->bct", L_M, theta_hat)
        r_perp = x - x_proj
        return theta_hat, r_perp

    def encode_modes(
        self,
        theta_hat: torch.Tensor,
        evals: torch.Tensor,
        mask_ratio: float = 0.0,
    ):
        """
        theta_hat: (B, S, T), evals: (S,)
        Returns encoded tokens h (B, P, S, D) and boolean mask (B, P, S).
        """
        B, S, T = theta_hat.shape
        P = T // self.patch_len
        patches = theta_hat[:, :, :P * self.patch_len].reshape(B, S, P, self.patch_len)
        patches = patches.permute(0, 2, 1, 3).contiguous()  # (B, P, S, L_p)

        h = self.patch_enc(patches.reshape(B * P * S, self.patch_len)).reshape(B, P, S, self.d_model)

        mask = None
        if mask_ratio > 0.0 and self.training:
            mask = (torch.rand(B, P, S, device=h.device) < mask_ratio)
            h = torch.where(mask.unsqueeze(-1), self.mask_token.expand_as(h), h)

        # Add Laplace-Beltrami eigenvalue PE + temporal patch PE
        e_pe = self.eigen_pe(evals).view(1, 1, S, self.d_model)
        h = h + e_pe + self.time_pe[:, :P, :, :]

        for blk in self.blocks:
            h = blk(h)
        h = self.norm_out(h)
        return h, mask

    def forward_ssl(
        self,
        x_in: torch.Tensor,
        L_in: torch.Tensor,
        W_in: torch.Tensor,
        evals: torch.Tensor,
        mask_ratio: float = 0.4,
    ):
        """
        Self-supervised forward pass: lifts sparse virtual montage x_in -> physics-anchored
        residual cortical refinement theta_tilde = theta_in + delta_theta.
        """
        theta_in, _ = self.physics_decompose(x_in, L_in, W_in)
        h, mask = self.encode_modes(theta_in, evals, mask_ratio=mask_ratio)
        # Decode spatio-temporal dynamical refinement delta_theta
        delta_patches = self.mode_decoder(h)  # (B, P, S, L_p)
        B, P, S, L_p = delta_patches.shape
        delta_theta = delta_patches.permute(0, 2, 1, 3).reshape(B, S, P * L_p)
        theta_tilde = theta_in[:, :, :P * L_p] + delta_theta
        return theta_tilde, theta_in, mask

    def extract_features(
        self,
        x: torch.Tensor,
        L_M: torch.Tensor,
        W_M: torch.Tensor,
        P_lobe: torch.Tensor,
        evals: torch.Tensor,
        return_mode_weights: bool = False,
    ):
        """
        Extract montage-invariant global representation z (B, D) for downstream tasks.
        """
        theta_hat, r_perp = self.physics_decompose(x, L_M, W_M)

        if self.residual_only:
            h_res = self.res_encoder(r_perp, x, P_lobe)  # (B, P, D)
            w_r = torch.softmax(self.res_pool_q(h_res), dim=1)
            z_res = torch.sum(h_res * w_r, dim=1)
            return (z_res, None) if return_mode_weights else z_res

        h, _ = self.encode_modes(theta_hat, evals, mask_ratio=0.0)  # (B, P, S, D)
        # Attention pool over modes -> (B, P, D)
        w_m = torch.softmax(self.mode_pool_q(h), dim=2)  # (B, P, S, 1)
        h_t = torch.sum(h * w_m, dim=2)  # (B, P, D)
        # Attention pool over time -> (B, D)
        w_t = torch.softmax(self.time_pool_q(h_t), dim=1)  # (B, P, 1)
        z_mode = torch.sum(h_t * w_t, dim=1)  # (B, D)

        if self.use_residual:
            h_res = self.res_encoder(r_perp, x, P_lobe)  # (B, P, D)
            w_r = torch.softmax(self.res_pool_q(h_res), dim=1)
            z_res = torch.sum(h_res * w_r, dim=1)
            gate = self.fusion_gate(torch.cat([z_mode, z_res], dim=-1))
            z = self.fused_norm(z_mode + gate * z_res)
        else:
            z = z_mode

        if return_mode_weights:
            # Average mode importance across patches: (B, S)
            mode_imp = torch.sum(w_m.squeeze(-1) * w_t, dim=1)
            return z, mode_imp
        return z


class GeoModeClassifier(nn.Module):
    """Downstream classification wrapper around GeoModeFM."""

    def __init__(self, backbone: GeoModeFM, n_classes: int, dropout: float = 0.2):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(backbone.d_model, n_classes),
        )

    def forward(self, x, L_M, W_M, P_lobe, evals, return_mode_weights: bool = False):
        if return_mode_weights:
            z, mode_imp = self.backbone.extract_features(x, L_M, W_M, P_lobe, evals, return_mode_weights=True)
            return self.head(z), mode_imp
        z = self.backbone.extract_features(x, L_M, W_M, P_lobe, evals, return_mode_weights=False)
        return self.head(z)
