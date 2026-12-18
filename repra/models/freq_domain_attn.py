import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
import math

class FreqDomainCrossAttention(nn.Module):

    def __init__(
        self,
        d_model: int = 512,
        seq_len: int = 512,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.d_model = d_model
        self.seq_len = seq_len
        self.num_freq_bins = seq_len // 2 + 1

        self.spec_proj = nn.Sequential(
            nn.Linear(3 * d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )

        self.complex_proj = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, 2 * d_model),
        )

    def _rfft_features(self, x: torch.Tensor) -> torch.Tensor:

        original_shape = x.shape
        B_or_L_batch = original_shape[0]
        d_model = original_shape[-1]

        x_fft = torch.fft.rfft(x, dim=1)

        amplitude = torch.abs(x_fft)

        phase_cos = torch.cos(torch.angle(x_fft))
        phase_sin = torch.sin(torch.angle(x_fft))

        zero_amp_mask = amplitude < 1e-8
        phase_cos = torch.where(zero_amp_mask, torch.zeros_like(phase_cos), phase_cos)
        phase_sin = torch.where(zero_amp_mask, torch.zeros_like(phase_sin), phase_sin)

        spec_concat = torch.cat([amplitude, phase_cos, phase_sin], dim=-1)

        E_spec = self.spec_proj(spec_concat)

        return E_spec

    def _irfft_spectral_correction(
        self, A_f: torch.Tensor, output_len: int
    ) -> torch.Tensor:

        B, M, d_model = A_f.shape

        complex_out = self.complex_proj(A_f)
        real_part = complex_out[..., :d_model]
        imag_part = complex_out[..., d_model:].clone()

        imag_part[:, 0, :] = 0.0
        if output_len % 2 == 0:
            imag_part[:, -1, :] = 0.0

        delta_Z = torch.complex(real_part, imag_part)

        F_f2t = torch.fft.irfft(delta_Z, n=output_len, dim=1)

        return F_f2t

    def forward(
        self,
        query_features: torch.Tensor,
        candidate_key_features: torch.Tensor,
        candidate_value_features: torch.Tensor,
        num_candidates: int,
    ) -> torch.Tensor:

        B, L, d = query_features.shape
        M = self.num_freq_bins

        Q_f = self._rfft_features(query_features)

        K_t_flat = candidate_key_features.reshape(B, num_candidates, L, d)
        K_t_flat = K_t_flat.reshape(B * num_candidates, L, d)
        K_f_flat = self._rfft_features(K_t_flat)
        K_f = K_f_flat.reshape(B, num_candidates, M, d)
        K_f = K_f.reshape(B, num_candidates * M, d)

        V_t_flat = candidate_value_features.reshape(B, num_candidates, L, d)
        V_t_flat = V_t_flat.reshape(B * num_candidates, L, d)
        V_f_flat = self._rfft_features(V_t_flat)
        V_f = V_f_flat.reshape(B, num_candidates, M, d)
        V_f = V_f.reshape(B, num_candidates * M, d)

        attn_out, _ = self.cross_attn(Q_f, K_f, V_f)

        A_f = self.ffn(attn_out)

        F_f2t = self._irfft_spectral_correction(A_f, output_len=L)

        return F_f2t
