import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List, Dict

from .time_domain_attn import TimeDomainCrossAttention
from .freq_domain_attn import FreqDomainCrossAttention
from .gated_fusion import AdaptiveGatedFusion
from .backbone import ChronosBoltBackbone

class RePRAInputProjection(nn.Module):

    def __init__(
        self,
        input_dim: int,
        d_model: int,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.proj = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        return self.norm(self.proj(x))

class RePRAPredictionHead(nn.Module):

    def __init__(
        self,
        d_model: int,
        token_length: int,
        prediction_length: int,
        output_dim: int,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.prediction_length = prediction_length
        self.output_dim = output_dim

        self.temporal_proj = nn.Sequential(
            nn.Linear(token_length, prediction_length * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(prediction_length * 2, prediction_length),
        )

        self.channel_proj = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        x = x.transpose(1, 2)
        x = self.temporal_proj(x)
        x = x.transpose(1, 2)

        y_pred = self.channel_proj(x)

        return y_pred

class RePRAModel(nn.Module):

    def __init__(
        self,
        input_dim: int = 1,
        output_dim: int = 1,
        d_model: int = 512,
        lookback_length: int = 144,
        prediction_length: int = 36,
        num_heads: int = 8,
        dropout: float = 0.1,
        max_candidates: int = 10,
        token_length: Optional[int] = None,
        backbone_model: str = "amazon/chronos-bolt-small",
        backbone_device: str = "cpu",
    ):
        super().__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.d_model = d_model
        self.lookback_length = lookback_length
        self.prediction_length = prediction_length
        self.max_candidates = max_candidates

        self.token_length = int(token_length) if token_length is not None else d_model

        self.backbone = ChronosBoltBackbone(
            model_name=backbone_model,
            device=backbone_device,
        )

        self.candidate_k_proj = RePRAInputProjection(input_dim, d_model, dropout)

        self.candidate_v_len_proj = nn.Linear(prediction_length, self.token_length)
        self.candidate_v_proj = RePRAInputProjection(input_dim, d_model, dropout)

        self.time_attn = TimeDomainCrossAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
        )

        self.freq_attn = FreqDomainCrossAttention(
            d_model=d_model,
            seq_len=self.token_length,
            num_heads=num_heads,
            dropout=dropout,
        )

        self.gated_fusion = AdaptiveGatedFusion(d_model=d_model)

        self.prediction_head = RePRAPredictionHead(
            d_model=d_model,
            token_length=self.token_length,
            prediction_length=prediction_length,
            output_dim=output_dim,
            dropout=dropout,
        )

        self.eps = 1e-5

    def _instance_norm(self, x: torch.Tensor):

        mean = x.mean(dim=1, keepdim=True)
        std = x.std(dim=1, keepdim=True) + self.eps

        is_constant = std < self.eps * 10
        std = torch.where(is_constant, torch.ones_like(std), std)

        normalized = (x - mean) / std
        return normalized, (mean, std)

    def _instance_denorm(self, x: torch.Tensor, stats):

        mean, std = stats
        return x * std + mean

    def forward(
        self,
        query_input: torch.Tensor,
        candidate_inputs: torch.Tensor,
        candidate_outputs: torch.Tensor,
        target: Optional[torch.Tensor] = None,
        return_gate: bool = False,
    ) -> Dict[str, torch.Tensor]:

        B, T, C_in = query_input.shape
        N_r = candidate_inputs.shape[1]

        query_norm, query_stats = self._instance_norm(query_input)

        cand_in_shape = candidate_inputs.shape
        cand_in_flat = candidate_inputs.reshape(B * N_r, T, C_in)
        cand_in_norm, _ = self._instance_norm(cand_in_flat)
        cand_in_norm = cand_in_norm.reshape(cand_in_shape)

        cand_out_shape = candidate_outputs.shape
        H = cand_out_shape[2]
        cand_out_flat = candidate_outputs.reshape(B * N_r, H, C_in)
        cand_out_norm, _ = self._instance_norm(cand_out_flat)
        cand_out_norm = cand_out_norm.reshape(cand_out_shape)

        L = self.token_length
        with torch.no_grad():
            Q_raw = self.backbone(query_input)
        if Q_raw.shape[-1] != self.d_model:
            raise ValueError(
                f"Chronos backbone hidden size {Q_raw.shape[-1]} does not match d_model {self.d_model}."
            )
        Q_feat = self._align_tokens(Q_raw)

        K_feat = self.candidate_k_proj(cand_in_norm.reshape(B * N_r, T, C_in))
        K_feat = self._align_tokens(K_feat)
        K_feat = K_feat.reshape(B, N_r * L, self.d_model)

        V_len_aligned = self.candidate_v_len_proj(
            cand_out_norm.permute(0, 1, 3, 2)
        ).permute(0, 1, 3, 2)

        V_feat = self.candidate_v_proj(V_len_aligned.reshape(B * N_r, L, C_in))
        V_feat = V_feat.reshape(B, N_r * L, self.d_model)

        F_t = self._time_cross_attention(Q_feat, K_feat, V_feat)

        F_f2t = self.freq_attn(Q_feat, K_feat, V_feat, num_candidates=N_r)

        if return_gate:
            F_fuse, gate_weights = self.gated_fusion(F_t, F_f2t, return_gate=True)
        else:
            F_fuse = self.gated_fusion(F_t, F_f2t)

        prediction_norm = self.prediction_head(F_fuse)

        prediction = self._instance_denorm(prediction_norm, query_stats)

        result = {"prediction": prediction}

        if target is not None:

            loss = F.mse_loss(prediction, target)
            result["loss"] = loss

        if return_gate:
            result["gate_weights"] = gate_weights

        return result

    def _align_tokens(self, x: torch.Tensor) -> torch.Tensor:

        if x.shape[1] == self.token_length:
            return x
        x = x.transpose(1, 2)
        x = F.interpolate(
            x, size=self.token_length, mode="linear", align_corners=False
        )
        return x.transpose(1, 2)

    def _time_cross_attention(
        self, Q_feat: torch.Tensor, K_feat: torch.Tensor, V_feat: torch.Tensor
    ) -> torch.Tensor:
        return self.time_attn(Q_feat, K_feat, V_feat)

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    def state_dict_for_save(self):
        return {
            key: value
            for key, value in self.state_dict().items()
            if not key.startswith("backbone.")
        }

    def count_parameters(self) -> Dict[str, int]:

        params = {
            "backbone_frozen": sum(p.numel() for p in self.backbone.parameters()),
            "candidate_k_proj": sum(p.numel() for p in self.candidate_k_proj.parameters()),
            "candidate_v": sum(p.numel() for p in self.candidate_v_len_proj.parameters())
                          + sum(p.numel() for p in self.candidate_v_proj.parameters()),
            "time_attn": sum(p.numel() for p in self.time_attn.parameters()),
            "freq_attn": sum(p.numel() for p in self.freq_attn.parameters()),
            "gated_fusion": sum(p.numel() for p in self.gated_fusion.parameters()),
            "prediction_head": sum(p.numel() for p in self.prediction_head.parameters()),
        }
        params["trainable"] = sum(
            value for key, value in params.items() if key != "backbone_frozen"
        )
        params["total"] = params["trainable"] + params["backbone_frozen"]
        return params
