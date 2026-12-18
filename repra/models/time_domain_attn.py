import torch
import torch.nn as nn

class TimeDomainCrossAttention(nn.Module):

    def __init__(
        self,
        d_model: int = 512,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.d_model = d_model
        self.num_heads = num_heads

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

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        Q_t: torch.Tensor,
        K_t: torch.Tensor,
        V_t: torch.Tensor,
    ) -> torch.Tensor:
        attn_out, _ = self.cross_attn(Q_t, K_t, V_t)
        H_t = self.norm1(Q_t + self.dropout(attn_out))
        F_t = self.norm2(H_t + self.ffn(H_t))
        return F_t
