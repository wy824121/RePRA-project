import torch
import torch.nn as nn

class AdaptiveGatedFusion(nn.Module):

    def __init__(self, d_model: int = 512):
        super().__init__()

        self.gate_conv = nn.Conv1d(
            in_channels=2 * d_model,
            out_channels=d_model,
            kernel_size=1,
            stride=1,
            padding=0,
        )

        self._init_weights()

    def _init_weights(self):

        nn.init.xavier_uniform_(self.gate_conv.weight)

        nn.init.constant_(self.gate_conv.bias, -1.0)

    def forward(
        self,
        F_t: torch.Tensor,
        F_f2t: torch.Tensor,
        return_gate: bool = False,
    ):

        concat = torch.cat([F_t, F_f2t], dim=-1)
        concat = concat.transpose(1, 2)

        G = torch.sigmoid(self.gate_conv(concat))
        G = G.transpose(1, 2)

        F_fuse = F_t + G * F_f2t

        if return_gate:
            return F_fuse, G
        return F_fuse
