import torch
import torch.nn as nn

class PureCumSumGRU(nn.Module):
    def __init__(self, input_size=15, hidden_size=128, dropout=0.20):
        super().__init__()
        self.gru = nn.GRU(
            input_size, 
            hidden_size, 
            num_layers=2, 
            batch_first=True, 
            bidirectional=True, 
            dropout=dropout
        )
        self.traj_head = nn.Sequential(
            nn.Linear(hidden_size * 2, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 16)
        )

    def forward(self, x, last_vel_px):
        out, _ = self.gru(x)
        last_hidden = out[:, -1, :]

        dv = self.traj_head(last_hidden).view(-1, 4, 4) * 0.1

        v1 = last_vel_px + dv[:, 0]
        v2 = v1 + dv[:, 1]
        v3 = v2 + dv[:, 2]
        v4 = v3 + dv[:, 3]

        p1 = v1 * 8.0
        p2 = p1 + (v2 * 7.0)
        p3 = p2 + (v3 * 8.0)
        p4 = p3 + (v4 * 7.0)

        return torch.stack([p1, p2, p3, p4], dim=1).view(-1, 16)