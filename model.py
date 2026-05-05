import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalAttention(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.attn = nn.Linear(hidden_size, 1)
        self.register_buffer('bias', torch.linspace(-1.0, 2.0, 16).view(1, 16, 1))

    def forward(self, x):
        alpha = F.softmax(self.attn(x) + self.bias, dim=1)
        return torch.sum(alpha * x, dim=1)


class IntentNet(nn.Module):
    def __init__(self, input_size=15, hidden_size=128, dropout=0.5):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers=1, batch_first=True, bidirectional=True, dropout=0)
        self.attention = TemporalAttention(hidden_size * 2)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size * 2, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        g_out, _ = self.gru(x)
        return self.mlp(self.attention(g_out))


class TrajectoryNet(nn.Module):
    def __init__(self, input_size=15, hidden_size=256, dropout=0.2):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout)
        self.attention = TemporalAttention(hidden_size * 2)
        # Conditioned on the 1 Intent Logit
        self.mlp = nn.Sequential(
            nn.Linear((hidden_size * 2) + 1, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(256, 16)  # Outputs 16 acceleration parameters
        )

    def forward(self, x, last_vel_px, i_logits):
        g_out, _ = self.gru(x)
        feat = self.attention(g_out)

        # Combine GRU features with Detached Intent Logits (stops backward gradient flow into IntentNet)
        traj_input = torch.cat([feat, i_logits.detach()], dim=1)
        accels = self.mlp(traj_input).view(-1, 4, 4) * 0.1

        # Exact Physical Integration from provided starting velocity
        v1 = last_vel_px + accels[:, 0]
        v2 = v1 + accels[:, 1]
        v3 = v2 + accels[:, 2]
        v4 = v3 + accels[:, 3]

        return torch.stack([v1 * 8, v1 * 8 + v2 * 7, v1 * 8 + v2 * 7 + v3 * 8, v1 * 8 + v2 * 7 + v3 * 8 + v4 * 7],
                           dim=1).view(-1, 16)


class CrossingModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.intent_net = IntentNet()
        self.traj_net = TrajectoryNet()

    def forward(self, x, last_vel_px):
        i_logits = self.intent_net(x)
        t_preds = self.traj_net(x, last_vel_px, i_logits)
        return i_logits, t_preds