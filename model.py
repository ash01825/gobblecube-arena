import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossingModel(nn.Module):
    def __init__(self, input_size=15, hidden_size=256, num_layers=2, dropout=0.3):
        super().__init__()
        # Deeper GRU to capture high-level temporal behavioral features[cite: 3, 4]
        self.gru = nn.GRU(input_size, hidden_size, num_layers,
                          batch_first=True, bidirectional=True, dropout=dropout)

        gru_out_size = hidden_size * 2
        self.attention = nn.Linear(gru_out_size, 1)

        self.shared_mlp = nn.Sequential(
            nn.Linear(gru_out_size, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        # Two heads: Intent (BCE) and Kinematics (ADE)
        self.intent_head = nn.Sequential(nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 1))
        # 4 horizons * 5 predicted steps (initial velocity + 4 accelerations)
        self.kinematic_head = nn.Sequential(nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 20))

    def forward(self, x):
        gru_out, _ = self.gru(x)
        # Temporal attention mechanism[cite: 3, 7]
        weights = F.softmax(self.attention(gru_out), dim=1)
        context = torch.sum(weights * gru_out, dim=1)
        feat = self.shared_mlp(context)

        intent_logits = self.intent_head(feat)
        kin = self.kinematic_head(feat)

        # Cumsum integration logic to ensure smooth trajectories[cite: 7]
        init_v = kin[:, :4]
        accels = kin[:, 4:].view(-1, 4, 4)

        v1 = init_v + accels[:, 0]
        v2 = v1 + accels[:, 1]
        v3 = v2 + accels[:, 2]
        v4 = v3 + accels[:, 3]

        # Integration into displacement[cite: 7]
        d1 = v1 * 8.0
        d2 = d1 + v2 * 7.0
        d3 = d2 + v3 * 8.0
        d4 = d3 + v4 * 7.0

        return intent_logits, torch.stack([d1, d2, d3, d4], dim=1).view(-1, 16)