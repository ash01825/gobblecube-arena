import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalAttention(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        # Learns which of the 16 frames are most important (e.g., the exact moment of hesitation)
        self.attention = nn.Linear(hidden_size, 1)

    def forward(self, hidden_states):
        # hidden_states: (Batch, Seq_Len=16, Hidden_Size)
        scores = self.attention(hidden_states)
        weights = F.softmax(scores, dim=1)
        # Weighted sum across the time dimension
        context = torch.sum(weights * hidden_states, dim=1)
        return context


class CrossingModel(nn.Module):
    def __init__(self, input_size=15, hidden_size=256, num_layers=2, dropout=0.2):
        super().__init__()

        # 1. Bidirectional Sequence Extractor
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )

        # Bi-GRU doubles the output dimension
        gru_out_size = hidden_size * 2

        # 2. Attention Mechanism
        self.attention = TemporalAttention(gru_out_size)

        # 3. Shared Representation (The Bottleneck)
        self.shared_mlp = nn.Sequential(
            nn.Linear(gru_out_size, 256),
            nn.LayerNorm(256),  # Stabilizes multi-task training
            nn.GELU(),  # Smoother gradients for kinematic physics
            nn.Dropout(dropout)
        )

        # 4. Intent Head (BCE) -> Outputs 1 logit
        self.intent_head = nn.Sequential(
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Linear(64, 1)
        )

        # 5. Trajectory Head (ADE) -> Outputs 16 offsets [dx, dy, dw, dh] * 4 horizons
        self.traj_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, 16)
        )

    def forward(self, x):
        gru_out, _ = self.gru(x)
        context = self.attention(gru_out)
        shared_features = self.shared_mlp(context)

        intent_logits = self.intent_head(shared_features)
        traj_preds = self.traj_head(shared_features)

        return intent_logits, traj_preds