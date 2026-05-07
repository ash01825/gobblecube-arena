"""
Run this ONCE locally to export GRU weights from .pth files to numpy .npz files.
These numpy files are used by predict.py at inference, eliminating the PyTorch
dependency inside Docker and saving ~600MB from the image.

Usage:
    python export_weights.py
"""
import os
import torch
import numpy as np
from pathlib import Path

# Must match the model architecture in model.py (the reverted commit)
class PureCumSumGRU(torch.nn.Module):
    def __init__(self, input_size=15, hidden_size=128, dropout=0.20):
        super().__init__()
        self.gru = torch.nn.GRU(
            input_size, hidden_size, num_layers=2,
            batch_first=True, bidirectional=True, dropout=dropout
        )
        self.traj_head = torch.nn.Sequential(
            torch.nn.Linear(hidden_size * 2, 64),
            torch.nn.LayerNorm(64),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(64, 16)
        )

weights_dir = Path("weights")
seeds = [42, 123, 456]

for seed in seeds:
    path = weights_dir / f"gru_seed_{seed}.pth"
    payload = torch.load(path, map_location="cpu", weights_only=False)
    sd = payload["model_state_dict"]
    stats = payload["stats"]

    out = {}
    for k, v in sd.items():
        out[k] = v.numpy()
    # Save normalization stats too (only need from first seed)
    out["stats_mean"] = stats["mean"]
    out["stats_std"] = stats["std"]

    np.savez_compressed(weights_dir / f"gru_seed_{seed}.npz", **out)
    print(f"Exported seed {seed}")

print("Done. You can now rebuild Docker without torch.")
