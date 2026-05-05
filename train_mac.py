import os
import sys
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path

# Setup environment and paths
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.append(script_dir)

from dataset_mac import OptimizedCrossingDataset
from model import CrossingModel


class LeaderboardLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        # Horizon weights emphasizing the hard-to-predict 2.0s mark
        self.register_buffer('hw', torch.tensor([1.0, 1.0, 1.5, 2.0]))

    def forward(self, i_logits, t_preds, i_targets, t_targets):
        # Heavy weighting on BCE to break the 0.2488 score floor
        bce_loss = self.bce(i_logits, i_targets)

        t_err = F.smooth_l1_loss(t_preds.view(-1, 4, 4), t_targets.view(-1, 4, 4), beta=5.0, reduction='none')
        traj_loss = (t_err.mean(dim=-1) * self.hw).mean()

        return (3.0 * bce_loss) + (0.005 * traj_loss), bce_loss, traj_loss


def train():
    # 1. Dataset Setup
    ds = OptimizedCrossingDataset("data/train.parquet")
    train_stats = ds.get_stats()
    dev_ds = OptimizedCrossingDataset("data/dev.parquet", is_train=False, stats=train_stats)

    loader = DataLoader(ds, batch_size=128, shuffle=True)
    dev_loader = DataLoader(dev_ds, batch_size=128)

    # 2. Device Selection
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print("Igniting Engine on: NVIDIA CUDA")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Igniting Engine on: Apple Silicon (MPS)")
    else:
        device = torch.device("cpu")
        print("Igniting Engine on: CPU")

    # 3. Model & Optimizer
    model = CrossingModel().to(device)
    criterion = LeaderboardLoss().to(device)

    optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-3)
    epochs = 40
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # 4. Tracking Variables
    best_score = float('inf')
    model_path = Path("model_weights.pth")
    BCE_FLOOR = 0.2488
    ADE_FLOOR = 49.80

    print("\nStarting Training...")
    for epoch in range(epochs):
        t0 = time.time()

        # Training Phase
        model.train()
        train_running_loss = 0.0
        for x, yi, yt in loader:
            x, yi, yt = x.to(device), yi.to(device), yt.to(device)

            optimizer.zero_grad(set_to_none=True)
            out_i, out_t = model(x)
            loss, _, _ = criterion(out_i, out_t, yi, yt)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_running_loss += loss.item()

        # Evaluation Phase
        model.eval()
        ebce, eade = 0.0, 0.0
        with torch.no_grad():
            for x, yi, yt in dev_loader:
                x, yi, yt = x.to(device), yi.to(device), yt.to(device)
                out_i, out_t = model(x)

                ebce += F.binary_cross_entropy_with_logits(out_i, yi).item()
                # ADE check (Distance in pixels for first 2 channels: x, y)
                eade += torch.norm(out_t.view(-1, 4, 4)[:, :, :2] - yt.view(-1, 4, 4)[:, :, :2], dim=2).mean().item()

        # Final Metrics
        ebce /= len(dev_loader)
        eade /= len(dev_loader)
        avg_train_loss = train_running_loss / len(loader)

        # Scoring Logic
        score = 0.5 * (ebce / BCE_FLOOR) + 0.5 * (eade / ADE_FLOOR)

        # Print Output
        duration = time.time() - t0
        print(f"Epoch {epoch + 1:03d} | Time: {duration:.2f}s | Tr_Loss: {avg_train_loss:.4f} | "
              f"Dev BCE: {ebce:.4f} | Dev ADE: {eade:.2f} px || SCORE: {score:.4f}")

        # Save Best Weights
        if score < best_score:
            best_score = score
            torch.save({
                'model_state_dict': model.state_dict(),
                'normalization_stats': train_stats,
                'epoch': epoch,
                'score': score
            }, model_path)
            print(f"  --> New Best Score! Model saved to {model_path}")

        scheduler.step()


if __name__ == "__main__":
    train()