import os
import sys
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path: sys.path.append(script_dir)

from dataset_mac import OptimizedCrossingDataset
from model import CrossingModel


class DecoupledLoss(nn.Module):
    def __init__(self):
        super().__init__()
        # Pure Calibration BCE. No weights, no smoothing.
        self.bce = nn.BCEWithLogitsLoss()
        self.register_buffer('hw', torch.tensor([1.0, 1.0, 1.5, 2.0]))

    def forward(self, i_logits, t_preds, i_targets, t_targets):
        b_loss = self.bce(i_logits, i_targets)
        t_err = F.l1_loss(t_preds.view(-1, 4, 4), t_targets.view(-1, 4, 4), reduction='none')
        t_loss = (t_err.mean(dim=-1) * self.hw).mean()

        # Safe addition because networks are decoupled
        return b_loss + (0.01 * t_loss), b_loss, t_loss


def calculate_ade(traj_preds, traj_targets):
    p_c, t_c = traj_preds.view(-1, 4, 4)[:, :, :2], traj_targets.view(-1, 4, 4)[:, :, :2]
    return torch.norm(p_c - t_c, dim=2).mean().item()


def train():
    ds = OptimizedCrossingDataset("data/train.parquet")
    dev_ds = OptimizedCrossingDataset("data/dev.parquet", is_train=False, stats=ds.get_stats())
    loader = DataLoader(ds, batch_size=256, shuffle=True)
    dev_loader = DataLoader(dev_ds, batch_size=256)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Igniting Decoupled Architecture on: {device}")

    model = CrossingModel().to(device)
    criterion = DecoupledLoss().to(device)

    # Moderate Weight Decay for generalization
    optimizer = optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
    epochs = 40
    scheduler = optim.lr_scheduler.OneCycleLR(optimizer, max_lr=5e-4, steps_per_epoch=len(loader), epochs=epochs,
                                              pct_start=0.3)

    best_score, patience, max_patience = float('inf'), 0, 7
    BCE_FLOOR, ADE_FLOOR = 0.2488, 49.80

    for epoch in range(epochs):
        t0 = time.time()
        model.train()
        for x, yi, yt, vel in loader:
            x, yi, yt, vel = x.to(device), yi.to(device), yt.to(device), vel.to(device)
            optimizer.zero_grad(set_to_none=True)

            oi, ot = model(x, vel)
            loss, _, _ = criterion(oi, ot, yi, yt)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

        model.eval()
        dev_bce, dev_ade = 0.0, 0.0
        with torch.no_grad():
            for x, yi, yt, vel in dev_loader:
                x, yi, yt, vel = x.to(device), yi.to(device), yt.to(device), vel.to(device)
                oi, ot = model(x, vel)
                dev_bce += F.binary_cross_entropy_with_logits(oi, yi).item()
                dev_ade += calculate_ade(ot, yt)

        dev_bce /= len(dev_loader)
        dev_ade /= len(dev_loader)
        score = 0.5 * (dev_bce / BCE_FLOOR) + 0.5 * (dev_ade / ADE_FLOOR)

        print(f"Epoch {epoch + 1:02} | BCE: {dev_bce:.4f} | ADE: {dev_ade:.2f}px | SCORE: {score:.4f}")

        if score < best_score:
            best_score, patience = score, 0
            torch.save({'model_state_dict': model.state_dict(), 'stats': ds.get_stats()}, 'model_weights.pth')
            print("  --> New Best Score! Saved.")
        else:
            patience += 1
            if patience >= max_patience: break


if __name__ == "__main__":
    train()