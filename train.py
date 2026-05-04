import os
import sys

# 1. THE ABSOLUTE FIRST THING: Fix the OpenMP conflict
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# 2. Tell Python where your files are
script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.append(script_dir)

# 3. Load Data libraries BEFORE Torch
import pandas as pd
import numpy as np
from dataset import OptimizedCrossingDataset

# 4. NOW load Torch
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path
import time

# 5. Load your model
from model import CrossingModel


class CrossingChallengeLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, traj_weight=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.traj_weight = traj_weight
        self.smooth_l1 = nn.SmoothL1Loss(reduction='none')
        self.register_buffer('horizon_weights', torch.tensor([1.0, 0.8, 0.5, 0.2], dtype=torch.float32))

    def forward(self, intent_logits, traj_preds, intent_targets, traj_targets):
        # Intent (Focal Loss)
        bce_loss = F.binary_cross_entropy_with_logits(intent_logits, intent_targets, reduction='none')
        pt = torch.exp(-bce_loss)
        focal_weight = (1 - pt) ** self.gamma
        alpha_t = self.alpha * intent_targets + (1 - self.alpha) * (1 - intent_targets)
        focal_loss = (alpha_t * focal_weight * bce_loss).mean()

        # Trajectory (Huber Loss)
        traj_preds_reshaped = traj_preds.view(-1, 4, 4)
        traj_targets_reshaped = traj_targets.view(-1, 4, 4)
        raw_traj_loss = self.smooth_l1(traj_preds_reshaped, traj_targets_reshaped)
        horizon_loss = raw_traj_loss.mean(dim=-1)
        weighted_horizon_loss = horizon_loss * self.horizon_weights
        traj_loss = weighted_horizon_loss.mean()

        return focal_loss + (self.traj_weight * traj_loss), focal_loss, traj_loss


def train():
    print("Loading Train Set (CPU RAM)...")
    train_dataset = OptimizedCrossingDataset("data/train.parquet", is_train=True)
    train_stats = train_dataset.get_stats()

    print("Loading Dev Set (CPU RAM - Frozen Stats)...")
    dev_dataset = OptimizedCrossingDataset("data/dev.parquet", is_train=False, stats=train_stats)

    # NOW initialize the GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Igniting Engine on: {device}")

    # num_workers=0 prevents multiprocessing crashes
    # In train.py
    train_loader = DataLoader(train_dataset, batch_size=1024, shuffle=True, num_workers=0)
    dev_loader = DataLoader(dev_dataset, batch_size=1024, shuffle=False, num_workers=0)

    model = CrossingModel().to(device)
    # torch.compile(model) <-- Commented out for absolute stability

    criterion = CrossingChallengeLoss().to(device)
    # In train.py
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)  # Dropped from 2e-3
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)

    epochs = 100
    best_dev_loss = float('inf')
    patience_counter = 0
    patience_limit = 15
    model_path = Path("model_weights.pth")

    print("\nStarting Training...")
    for epoch in range(epochs):
        t0 = time.time()

        # --- TRAIN PASS ---
        model.train()
        train_loss, train_focal, train_traj = 0.0, 0.0, 0.0

        for X, y_intent, y_traj in train_loader:
            # Safely move batch to GPU here
            X, y_intent, y_traj = X.to(device), y_intent.to(device), y_traj.to(device)

            optimizer.zero_grad(set_to_none=True)

            # Autocast enables the RTX 4090 Tensor Cores
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                intent_logits, traj_preds = model(X)
                loss, f_loss, t_loss = criterion(intent_logits, traj_preds, y_intent, y_traj)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += loss.item()
            train_focal += f_loss.item()
            train_traj += t_loss.item()

        train_loss /= len(train_loader)

        # --- DEV PASS ---
        model.eval()
        dev_loss, dev_focal, dev_traj = 0.0, 0.0, 0.0

        with torch.no_grad():
            for X, y_intent, y_traj in dev_loader:
                X, y_intent, y_traj = X.to(device), y_intent.to(device), y_traj.to(device)

                with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                    intent_logits, traj_preds = model(X)
                    loss, f_loss, t_loss = criterion(intent_logits, traj_preds, y_intent, y_traj)

                dev_loss += loss.item()
                dev_focal += f_loss.item()
                dev_traj += t_loss.item()

        dev_loss /= len(dev_loader)
        scheduler.step(dev_loss)

        epoch_time = time.time() - t0
        print(f"Epoch {epoch + 1:03d} | Time: {epoch_time:.2f}s | "
              f"Train Loss: {train_loss:.4f} | Dev Loss: {dev_loss:.4f} "
              f"(Focal: {dev_focal / len(dev_loader):.4f}, Traj: {dev_traj / len(dev_loader):.4f})")

        if dev_loss < best_dev_loss:
            best_dev_loss = dev_loss
            patience_counter = 0
            torch.save({
                'model_state_dict': model.state_dict(),
                'normalization_stats': train_stats
            }, model_path)
        else:
            patience_counter += 1
            if patience_counter >= patience_limit:
                print(f"\nEarly stopping! No improvement for {patience_limit} epochs.")
                break


if __name__ == "__main__":
    train()