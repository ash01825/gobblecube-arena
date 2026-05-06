import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from datetime import datetime

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from dataset_mac import OptimizedCrossingDataset
from model import DecoupledGRU, LSTMModel, ConvTransformer, TCNModel, MoE_GRU


# === LOSS FUNCTION A: Pure L1 (The 0.67 Regularizer) ===
class LossL1(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.register_buffer('hw', torch.tensor([1.0, 1.0, 1.5, 2.0]))

    def forward(self, i_logits, t_preds, i_targets, t_targets):
        b_loss = self.bce(i_logits, i_targets)
        t_err = F.l1_loss(t_preds.view(-1, 4, 4), t_targets.view(-1, 4, 4), reduction='none')
        t_loss = (t_err.mean(dim=-1) * self.hw).mean()
        return b_loss + (0.01 * t_loss), b_loss, t_loss


# === LOSS FUNCTION B: Huber (The Hybrid Approach) ===
class LossHuber(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.huber = nn.HuberLoss(delta=10.0)

    def forward(self, i_logits, t_preds, i_targets, t_targets):
        b_loss = self.bce(i_logits, i_targets)
        t_loss = self.huber(t_preds.view(-1, 4, 4), t_targets.view(-1, 4, 4))
        return b_loss + (0.01 * t_loss), b_loss, t_loss


def calculate_ade(traj_preds, traj_targets):
    p_c, t_c = traj_preds.view(-1, 4, 4)[:, :, :2], traj_targets.view(-1, 4, 4)[:, :, :2]
    return torch.norm(p_c - t_c, dim=2).mean().item()


def train_combatant(model_class, model_name, use_physics, loss_class, loss_name, ds, dev_ds, device, timestamp):
    run_name = f"{model_name}_Phys_{use_physics}_Loss_{loss_name}"
    print(f"\n{'=' * 70}")
    print(f"🚀 INITIATING RUN: {run_name}")
    print(f"{'=' * 70}")

    loader = DataLoader(ds, batch_size=256, shuffle=True)
    dev_loader = DataLoader(dev_ds, batch_size=256)

    model = model_class(use_physics=use_physics).to(device)
    criterion = loss_class().to(device)

    # L2 Regularization (Weight Decay) is kept standard across all tests
    optimizer = optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)

    # Cosine Annealing ensures stable convergence at the end of training
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10)

    best_score, patience, max_patience = float('inf'), 0, 7
    BCE_FLOOR, ADE_FLOOR = 0.2488, 49.80

    os.makedirs("checkpoints", exist_ok=True)
    print(f"{'EP':<3} | {'Tr_BCE':<7} | {'Tr_Traj':<7} || {'Dev_BCE':<7} | {'Dev_ADE':<7} || {'SCORE':<7}")
    print("-" * 70)

    for epoch in range(30):  # Cap at 30 epochs per test to speed up the sweep
        model.train()
        train_bce, train_traj = 0.0, 0.0

        for x, yi, yt, vel in loader:
            x, yi, yt, vel = x.to(device), yi.to(device), yt.to(device), vel.to(device)
            optimizer.zero_grad(set_to_none=True)

            oi, ot = model(x, vel)
            loss, b_l, t_l = criterion(oi, ot, yi, yt)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_bce += b_l.item()
            train_traj += t_l.item()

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

        print(
            f"{epoch + 1:02d}  | {train_bce / len(loader):.4f}  | {train_traj / len(loader):.2f}   || {dev_bce:.4f}  | {dev_ade:.2f}px || {score:.4f}")

        if score < best_score:
            best_score = score
            patience = 0
            torch.save({'model_state_dict': model.state_dict(), 'stats': ds.get_stats()},
                       f"checkpoints/{run_name}_{timestamp}_Best.pth")
        else:
            patience += 1
            if patience >= max_patience:
                print(f"  [!] Early stopping triggered.")
                break


def main():
    print("Loading FIXED Dataset...")
    ds = OptimizedCrossingDataset("data/train_fixed.parquet")
    dev_ds = OptimizedCrossingDataset("data/dev.parquet", is_train=False, stats=ds.get_stats())
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    timestamp = datetime.now().strftime("%m%d_%H%M")

    # THE TEST MATRIX
    architectures = [
        (DecoupledGRU, "GRU"),
        (LSTMModel, "LSTM"),
        (ConvTransformer, "Transformer"),
        (TCNModel, "TCN"),
        (MoE_GRU, "MoE")
    ]

    physics_options = [True, False]  # True = Acceleration Integration, False = Residuals
    loss_options = [(LossL1, "L1"), (LossHuber, "Huber")]

    # Run the sweep!
    for model_class, model_name in architectures:
        for use_physics in physics_options:
            for loss_class, loss_name in loss_options:
                train_combatant(
                    model_class=model_class,
                    model_name=model_name,
                    use_physics=use_physics,
                    loss_class=loss_class,
                    loss_name=loss_name,
                    ds=ds,
                    dev_ds=dev_ds,
                    device=device,
                    timestamp=timestamp
                )

    print("\n🏆 GRAND SWEEP COMPLETE. Check 'checkpoints/' folder for the winners. 🏆")


if __name__ == "__main__":
    main()