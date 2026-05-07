import os
import gc
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.metrics import log_loss

# Handle thread collisions for openmp 
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from dataset import OptimizedCrossingDataset, extract_enhanced_features
from model import PureCumSumGRU

def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")

def main():
    os.makedirs("checkpoints", exist_ok=True)
    device = get_device()
    print(f"Executing on: {device}")

    BCE_FLOOR, ADE_FLOOR = 0.2488, 49.80

    print("Loading datasets...")
    ds = OptimizedCrossingDataset("data/train_fixed.parquet")
    dev_ds = OptimizedCrossingDataset("data/dev.parquet", is_train=False, stats=ds.get_stats())

    X_tr = np.ascontiguousarray(extract_enhanced_features(ds.X))
    X_dv = np.ascontiguousarray(extract_enhanced_features(dev_ds.X))
    y_tr_int = ds.y_intent.numpy().flatten()
    y_dv_int = dev_ds.y_intent.numpy().flatten()
    y_tr_trj = ds.y_traj.numpy()
    y_dv_trj = dev_ds.y_traj.numpy()

    # --- Phase 1: Intent Classifiers ---
    print("Training intent classifiers...")
    
    cb_i = CatBoostClassifier(
        iterations=1500, 
        learning_rate=0.03, 
        depth=6, 
        l2_leaf_reg=3, 
        verbose=0, 
        random_seed=42
    )
    cb_i.fit(X_tr, y_tr_int, eval_set=(X_dv, y_dv_int), early_stopping_rounds=100)
    cb_i.save_model("checkpoints/cb_intent_oracle.cbm")
    
    cb_probs_tr = cb_i.predict_proba(X_tr)[:, 1]
    cb_probs_dv = cb_i.predict_proba(X_dv)[:, 1]

    xgb_i = xgb.XGBClassifier(
        n_estimators=1500,
        learning_rate=0.03,
        max_depth=6,
        n_jobs=1,
        random_state=42,
        early_stopping_rounds=100
    )
    xgb_i.fit(X_tr, y_tr_int, eval_set=[(X_dv, y_dv_int)], verbose=False)
    
    xgb_probs_tr = xgb_i.predict_proba(X_tr)[:, 1]
    xgb_probs_dv = xgb_i.predict_proba(X_dv)[:, 1]

    # Find optimal blend for intent
    best_intent_bce, best_w_int = float('inf'), 0.0
    for w in np.linspace(0.0, 1.0, 101):
        blend = (w * cb_probs_dv) + ((1 - w) * xgb_probs_dv)
        bce = log_loss(y_dv_int, blend)
        if bce < best_intent_bce:
            best_intent_bce = bce
            best_w_int = w

    print(f"Ensemble BCE: {best_intent_bce:.4f} (CatBoost: {best_w_int:.2f})")

    # Inject intent into trajectory features
    final_intent_tr = (best_w_int * cb_probs_tr) + ((1 - best_w_int) * xgb_probs_tr)
    final_intent_dv = (best_w_int * cb_probs_dv) + ((1 - best_w_int) * xgb_probs_dv)

    X_tr_traj = np.hstack([X_tr, final_intent_tr[:, None]])
    X_dv_traj = np.hstack([X_dv, final_intent_dv[:, None]])

    print("Training trajectory regressor...")
    cb_t = CatBoostRegressor(
        iterations=1000, 
        learning_rate=0.05, 
        depth=6, 
        loss_function='MultiRMSE', 
        verbose=0,
        random_seed=42
    )
    cb_t.fit(X_tr_traj, y_tr_trj, eval_set=(X_dv_traj, y_dv_trj), early_stopping_rounds=100)
    tree_traj_preds = cb_t.predict(X_dv_traj)
    cb_t.save_model("checkpoints/cb_traj_oracle.cbm")
    
    gc.collect()

    # --- Phase 2: Sequence Model (GRU) ---
    print("\nTraining GRU models...")
    loader = DataLoader(ds, batch_size=256, shuffle=True, num_workers=0)
    
    # DO NOT shuffle or use num_workers > 0 for dev loader to maintain exact order
    dev_loader = DataLoader(dev_ds, batch_size=256, shuffle=False, num_workers=0)

    huber_loss = nn.HuberLoss(delta=10.0, reduction='none')
    h_weights = torch.tensor([1.0, 1.0, 1.5, 2.0]).view(1, 4, 1).to(device)

    all_gru_preds = []
    seeds = [42, 123, 456]

    for seed in seeds:
        print(f"Training seed {seed}...")
        set_seed(seed)
        model = PureCumSumGRU(input_size=15).to(device)
        optimizer = optim.AdamW(model.parameters(), lr=8e-4, weight_decay=0.02)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)

        best_gru_ade, best_preds_for_seed = float('inf'), None

        for epoch in range(25):
            model.train()
            for x, yi, yt, vel in loader:
                x, yt, vel = x.to(device), yt.to(device), vel.to(device)

                # simple data augmentation
                if np.random.rand() < 0.25:
                    lam = np.random.beta(0.4, 0.4)
                    idx = torch.randperm(x.size(0)).to(device)
                    x = lam * x + (1 - lam) * x[idx]
                    yt = lam * yt + (1 - lam) * yt[idx]
                    vel = lam * vel + (1 - lam) * vel[idx]

                optimizer.zero_grad(set_to_none=True)
                ot = model(x, vel)

                if epoch < 10:
                    loss = (huber_loss(ot.view(-1, 4, 4), yt.view(-1, 4, 4)) * h_weights).mean()
                else:
                    p_c, t_c = ot.view(-1, 4, 4)[:, :, :2], yt.view(-1, 4, 4)[:, :, :2]
                    loss = (torch.norm(p_c - t_c, dim=2) * h_weights.squeeze(2)).mean()

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            model.eval()
            dev_ade = 0.0
            preds_list = []
            
            with torch.no_grad():
                for x_d, yi_d, yt_d, vel_d in dev_loader:
                    x_d, yt_d, vel_d = x_d.to(device), yt_d.to(device), vel_d.to(device)
                    ot = model(x_d, vel_d)
                    preds_list.append(ot.cpu().numpy())
                    p_c_t, t_c_t = ot.view(-1, 4, 4)[:, :, :2], yt_d.view(-1, 4, 4)[:, :, :2]
                    dev_ade += torch.norm(p_c_t - t_c_t, dim=2).mean().item()

            dev_ade /= len(dev_loader)
            scheduler.step(dev_ade)

            if dev_ade < best_gru_ade:
                best_gru_ade = dev_ade
                best_preds_for_seed = np.concatenate(preds_list, axis=0)
                torch.save(
                    {'model_state_dict': model.state_dict(), 'stats': ds.get_stats()},
                    f"checkpoints/gru_seed_{seed}.pth"
                )

        print(f"Seed {seed} best ADE: {best_gru_ade:.2f}")
        all_gru_preds.append(best_preds_for_seed)

    ensembled_gru_preds = np.mean(all_gru_preds, axis=0)

    # --- Phase 3: Horizon Blending ---
    print("\nOptimizing horizon blending weights...")
    t_targets = y_dv_trj.reshape(-1, 4, 4)[:, :, :2]
    p_gru = ensembled_gru_preds.reshape(-1, 4, 4)[:, :, :2]
    p_tree = tree_traj_preds.reshape(-1, 4, 4)[:, :, :2]

    # Ensure arrays match the exact validation target size
    assert p_gru.shape == t_targets.shape, f"GRU preds shape mismatch: {p_gru.shape} != {t_targets.shape}"
    assert p_tree.shape == t_targets.shape, f"Tree preds shape mismatch: {p_tree.shape} != {t_targets.shape}"

    best_weights = []
    total_ade = 0.0

    for horizon in range(4):
        best_h_ade = float('inf')
        best_w = 0.0

        gru_h = p_gru[:, horizon:horizon + 1, :]
        tree_h = p_tree[:, horizon:horizon + 1, :]
        targ_h = t_targets[:, horizon:horizon + 1, :]

        for w in np.linspace(0.0, 1.0, 1001):
            blend_h = (w * gru_h) + ((1 - w) * tree_h)
            ade_h = np.linalg.norm(blend_h - targ_h, axis=2).mean()

            if ade_h < best_h_ade:
                best_h_ade = ade_h
                best_w = w

        best_weights.append(best_w)
        total_ade += best_h_ade
        print(f"Horizon {horizon + 1} optimal weight: {best_w:.3f} (ADE: {best_h_ade:.2f})")

    best_blend_ade = total_ade / 4.0
    score = 0.5 * (best_intent_bce / BCE_FLOOR) + 0.5 * (best_blend_ade / ADE_FLOOR)
    
    print(f"\nFinal Score: {score:.4f} (BCE: {best_intent_bce:.4f}, ADE: {best_blend_ade:.2f})")

    with open("checkpoints/hyperparameters.txt", "w") as f:
        for i, w in enumerate(best_weights):
            f.write(f"h{i + 1}_weight:{w}\n")

if __name__ == "__main__":
    main()