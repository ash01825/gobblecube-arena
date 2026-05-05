import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np


class OptimizedCrossingDataset(Dataset):
    def __init__(self, parquet_path, is_train=True, stats=None):
        df = pd.read_parquet(parquet_path)
        self.is_train, self.has_targets = is_train, "will_cross_2s" in df.columns
        FW, FH = 1920.0, 1080.0
        F_EST = FW * 0.7

        def safe_stack(series):
            processed = []
            for x in series:
                try:
                    arr = np.array(list(x), dtype=np.float32)
                    if arr.size == 0:
                        val = np.zeros((16, 4) if "bbox" in series.name else (16,), dtype=np.float32)
                    elif len(arr) < 16:
                        val = np.pad(arr, [(16 - len(arr), 0)] + ([(0, 0)] if arr.ndim > 1 else []), mode='edge')
                    else:
                        val = arr[-16:]
                    processed.append(val)
                except:
                    processed.append(np.zeros((16, 4) if "bbox" in series.name else (16,), dtype=np.float32))
            return np.array(processed, dtype=np.float32)

        bboxes = safe_stack(df["bbox_history"])
        speeds, yaws = safe_stack(df["ego_speed_history"]), np.clip(safe_stack(df["ego_yaw_history"]), -5.0, 5.0)

        # --- RAW PIXELS ---
        cx, cy = (bboxes[:, :, 0] + bboxes[:, :, 2]) / 2.0, (bboxes[:, :, 1] + bboxes[:, :, 3]) / 2.0
        w, h = (bboxes[:, :, 2] - bboxes[:, :, 0]), (bboxes[:, :, 3] - bboxes[:, :, 1])

        # --- KINEMATICS (In Pixels) ---
        ego_disp_x = yaws * F_EST * (1.0 / 15.0)
        vx_raw = np.diff(cx, axis=1, prepend=cx[:, 0:1])
        vy_raw = np.diff(cy, axis=1, prepend=cy[:, 0:1])

        vx_comp = vx_raw + ego_disp_x
        vy_comp = vy_raw

        ax_comp = np.diff(vx_comp, axis=1, prepend=vx_comp[:, 0:1])
        ay_comp = np.diff(vy_comp, axis=1, prepend=vy_comp[:, 0:1])
        dw, dh = np.diff(w, axis=1, prepend=w[:, 0:1]), np.diff(h, axis=1, prepend=h[:, 0:1])

        # --- NORMALIZED FOR NEURAL NET ---
        X_cont = np.stack([
            cx / FW, cy / FH, w / FW, h / FH,  # 1-4
            vx_raw / FW, vy_raw / FH,  # 5-6
            vx_comp / FW, vy_comp / FH,  # 7-8
            ax_comp / FW, ay_comp / FH,  # 9-10
            dw / FW, dh / FH,  # 11-12
            speeds, yaws  # 13-14
        ], axis=-1)

        if stats is None:
            self.mean, self.std = np.mean(X_cont, axis=(0, 1), keepdims=True), np.std(X_cont, axis=(0, 1),
                                                                                      keepdims=True) + 1e-6
        else:
            self.mean, self.std = stats['mean'], stats['std']

        X_norm = (X_cont - self.mean) / self.std
        X_bin = np.repeat(df["ego_available"].to_numpy().astype(np.float32)[:, None, None], 16, axis=1)
        self.X = torch.from_numpy(np.concatenate([X_norm, X_bin], axis=-1)).float()

        # --- EXACT PIXEL VELOCITY FOR PHYSICS INTEGRATION ---
        # BUG FIX: Removed * FW and * FH. These are already in pure pixels!
        last_vx_px = cx[:, 15] - cx[:, 14]
        last_vy_px = cy[:, 15] - cy[:, 14]
        last_vw_px = w[:, 15] - w[:, 14]
        last_vh_px = h[:, 15] - h[:, 14]
        self.last_vel_px = torch.from_numpy(np.stack([last_vx_px, last_vy_px, last_vw_px, last_vh_px], axis=-1)).float()

        if self.has_targets:
            self.y_intent = torch.from_numpy(df["will_cross_2s"].astype(np.float32).to_numpy()[:, None]).float()
            y_traj = np.zeros((len(df), 16), dtype=np.float32)
            horizons = ["bbox_500ms", "bbox_1000ms", "bbox_1500ms", "bbox_2000ms"]
            for i, h_col in enumerate(horizons):
                fb = np.array(df[h_col].tolist(), dtype=np.float32)
                # BUG FIX: Removed * FW and * FH from cx, cy, w, h.
                y_traj[:, i * 4:(i + 1) * 4] = np.stack([(fb[:, 0] + fb[:, 2]) / 2.0 - cx[:, 15],
                                                         (fb[:, 1] + fb[:, 3]) / 2.0 - cy[:, 15],
                                                         (fb[:, 2] - fb[:, 0]) - w[:, 15],
                                                         (fb[:, 3] - fb[:, 1]) - h[:, 15]], axis=-1)
            self.y_traj = torch.from_numpy(np.clip(y_traj, -500.0, 500.0)).float()

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return (self.X[idx], self.y_intent[idx], self.y_traj[idx], self.last_vel_px[idx]) if self.has_targets else (
            self.X[idx], self.last_vel_px[idx])

    def get_stats(self):
        return {'mean': self.mean, 'std': self.std}