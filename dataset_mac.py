import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
import sys


class OptimizedCrossingDataset(Dataset):
    def __init__(self, parquet_path, is_train=True, stats=None):
        print(f"--- Loading: {parquet_path} ---", flush=True)
        try:
            df = pd.read_parquet(parquet_path)
        except Exception as e:
            print(f"FATAL: Parquet load failed: {e}", flush=True)
            sys.exit(1)

        self.is_train = is_train
        self.has_targets = "will_cross_2s" in df.columns
        FW, FH = 1920.0, 1080.0

        def safe_stack(series, length=16, dims=None):
            processed = []
            for x in series:
                try:
                    # Converting to list first handles inconsistent object types in Parquet
                    arr = np.array(x, dtype=np.float32)
                    if arr.size == 0:
                        val = np.zeros((length, *dims) if dims else (length,), dtype=np.float32)
                    elif len(arr) < length:
                        val = np.pad(arr, [(length - len(arr), 0)] + ([(0, 0)] if dims else []), mode='constant')
                    else:
                        val = arr[-length:]
                    processed.append(val)
                except (ValueError, TypeError):
                    # Safety net for malformed data
                    processed.append(np.zeros((length, *dims) if dims else (length,), dtype=np.float32))
            return np.array(processed, dtype=np.float32)

        print("Vectorizing history...", flush=True)
        bboxes = safe_stack(df["bbox_history"], dims=(4,))
        speeds = safe_stack(df["ego_speed_history"])
        yaws = np.clip(safe_stack(df["ego_yaw_history"]), -5.0, 5.0)

        cx = (bboxes[:, :, 0] + bboxes[:, :, 2]) / 2.0 / FW
        cy = (bboxes[:, :, 1] + bboxes[:, :, 3]) / 2.0 / FH
        w = (bboxes[:, :, 2] - bboxes[:, :, 0]) / FW
        h = (bboxes[:, :, 3] - bboxes[:, :, 1]) / FH

        vx, vy = np.diff(cx, axis=1, prepend=cx[:, 0:1]), np.diff(cy, axis=1, prepend=cy[:, 0:1])
        # dw and dh help the model detect "stepping into road" via depth/scale changes[cite: 7]
        dw, dh = np.diff(w, axis=1, prepend=w[:, 0:1]), np.diff(h, axis=1, prepend=h[:, 0:1])
        ax, ay = np.diff(vx, axis=1, prepend=vx[:, 0:1]), np.diff(vy, axis=1, prepend=vy[:, 0:1])

        # 12 Continuous Features
        X_cont = np.stack([cx, cy, w, h, vx, vy, dw, dh, ax, ay, speeds, yaws], axis=-1)

        if stats is None:
            self.mean = np.mean(X_cont, axis=(0, 1), keepdims=True)
            self.std = np.std(X_cont, axis=(0, 1), keepdims=True) + 1e-6
        else:
            self.mean, self.std = stats['mean'], stats['std']

        X_cont = (X_cont - self.mean) / self.std

        # 3 Binary Features
        ego_on = df["ego_available"].astype(np.float32).to_numpy()
        is_day = (df["time_of_day"] == "daytime").astype(np.float32).to_numpy()
        is_night = (df["time_of_day"] == "nighttime").astype(np.float32).to_numpy()

        X_bin = np.repeat(np.stack([ego_on, is_day, is_night], axis=-1)[:, None, :], 16, axis=1)

        # 15 Total Input Features
        self.X = torch.from_numpy(np.concatenate([X_cont, X_bin], axis=-1)).float()
        self.ped_ids = df["ped_id"].tolist()

        if self.has_targets:
            print("Pre-computing targets...", flush=True)
            self.y_intent = torch.from_numpy(df["will_cross_2s"].astype(np.float32).to_numpy()[:, None]).float()

            y_traj = np.zeros((len(df), 16), dtype=np.float32)
            horizons = ["bbox_500ms", "bbox_1000ms", "bbox_1500ms", "bbox_2000ms"]
            for i, h_col in enumerate(horizons):
                fb = np.array(df[h_col].tolist(), dtype=np.float32)
                # Store relative offsets from last known frame
                idx = i * 4
                y_traj[:, idx] = (fb[:, 0] + fb[:, 2]) / 2.0 - cx[:, 15] * FW
                y_traj[:, idx + 1] = (fb[:, 1] + fb[:, 3]) / 2.0 - cy[:, 15] * FH
                y_traj[:, idx + 2] = (fb[:, 2] - fb[:, 0]) - w[:, 15] * FW
                y_traj[:, idx + 3] = (fb[:, 3] - fb[:, 1]) - h[:, 15] * FH

            self.y_traj = torch.from_numpy(np.clip(y_traj, -500.0, 500.0)).float()

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        if self.has_targets: return self.X[idx], self.y_intent[idx], self.y_traj[idx]
        return self.X[idx], self.ped_ids[idx]

    def get_stats(self):
        return {'mean': self.mean, 'std': self.std}