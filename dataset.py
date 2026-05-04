import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
import sys


class OptimizedCrossingDataset(Dataset):
    def __init__(self, parquet_path, is_train=True, stats=None):
        # 1. LOAD DATA
        print(f"--- Attempting Load: {parquet_path} ---", flush=True)
        try:
            # Using default engine for maximum compatibility with your environment
            df = pd.read_parquet(parquet_path)
            print(f"--- Success! Found {len(df)} rows ---", flush=True)
        except Exception as e:
            print(f"FATAL: Pandas failed to load the file: {e}", flush=True)
            sys.exit(1)

        self.is_train = is_train
        self.has_targets = "will_cross_2s" in df.columns
        FW, FH = 1920.0, 1080.0

        # 2. VECTORIZATION HELPERS
        # Helper A: For history sequences (Expected 16 frames)
        def safe_stack_history(series, inner_shape=None):
            processed = []
            target_len = 16
            for x in series:
                try:
                    arr = np.array(x, dtype=np.float32)
                    if arr.size == 0:
                        val = np.zeros((target_len, *inner_shape) if inner_shape else (target_len,), dtype=np.float32)
                    elif len(arr) < target_len:
                        pad_width = target_len - len(arr)
                        pad_shape = [(pad_width, 0)]
                        if inner_shape: pad_shape.append((0, 0))
                        val = np.pad(arr, pad_shape, mode='constant')
                    elif len(arr) > target_len:
                        val = arr[-target_len:]
                    else:
                        val = arr
                    processed.append(val)
                except:
                    processed.append(
                        np.zeros((target_len, *inner_shape) if inner_shape else (target_len,), dtype=np.float32))
            return np.array(processed, dtype=np.float32)

        # Helper B: For single horizon boxes (Expected 4 values: [x1, y1, x2, y2])
        def safe_stack_targets(series):
            # Horizons are single boxes, not sequences of frames
            return np.array(series.tolist(), dtype=np.float32)

        # 3. EXTRACT HISTORY
        print("Vectorizing history columns...", flush=True)
        try:
            bboxes = safe_stack_history(df["bbox_history"], inner_shape=(4,))
            speeds = safe_stack_history(df["ego_speed_history"])
            yaws = safe_stack_history(df["ego_yaw_history"])
            print(f"Shapes validated: Bboxes {bboxes.shape}, Speeds {speeds.shape}", flush=True)
        except Exception as e:
            print(f"FATAL Error in History Vectorization: {e}", flush=True)
            sys.exit(1)

        # 4. KINETICS CALCULATIONS
        cx = (bboxes[:, :, 0] + bboxes[:, :, 2]) / 2.0 / FW
        cy = (bboxes[:, :, 1] + bboxes[:, :, 3]) / 2.0 / FH
        w = (bboxes[:, :, 2] - bboxes[:, :, 0]) / FW
        h = (bboxes[:, :, 3] - bboxes[:, :, 1]) / FH

        vx = np.diff(cx, axis=1, prepend=cx[:, 0:1])
        vy = np.diff(cy, axis=1, prepend=cy[:, 0:1])
        ax = np.diff(vx, axis=1, prepend=vx[:, 0:1])
        ay = np.diff(vy, axis=1, prepend=vy[:, 0:1])

        yaws = np.clip(yaws, -5.0, 5.0)
        X_cont = np.stack([cx, cy, w, h, vx, vy, ax, ay, speeds, yaws], axis=-1)

        # 5. NORMALIZATION
        if stats is None:
            self.mean = np.mean(X_cont, axis=(0, 1), keepdims=True)
            self.std = np.std(X_cont, axis=(0, 1), keepdims=True)
            self.std[self.std == 0] = 1e-6
        else:
            self.mean, self.std = stats['mean'], stats['std']

        X_cont = (X_cont - self.mean) / self.std

        # 6. BINARY & CONTEXT FEATURES
        print("Processing context features...", flush=True)
        ego_avail_mask = df["ego_available"].to_numpy().astype(bool)
        X_cont[~ego_avail_mask, :, 8:] = 0.0  # Wipe ego stats if sensor was offline

        is_day = (df["time_of_day"] == "daytime").astype(np.float32).to_numpy()
        is_night = (df["time_of_day"] == "nighttime").astype(np.float32).to_numpy()
        is_rain = (df["weather"] == "rain").astype(np.float32).to_numpy()
        is_snow = (df["weather"] == "snow").astype(np.float32).to_numpy()
        ego_on = ego_avail_mask.astype(np.float32)

        X_bin_flat = np.stack([ego_on, is_day, is_night, is_rain, is_snow], axis=-1)
        X_bin = np.repeat(X_bin_flat[:, None, :], 16, axis=1)

        # 7. FINAL INPUT ASSEMBLY (CPU RAM)
        self.X = torch.from_numpy(np.concatenate([X_cont, X_bin], axis=-1)).float()
        self.ped_ids = df["ped_id"].tolist()

        # 8. TARGET PRE-COMPUTATION
        if self.has_targets:
            print("Pre-computing targets...", flush=True)
            self.y_intent = torch.from_numpy(df["will_cross_2s"].astype(np.float32).to_numpy()[:, None]).float()

            last_cx, last_cy = cx[:, 15] * FW, cy[:, 15] * FH
            last_w, last_h = w[:, 15] * FW, h[:, 15] * FH

            horizons = ["bbox_500ms", "bbox_1000ms", "bbox_1500ms", "bbox_2000ms"]
            y_traj_raw = np.zeros((len(df), 16), dtype=np.float32)

            for i, h_col in enumerate(horizons):
                # Use target-specific stacker for single boxes
                fut_boxes = safe_stack_targets(df[h_col])

                f_cx = (fut_boxes[:, 0] + fut_boxes[:, 2]) / 2.0
                f_cy = (fut_boxes[:, 1] + fut_boxes[:, 3]) / 2.0
                f_w = fut_boxes[:, 2] - fut_boxes[:, 0]
                f_h = fut_boxes[:, 3] - fut_boxes[:, 1]

                idx = i * 4
                y_traj_raw[:, idx] = f_cx - last_cx
                y_traj_raw[:, idx + 1] = f_cy - last_cy
                y_traj_raw[:, idx + 2] = f_w - last_w
                y_traj_raw[:, idx + 3] = f_h - last_h

            if stats is None:
                self.traj_std = np.std(y_traj_raw) + 1e-6
            else:
                self.traj_std = stats['traj_std']

            self.y_traj = torch.from_numpy(y_traj_raw / self.traj_std).float()

        print("Dataset successfully initialized!", flush=True)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        if self.has_targets:
            return self.X[idx], self.y_intent[idx], self.y_traj[idx]
        return self.X[idx], self.ped_ids[idx]

    def get_stats(self):
        return {'mean': self.mean, 'std': self.std, 'traj_std': self.traj_std}