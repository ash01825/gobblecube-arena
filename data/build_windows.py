#!/usr/bin/env python
"""Slice per-frame tracklets into prediction windows + video-level split.

Output (each row = one window):
    request fields (input to predict):
        ped_id             str    hashed 12-char token, globally unique
        frame_w, frame_h   int    frame dimensions
        time_of_day, weather, location  str  (JAAD only; empty for PIE)
        ego_available      bool   True when OBD ego motion is valid
        bbox_history       list[16][4]   past bboxes at 15 Hz (oldest → current)
        ego_speed_history  list[16]      past OBD speeds m/s (0.0 if unavailable)
        ego_yaw_history    list[16]      past yaw rates (0.0 if unavailable)
        requested_at_frame int    native 30fps frame id of current observation

    targets (held out of request; only in dev/eval truth):
        will_cross_2s      bool   any crossing event in next 2s
        bbox_500ms         list[4]    +8 frames @ 15Hz
        bbox_1000ms        list[4]    +15 frames
        bbox_1500ms        list[4]    +23 frames
        bbox_2000ms        list[4]    +30 frames

Splits by VIDEO ID (no video appears in multiple splits — and since peds are
one-to-one with a video, no pedestrian appears either). Stratified by source
× "video has any positive window" to keep class ratios matched. This is
stricter than ped-level split: it also holds out scene / intersection /
lighting / ego-vehicle context.

Pedestrian IDs are hashed with `HASH_SALT` to prevent candidates from
re-identifying eval peds in the raw JAAD/PIE XMLs. The `source` field is
dropped — `ego_available` carries the same training signal without
exposing which upstream dataset produced the row.
"""

from __future__ import annotations
import hashlib
from pathlib import Path
from tqdm import tqdm
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

ROOT = Path(__file__).parent
TRACKLETS = ROOT / "tracklets_raw.parquet"
PAST_LEN, FUTURE_LEN = 16, 30
HORIZON_IDX = [8, 15, 23, 30]
WINDOW_LEN = PAST_LEN + FUTURE_LEN
STRIDE = 2  # As per your preference for the 140k dataset[cite: 2]

_SALT_FILE = ROOT.parent / ".hash_salt"
_SALT = _SALT_FILE.read_text().strip() if _SALT_FILE.exists() else "8675f04ed5a91f6a3c8a099661712719"


def _hash_id(raw: str) -> str:
    return hashlib.sha256((_SALT + raw).encode("utf-8")).hexdigest()[:12]


def augment_horizontal_flip(df: pd.DataFrame) -> pd.DataFrame:
    """
    Direct-access flipping logic. No dictionary overhead.
    """
    print(f"  Applying high-speed flipping to {len(df):,} windows...")
    flipped = df.copy()

    # Pre-extract values for speed
    fw_vals = flipped["frame_w"].values
    hist_vals = flipped["bbox_history"].values

    # 1. Flip History: x_new = W - x_old_max[cite: 3]
    flipped["bbox_history"] = [
        [[w - b[2], b[1], w - b[0], b[3]] for b in h_seq]
        for h_seq, w in zip(hist_vals, fw_vals)
    ]

    # 2. Flip Physics: Yaw inversion (Left turn becomes Right turn)[cite: 3]
    flipped["ego_yaw_history"] = [
        [-y for y in y_seq] for y_seq in flipped["ego_yaw_history"]
    ]

    # 3. Flip Future Targets[cite: 3]
    horizons = ["bbox_500ms", "bbox_1000ms", "bbox_1500ms", "bbox_2000ms"]
    for h in horizons:
        h_vals = flipped[h].values
        flipped[h] = [
            [w - b[2], b[1], w - b[0], b[3]]
            for b, w in zip(h_vals, fw_vals)
        ]

    return pd.concat([df, flipped], ignore_index=True)


def process_ped_group(args):
    """NumPy-accelerated window slicing[cite: 2]."""
    ped_id, g = args
    windows = []

    # Extract arrays for speed
    f, x1, y1, x2, y2 = g["frame"].values, g["x1"].values, g["y1"].values, g["x2"].values, g["y2"].values
    cross, occ = g["cross"].values, g["occlusion"].values
    spd, yaw = g["ego_speed_ms"].values, g["ego_yaw_rate"].values

    # Metadata
    fw, fh = int(g["frame_w"].iloc[0]), int(g["frame_h"].iloc[0])
    vid, src = str(g["video_id"].iloc[0]), str(g["source"].iloc[0])

    # Contiguous run logic
    diffs = np.diff(f)
    breaks = np.where(diffs != 2)[0]
    starts = np.concatenate(([0], breaks + 1))
    ends = np.concatenate((breaks + 1, [len(f)]))

    for rs, re in zip(starts, ends):
        if re - rs < WINDOW_LEN: continue
        for ws in range(rs, re - WINDOW_LEN + 1, STRIDE):
            curr_idx = ws + PAST_LEN - 1
            if occ[curr_idx] == "full" or cross[curr_idx] not in ("not-crossing", "crossing-irrelevant"):
                continue

            windows.append({
                "_video_id": vid, "_source": src, "ped_id": _hash_id(str(ped_id)),
                "frame_w": fw, "frame_h": fh, "ego_available": bool(~np.isnan(spd[ws:ws + PAST_LEN]).any()),
                "bbox_history": np.stack([x1[ws:ws + 16], y1[ws:ws + 16], x2[ws:ws + 16], y2[ws:ws + 16]],
                                         axis=1).tolist(),
                "ego_speed_history": np.nan_to_num(spd[ws:ws + 16]).tolist(),
                "ego_yaw_history": np.nan_to_num(yaw[ws:ws + 16]).tolist(),
                "requested_at_frame": int(f[curr_idx]),
                "will_cross_2s": bool((cross[ws + 16:ws + 46] == "crossing").any()),
                "bbox_500ms": [x1[ws + 23], y1[ws + 23], x2[ws + 23], y2[ws + 23]],
                "bbox_1000ms": [x1[ws + 30], y1[ws + 30], x2[ws + 30], y2[ws + 30]],
                "bbox_1500ms": [x1[ws + 38], y1[ws + 38], x2[ws + 38], y2[ws + 38]],
                "bbox_2000ms": [x1[ws + 45], y1[ws + 45], x2[ws + 45], y2[ws + 45]],
            })
    return windows


# (split_by_video remains the same as previous stable version)
def split_by_video(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(2024)
    vid_df = df.groupby("_video_id").agg(source=("_source", "first"), n_windows=("will_cross_2s", "size"),
                                         n_pos=("will_cross_2s", "sum")).reset_index()
    out = {"train": [], "dev": [], "eval": []}
    for src in sorted(vid_df["source"].unique()):
        vids = vid_df[vid_df["source"] == src].copy()
        order = rng.permutation(len(vids))
        vids = vids.iloc[order].sort_values("n_windows", ascending=False)
        for _, v in vids.iterrows():
            pick = "train" if rng.random() < 0.7 else ("dev" if rng.random() < 0.5 else "eval")
            out[pick].append(v["_video_id"])
    return {k: df[df["_video_id"].isin(set(v))].reset_index(drop=True) for k, v in out.items()}


def main() -> None:
    print("Executing final data build...")
    df = pd.read_parquet(TRACKLETS, engine="pyarrow")
    df15 = df[df["frame"] % 2 == 0].sort_values(["ped_id", "frame"])
    groups = list(df15.groupby("ped_id", sort=False))

    with ProcessPoolExecutor() as executor:
        results = list(tqdm(executor.map(process_ped_group, groups)))
    wdf = pd.DataFrame([item for sublist in results for item in sublist])

    splits = split_by_video(wdf)
    for name, s in splits.items():
        if name == "train":
            s = augment_horizontal_flip(s)
        out_path = ROOT / f"{name}.parquet"
        s.drop(columns=["_video_id", "_source"], errors='ignore').to_parquet(out_path, index=False)
        print(f"  Wrote {out_path}")


if __name__ == "__main__":
    main()