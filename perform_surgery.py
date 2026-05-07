import pandas as pd
import numpy as np


def perform_perfect_surgery():
    print("Loading the poisoned dataset (train.parquet)...")
    df = pd.read_parquet("data/train.parquet")

    n = len(df)
    half = n // 2

    print(f"Total rows: {n:,}. Isolating the {half:,} pristine rows...")

    # 1. Isolate the pristine, untouched data (the first half)
    df_pristine = df.iloc[:half].copy()

    # 2. Re-create the flipped half from scratch using the pristine data
    print("Generating mathematically perfect flipped data...")
    df_flipped = df_pristine.copy()

    # A. Flip History Boxes (using dynamic frame_w, NOT hardcoded 1920)
    df_flipped["bbox_history"] = [
        [[row["frame_w"] - b[2], b[1], row["frame_w"] - b[0], b[3]] for b in hist]
        for hist, row in zip(df_flipped["bbox_history"], df_flipped.to_dict('records'))
    ]

    # B. Fix the Physics (Invert Ego-Yaw)
    df_flipped["ego_yaw_history"] = [
        [-y for y in yaw_hist]
        for yaw_hist in df_flipped["ego_yaw_history"]
    ]

    # C. Flip Future Targets (using dynamic frame_w, NOT hardcoded 1920)
    horizons = ["bbox_500ms", "bbox_1000ms", "bbox_1500ms", "bbox_2000ms"]
    for h in horizons:
        if h in df_flipped.columns:
            df_flipped[h] = [
                [row["frame_w"] - b[2], b[1], row["frame_w"] - b[0], b[3]]
                if isinstance(b, (list, np.ndarray)) and len(b) == 4 else b
                for b, row in zip(df_flipped[h], df_flipped.to_dict('records'))
            ]

    # 3. Stitch and Save
    print("Stitching the dataset back together...")
    df_fixed = pd.concat([df_pristine, df_flipped], ignore_index=True)

    save_path = "data/train_fixed.parquet"
    df_fixed.to_parquet(save_path, index=False)

    print("==================================================")
    print(f"✅ Surgery Complete! Geometrically sound data saved to: {save_path}")
    print("==================================================")


if __name__ == "__main__":
    perform_perfect_surgery()