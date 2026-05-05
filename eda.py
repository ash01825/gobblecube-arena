import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def run_eda(parquet_path):
    print(f"Loading data from {parquet_path}...")
    df = pd.read_parquet(parquet_path)

    print("Extracting 2.0s Horizon Targets...")
    # Target boxes: (N, 4)
    future_boxes = np.array(df["bbox_2000ms"].tolist())
    f_cx = (future_boxes[:, 0] + future_boxes[:, 2]) / 2.0

    # SAFE EXTRACTION: Grab the last frame's box directly from the list of lists
    last_boxes = np.array([hist[-1] for hist in df["bbox_history"]])
    last_cx = (last_boxes[:, 0] + last_boxes[:, 2]) / 2.0

    # Calculate the raw X displacement the model has to predict
    x_displacement = f_cx - last_cx

    plt.figure(figsize=(15, 5))

    # Plot 1: The Displacement Distribution
    plt.subplot(1, 3, 1)
    sns.histplot(x_displacement, bins=100, kde=False)
    plt.title("2.0s Target X-Displacement")
    plt.xlabel("Pixels Moved")
    plt.ylabel("Count")

    # 2. Ego Motion (Yaw) Distribution
    print("Extracting Ego Yaw...")
    # SAFE EXTRACTION: Flatten list of lists manually
    yaw_lists = df["ego_yaw_history"].tolist()
    flat_yaws = np.array([y for sublist in yaw_lists for y in sublist])

    plt.subplot(1, 3, 2)
    sns.histplot(flat_yaws, bins=100, color='orange')
    plt.title("Ego Yaw (Camera Turn) Distribution")
    plt.xlabel("Yaw Rate (rad/s)")
    plt.xlim(-1, 1)  # Zoom in on the meat of the data

    # 3. Intent Class Imbalance
    print("Extracting Intent Distribution...")
    intent_counts = df["will_cross_2s"].value_counts(normalize=True) * 100

    plt.subplot(1, 3, 3)
    sns.barplot(x=intent_counts.index, y=intent_counts.values, palette="viridis")
    plt.title("Intent Class Imbalance")
    plt.xlabel("Will Cross in 2s")
    plt.ylabel("Percentage (%)")

    plt.tight_layout()
    plt.savefig("crossing_eda_results.png", dpi=300)
    print("Saved 'crossing_eda_results.png' to your directory.")


if __name__ == "__main__":
    run_eda("data/train.parquet")