import torch
import numpy as np
from pathlib import Path
from model import CrossingModel

# Must match your OptimizedCrossingDataset constants
FW, FH = 1920.0, 1080.0
HORIZON_KEYS = ["bbox_500ms", "bbox_1000ms", "bbox_1500ms", "bbox_2000ms"]

_MODEL = None
_STATS = None


def _load_resources():
    global _MODEL, _STATS
    if _MODEL is None:
        model_path = Path(__file__).parent / "model_weights.pth"
        payload = torch.load(model_path, map_location="cpu", weights_only=False)
        _STATS = payload['normalization_stats']
        # Ensure hidden_size matches your CrossingModel (256)
        _MODEL = CrossingModel(input_size=15, hidden_size=256, num_layers=2)
        _MODEL.load_state_dict(payload['model_state_dict'])
        _MODEL.eval()


def _prepare_features(req):
    # Mirroring dataset.py's math exactly
    bboxes = np.stack(req["bbox_history"]).astype(np.float32)
    speeds = np.array(req["ego_speed_history"], dtype=np.float32)
    yaws = np.array(req["ego_yaw_history"], dtype=np.float32)

    cx = (bboxes[:, 0] + bboxes[:, 2]) / 2.0 / FW
    cy = (bboxes[:, 1] + bboxes[:, 3]) / 2.0 / FH
    w = (bboxes[:, 2] - bboxes[:, 0]) / FW
    h = (bboxes[:, 3] - bboxes[:, 1]) / FH

    vx = np.diff(cx, prepend=cx[0:1])
    vy = np.diff(cy, prepend=cy[0:1])
    ax = np.diff(vx, prepend=vx[0:1])
    ay = np.diff(vy, prepend=vy[0:1])

    yaws = np.clip(yaws, -5.0, 5.0)
    X_cont = np.stack([cx, cy, w, h, vx, vy, ax, ay, speeds, yaws], axis=-1)

    # Use the frozen stats from the training set
    X_cont = (X_cont - _STATS['mean'].squeeze()) / _STATS['std'].squeeze()

    # Ego-Trust fix
    if not req["ego_available"]:
        X_cont[:, 8:] = 0.0

    ego_on = 1.0 if req["ego_available"] else 0.0
    is_day = 1.0 if req.get("time_of_day") == "daytime" else 0.0
    is_night = 1.0 if req.get("time_of_day") == "nighttime" else 0.0
    is_rain = 1.0 if req.get("weather") == "rain" else 0.0
    is_snow = 1.0 if req.get("weather") == "snow" else 0.0

    X_bin = np.tile([ego_on, is_day, is_night, is_rain, is_snow], (16, 1))
    X_final = np.concatenate([X_cont, X_bin], axis=-1)
    return torch.from_numpy(X_final).unsqueeze(0).float()


def predict(request: dict) -> dict:
    _load_resources()

    with torch.no_grad():
        X = _prepare_features(request)
        intent_logit, traj_preds_raw = _MODEL(X)

        # 1. INTENT: Sigmoid is mandatory for BCE
        intent_prob = torch.sigmoid(intent_logit).item()

        # 2. TRAJECTORY: Re-scaling the residuals
        # Multiply by traj_std to get back to PIXELS
        offsets = traj_preds_raw.squeeze(0).numpy() * _STATS['traj_std']

        # Base Bbox (The 16th frame) - The anchor for our offsets
        last_box = request["bbox_history"][15]
        l_cx = (last_box[0] + last_box[2]) / 2.0
        l_cy = (last_box[1] + last_box[3]) / 2.0
        l_w = (last_box[2] - last_box[0])
        l_h = (last_box[3] - last_box[1])

        out = {"intent": intent_prob}
        for i, key in enumerate(HORIZON_KEYS):
            idx = i * 4
            # Reconstruction: BASE + OFFSET
            f_cx = l_cx + offsets[idx]
            f_cy = l_cy + offsets[idx + 1]
            f_w = l_w + offsets[idx + 2]
            f_h = l_h + offsets[idx + 3]

            # Grader requires [x1, y1, x2, y2]
            out[key] = [
                float(f_cx - f_w / 2), float(f_cy - f_h / 2),
                float(f_cx + f_w / 2), float(f_cy + f_h / 2)
            ]

    return out