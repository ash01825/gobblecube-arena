import torch
import numpy as np
from pathlib import Path
from catboost import CatBoostClassifier, CatBoostRegressor

FW, FH = 1920.0, 1080.0
HORIZON_KEYS = ["bbox_500ms", "bbox_1000ms", "bbox_1500ms", "bbox_2000ms"]

_CB_INTENT = None
_CB_TRAJ = None
_GRU_MODELS = []
_STATS = None
_H_WEIGHTS = None

class PureCumSumGRU(torch.nn.Module):
    def __init__(self, input_size=15, hidden_size=128, dropout=0.20):
        super().__init__()
        self.gru = torch.nn.GRU(input_size, hidden_size, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout)
        self.traj_head = torch.nn.Sequential(
            torch.nn.Linear(hidden_size * 2, 64),
            torch.nn.LayerNorm(64),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(64, 16)
        )

    def forward(self, x, last_vel_px):
        out, _ = self.gru(x)
        last_hidden = out[:, -1, :]

        dv = self.traj_head(last_hidden).view(-1, 4, 4) * 0.1

        v1 = last_vel_px + dv[:, 0]
        v2 = v1 + dv[:, 1]
        v3 = v2 + dv[:, 2]
        v4 = v3 + dv[:, 3]

        p1 = v1 * 8.0
        p2 = p1 + (v2 * 7.0)
        p3 = p2 + (v3 * 8.0)
        p4 = p3 + (v4 * 7.0)

        return torch.stack([p1, p2, p3, p4], dim=1).view(-1, 16)

def _load_resources():
    global _CB_INTENT, _CB_TRAJ, _GRU_MODELS, _STATS, _H_WEIGHTS
    if _CB_INTENT is None:
        weights_dir = Path(__file__).parent / "weights"
        
        _H_WEIGHTS = []
        with open(weights_dir / "hyperparameters.txt", "r") as f:
            for line in f:
                if line.strip():
                    _H_WEIGHTS.append(float(line.strip().split(":")[1]))
                    
        seeds = [42, 123, 456]
        for seed in seeds:
            path = weights_dir / f"gru_seed_{seed}.pth"
            payload = torch.load(path, map_location="cpu", weights_only=False)
            if _STATS is None:
                _STATS = payload['stats']
            model = PureCumSumGRU(input_size=15)
            model.load_state_dict(payload['model_state_dict'])
            model.eval()
            _GRU_MODELS.append(model)
            
        _CB_INTENT = CatBoostClassifier()
        _CB_INTENT.load_model(str(weights_dir / "cb_intent_oracle.cbm"))
        
        _CB_TRAJ = CatBoostRegressor()
        _CB_TRAJ.load_model(str(weights_dir / "cb_traj_oracle.cbm"))

def extract_63_features(X_tensor):
    X = X_tensor.cpu().numpy()
    f_mean, f_std, f_last = X.mean(axis=1), X.std(axis=1), X[:, -1, :]
    f_delta = X[:, -1, :] - X[:, 0, :]
    area = X[:, :, 2] * X[:, :, 3]
    area_exp = area[:, -1] - area[:, 0]
    aspect_ratio = X[:, -1, 2] / (X[:, -1, 3] + 1e-6)
    closing_speed = np.abs(X[:, -1, 4]) + np.abs(X[:, -1, 5]) + 1e-6
    pseudo_ttc = np.abs(X[:, -1, 0] - 0.5) / closing_speed
    jerk_x = X[:, -1, 8] - X[:, 0, 8]
    jerk_y = X[:, -1, 9] - X[:, 0, 9]
    ego_accel = X[:, -1, 12] - X[:, 0, 12]
    return np.concatenate([
        f_mean, f_std, f_last, f_delta,
        area_exp[:, None], aspect_ratio[:, None], pseudo_ttc[:, None], closing_speed[:, None],
        jerk_x[:, None], jerk_y[:, None], ego_accel[:, None]
    ], axis=1)

def _prepare_features(req):
    bboxes = np.stack(req["bbox_history"]).astype(np.float32)
    speeds = np.array(req["ego_speed_history"], dtype=np.float32)
    yaws = np.clip(np.array(req["ego_yaw_history"], dtype=np.float32), -5.0, 5.0)

    bboxes = bboxes[np.newaxis, :, :]
    speeds = speeds[np.newaxis, :]
    yaws = yaws[np.newaxis, :]

    cx = (bboxes[:, :, 0] + bboxes[:, :, 2]) / 2.0
    cy = (bboxes[:, :, 1] + bboxes[:, :, 3]) / 2.0
    w = (bboxes[:, :, 2] - bboxes[:, :, 0])
    h = (bboxes[:, :, 3] - bboxes[:, :, 1])

    F_EST = FW * 0.7
    ego_disp_x = yaws * F_EST * (1.0 / 15.0)

    vx_raw = np.diff(cx, axis=1, prepend=cx[:, 0:1])
    vy_raw = np.diff(cy, axis=1, prepend=cy[:, 0:1])
    vx_comp = vx_raw + ego_disp_x
    vy_comp = vy_raw
    ax_comp = np.diff(vx_comp, axis=1, prepend=vx_comp[:, 0:1])
    ay_comp = np.diff(vy_comp, axis=1, prepend=vy_comp[:, 0:1])
    dw = np.diff(w, axis=1, prepend=w[:, 0:1])
    dh = np.diff(h, axis=1, prepend=h[:, 0:1])

    X_cont = np.stack([
        cx / FW, cy / FH, w / FW, h / FH, 
        vx_raw / FW, vy_raw / FH, vx_comp / FW, vy_comp / FH, 
        ax_comp / FW, ay_comp / FH, dw / FW, dh / FH, 
        speeds, yaws
    ], axis=-1)

    X_norm = (X_cont - _STATS['mean']) / _STATS['std']
    
    ego_avail = float(req["ego_available"])
    X_bin = np.repeat(np.array([[[ego_avail]]], dtype=np.float32), 16, axis=1)
    
    X = torch.from_numpy(np.concatenate([X_norm, X_bin], axis=-1)).float()

    last_vx_px = cx[:, 15] - cx[:, 14]
    last_vy_px = cy[:, 15] - cy[:, 14]
    last_vw_px = w[:, 15] - w[:, 14]
    last_vh_px = h[:, 15] - h[:, 14]
    last_vel_px = torch.from_numpy(np.stack([last_vx_px, last_vy_px, last_vw_px, last_vh_px], axis=-1)).float()

    return X, last_vel_px

def predict(request: dict) -> dict:
    _load_resources()
    
    X_tensor, last_vel_px = _prepare_features(request)
    X_63 = extract_63_features(X_tensor)
    
    intent_prob = float(_CB_INTENT.predict_proba(X_63)[0, 1])
    
    tree_traj_preds = _CB_TRAJ.predict(X_63).reshape(1, 4, 4)
    
    gru_preds_list = []
    with torch.no_grad():
        for model in _GRU_MODELS:
            out = model(X_tensor, last_vel_px)
            gru_preds_list.append(out.numpy())
    
    gru_traj_preds = np.mean(gru_preds_list, axis=0).reshape(1, 4, 4)
    
    final_traj = np.zeros((1, 4, 4))
    for horizon in range(4):
        w = _H_WEIGHTS[horizon]
        final_traj[:, horizon, :] = (w * gru_traj_preds[:, horizon, :]) + ((1 - w) * tree_traj_preds[:, horizon, :])
        
    final_traj = final_traj.flatten()
    
    last_box = request["bbox_history"][15]
    l_cx = (last_box[0] + last_box[2]) / 2.0
    l_cy = (last_box[1] + last_box[3]) / 2.0
    l_w = (last_box[2] - last_box[0])
    l_h = (last_box[3] - last_box[1])
    
    out = {"intent": intent_prob}
    for i, key in enumerate(HORIZON_KEYS):
        idx = i * 4
        f_cx = l_cx + final_traj[idx]
        f_cy = l_cy + final_traj[idx + 1]
        f_w = l_w + final_traj[idx + 2]
        f_h = l_h + final_traj[idx + 3]
        
        out[key] = [
            float(f_cx - f_w / 2), float(f_cy - f_h / 2),
            float(f_cx + f_w / 2), float(f_cy + f_h / 2)
        ]
        
    return out