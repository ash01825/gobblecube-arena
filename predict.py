import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
from pathlib import Path
from catboost import CatBoostClassifier, CatBoostRegressor

FW, FH = 1920.0, 1080.0
HORIZON_KEYS = ["bbox_500ms", "bbox_1000ms", "bbox_1500ms", "bbox_2000ms"]

_CB_INTENT   = None
_CB_TRAJ     = None
_GRU_WEIGHTS = []
_STATS       = None
_H_WEIGHTS   = None


# ---------------------------------------------------------------------------
# Numpy-only GRU (no PyTorch needed at inference)
# Matches training: input_size=15, hidden_size=128, num_layers=2, bidirectional
# ---------------------------------------------------------------------------

def _sigmoid(x):
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))

def _gelu(x):
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x**3)))

def _layer_norm(x, w, b, eps=1e-5):
    mean = x.mean(axis=-1, keepdims=True)
    var  = x.var(axis=-1, keepdims=True)
    return w * (x - mean) / np.sqrt(var + eps) + b

def _gru_cell(x_t, h, W_ih, W_hh, b_ih, b_hh):
    # W_hh is (3*H, H) in PyTorch — hidden_size is dim 1
    H = W_hh.shape[1]
    gates_x = x_t @ W_ih.T + b_ih   # (batch, 3*H)
    gates_h = h   @ W_hh.T + b_hh   # (batch, 3*H)
    r = _sigmoid(gates_x[:, :H]    + gates_h[:, :H])
    z = _sigmoid(gates_x[:, H:2*H] + gates_h[:, H:2*H])
    n =   np.tanh(gates_x[:, 2*H:] + r * gates_h[:, 2*H:])
    return (1.0 - z) * n + z * h

def _bigru_layer(x, W_ih_f, W_hh_f, b_ih_f, b_hh_f,
                    W_ih_b, W_hh_b, b_ih_b, b_hh_b):
    B, T, _ = x.shape
    H = W_hh_f.shape[1]
    h_f = np.zeros((B, H), dtype=np.float32)
    h_b = np.zeros((B, H), dtype=np.float32)
    fwd, bwd = [], []
    for t in range(T):
        h_f = _gru_cell(x[:, t, :],     h_f, W_ih_f, W_hh_f, b_ih_f, b_hh_f)
        h_b = _gru_cell(x[:, T-1-t, :], h_b, W_ih_b, W_hh_b, b_ih_b, b_hh_b)
        fwd.append(h_f)
        bwd.append(h_b)
    return np.concatenate([np.stack(fwd, axis=1), np.stack(bwd[::-1], axis=1)], axis=-1)

def _gru_forward(x, w):
    out0 = _bigru_layer(
        x,
        w["gru.weight_ih_l0"], w["gru.weight_hh_l0"],
        w["gru.bias_ih_l0"],   w["gru.bias_hh_l0"],
        w["gru.weight_ih_l0_reverse"], w["gru.weight_hh_l0_reverse"],
        w["gru.bias_ih_l0_reverse"],   w["gru.bias_hh_l0_reverse"],
    )
    out1 = _bigru_layer(
        out0,
        w["gru.weight_ih_l1"], w["gru.weight_hh_l1"],
        w["gru.bias_ih_l1"],   w["gru.bias_hh_l1"],
        w["gru.weight_ih_l1_reverse"], w["gru.weight_hh_l1_reverse"],
        w["gru.bias_ih_l1_reverse"],   w["gru.bias_hh_l1_reverse"],
    )
    return out1[:, -1, :]   # (batch, 2*H)

def _traj_head_forward(h, w):
    # Linear(256→64) -> LayerNorm -> GELU -> Linear(64→16)
    x = h @ w["traj_head.0.weight"].T + w["traj_head.0.bias"]
    x = _layer_norm(x, w["traj_head.1.weight"], w["traj_head.1.bias"])
    x = _gelu(x)
    x = x @ w["traj_head.4.weight"].T + w["traj_head.4.bias"]
    return x

def _gru_predict(x_np, last_vel_px_np, w):
    h  = _gru_forward(x_np, w)
    dv = _traj_head_forward(h, w).reshape(-1, 4, 4) * 0.1
    v1 = last_vel_px_np + dv[:, 0]
    v2 = v1 + dv[:, 1]
    v3 = v2 + dv[:, 2]
    v4 = v3 + dv[:, 3]
    p1 = v1 * 8.0
    p2 = p1 + v2 * 7.0
    p3 = p2 + v3 * 8.0
    p4 = p3 + v4 * 7.0
    return np.stack([p1, p2, p3, p4], axis=1).reshape(-1, 16)


# ---------------------------------------------------------------------------
# Resource loading
# ---------------------------------------------------------------------------

def _load_resources():
    global _CB_INTENT, _CB_TRAJ, _GRU_WEIGHTS, _STATS, _H_WEIGHTS
    if _CB_INTENT is not None:
        return

    weights_dir = Path(__file__).parent / "weights"

    _H_WEIGHTS = []
    with open(weights_dir / "hyperparameters.txt") as f:
        for line in f:
            if line.strip():
                _H_WEIGHTS.append(float(line.strip().split(":")[1]))

    seeds = [42, 123, 456]
    for seed in seeds:
        data = np.load(weights_dir / f"gru_seed_{seed}.npz")
        w = {k: data[k] for k in data.files if k not in ("stats_mean", "stats_std")}
        if _STATS is None:
            _STATS = {"mean": data["stats_mean"], "std": data["stats_std"]}
        _GRU_WEIGHTS.append(w)

    _CB_INTENT = CatBoostClassifier()
    _CB_INTENT.load_model(str(weights_dir / "cb_intent_oracle.cbm"))

    _CB_TRAJ = CatBoostRegressor()
    _CB_TRAJ.load_model(str(weights_dir / "cb_traj_oracle.cbm"))


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def extract_63_features(X):
    f_mean  = X.mean(axis=1)
    f_std   = X.std(axis=1)
    f_last  = X[:, -1, :]
    f_delta = X[:, -1, :] - X[:, 0, :]
    area    = X[:, :, 2] * X[:, :, 3]
    area_exp     = (area[:, -1] - area[:, 0])[:, None]
    aspect_ratio = (X[:, -1, 2] / (X[:, -1, 3] + 1e-6))[:, None]
    closing_speed = (np.abs(X[:, -1, 4]) + np.abs(X[:, -1, 5]) + 1e-6)[:, None]
    pseudo_ttc   = (np.abs(X[:, -1, 0] - 0.5) / closing_speed.squeeze())[:, None]
    jerk_x   = (X[:, -1, 8]  - X[:, 0, 8])[:, None]
    jerk_y   = (X[:, -1, 9]  - X[:, 0, 9])[:, None]
    ego_accel = (X[:, -1, 12] - X[:, 0, 12])[:, None]
    return np.concatenate([
        f_mean, f_std, f_last, f_delta,
        area_exp, aspect_ratio, pseudo_ttc, closing_speed,
        jerk_x, jerk_y, ego_accel,
    ], axis=1)

def _prepare_features(req):
    bboxes = np.stack(req["bbox_history"]).astype(np.float32)[np.newaxis]
    speeds = np.array(req["ego_speed_history"], dtype=np.float32)[np.newaxis]
    yaws   = np.clip(np.array(req["ego_yaw_history"], dtype=np.float32), -5.0, 5.0)[np.newaxis]

    cx = (bboxes[:, :, 0] + bboxes[:, :, 2]) / 2.0
    cy = (bboxes[:, :, 1] + bboxes[:, :, 3]) / 2.0
    w  =  bboxes[:, :, 2] - bboxes[:, :, 0]
    h  =  bboxes[:, :, 3] - bboxes[:, :, 1]

    ego_disp_x = yaws * (FW * 0.7) / 15.0
    vx_raw  = np.diff(cx, axis=1, prepend=cx[:, 0:1])
    vy_raw  = np.diff(cy, axis=1, prepend=cy[:, 0:1])
    vx_comp = vx_raw + ego_disp_x
    vy_comp = vy_raw
    ax_comp = np.diff(vx_comp, axis=1, prepend=vx_comp[:, 0:1])
    ay_comp = np.diff(vy_comp, axis=1, prepend=vy_comp[:, 0:1])
    dw = np.diff(w, axis=1, prepend=w[:, 0:1])
    dh = np.diff(h, axis=1, prepend=h[:, 0:1])

    X_cont = np.stack([
        cx/FW, cy/FH, w/FW, h/FH,
        vx_raw/FW, vy_raw/FH, vx_comp/FW, vy_comp/FH,
        ax_comp/FW, ay_comp/FH, dw/FW, dh/FH,
        speeds, yaws,
    ], axis=-1)

    X_norm = (X_cont - _STATS["mean"]) / _STATS["std"]
    X_bin  = np.full((1, 16, 1), float(req["ego_available"]), dtype=np.float32)
    X      = np.concatenate([X_norm, X_bin], axis=-1).astype(np.float32)

    last_vel_px = np.array([[
        cx[0, 15] - cx[0, 14],
        cy[0, 15] - cy[0, 14],
        w[0, 15]  - w[0, 14],
        h[0, 15]  - h[0, 14],
    ]], dtype=np.float32)

    return X, last_vel_px


# ---------------------------------------------------------------------------
# Public predict function
# ---------------------------------------------------------------------------

def predict(request: dict) -> dict:
    _load_resources()

    X, last_vel_px = _prepare_features(request)
    X_63 = extract_63_features(X)

    intent_prob     = float(_CB_INTENT.predict_proba(X_63)[0, 1])
    tree_traj_preds = _CB_TRAJ.predict(X_63).reshape(1, 4, 4)

    gru_preds_list  = [_gru_predict(X, last_vel_px, w) for w in _GRU_WEIGHTS]
    gru_traj_preds  = np.mean(gru_preds_list, axis=0).reshape(1, 4, 4)

    final_traj = np.zeros((1, 4, 4), dtype=np.float32)
    for horizon in range(4):
        wt = _H_WEIGHTS[horizon]
        final_traj[:, horizon, :] = (
            wt * gru_traj_preds[:, horizon, :] +
            (1.0 - wt) * tree_traj_preds[:, horizon, :]
        )
    final_traj = final_traj.flatten()

    last_box = request["bbox_history"][15]
    l_cx = (last_box[0] + last_box[2]) / 2.0
    l_cy = (last_box[1] + last_box[3]) / 2.0
    l_w  =  last_box[2] - last_box[0]
    l_h  =  last_box[3] - last_box[1]

    out = {"intent": intent_prob}
    for i, key in enumerate(HORIZON_KEYS):
        idx  = i * 4
        f_cx = l_cx + final_traj[idx]
        f_cy = l_cy + final_traj[idx + 1]
        f_w  = l_w  + final_traj[idx + 2]
        f_h  = l_h  + final_traj[idx + 3]
        out[key] = [
            float(f_cx - f_w / 2), float(f_cy - f_h / 2),
            float(f_cx + f_w / 2), float(f_cy + f_h / 2),
        ]
    return out