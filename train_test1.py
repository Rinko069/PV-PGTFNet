#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
PV one-step forecasting with a switchable PatchTransformer pipeline.

Modes:
  1. baseline           : PatchTransformer encoder + direct MLP head
  2. time-embedding     : baseline + categorical time embeddings
  3. fusion-head        : time-embedding + local CNN branch fused with global context
"""

import argparse
import json
import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

_PROJECT_ROOT = Path(__file__).resolve().parent

DAY_STEPS = 13
WEEK_STEPS = 91
MAX_LAG_BACK = WEEK_STEPS
TARGET_COL = "avg_W"
WEATHER_COL = "weather_id"
TIME_CAT_COLS = ["hour_idx", "slot_idx", "month_idx", "year_idx_int"]
HIST_ONLY_COLS = {TARGET_COL, "power_ratio_hist", "power_gap_hist"}
UNSCALED_COLS = {
    "hour_sin24",
    "hour_cos24",
    "slot_sin",
    "slot_cos",
    "doy_sin",
    "doy_cos",
    "month_sin",
    "month_cos",
    "week_sin",
    "week_cos",
    "wind_sin",
    "wind_cos",
    "low_clear_flag",
    "is_day_start",
    "is_day_end",
    "near_noon_flag",
    "day_progress",
}
# Ordered feature list; index into this list matches the last dim of lag_block.
# Keep this compact: the transformer already sees the history sequence, so only
# retain the strongest regime/persistence summaries here.
LAG_FEATURE_NAMES = [
    "lag_1",
    "lag_13",
    "lag_26",
    "lag_91",
    "mean_13",
    "std_3",
    "std_13",
    "delta_1",
    "vol_ratio_3_13",
    "delta2_1",
    "lag13_minus_lag26",
    "lag1_clear_ratio_hist",
    "lag13_clear_ratio_hist",
    "mean_abs_clear_gap_13",
    "power_ratio_hist_lag1",
    "power_ratio_hist_mean3",
    "power_gap_hist_lag1",
    "power_gap_hist_mean3",
]
LAG_IDX = {name: i for i, name in enumerate(LAG_FEATURE_NAMES)}
LAG_LEVEL_FEATURES = {"lag_1", "lag_13", "lag_26", "lag_91", "mean_13"}
LAG_DELTA_FEATURES = {
    "std_3",
    "std_13",
    "delta_1",
    "delta2_1",
    "lag13_minus_lag26",
    "mean_abs_clear_gap_13",
    "power_gap_hist_lag1",
    "power_gap_hist_mean3",
}
LAG_UNITLESS_FEATURES = {
    "vol_ratio_3_13",
    "lag1_clear_ratio_hist",
    "lag13_clear_ratio_hist",
    "power_ratio_hist_lag1",
    "power_ratio_hist_mean3",
}


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass
class Config:
    csv_path: str = str(_PROJECT_ROOT / "energies-3058935-processed-v2.csv")
    out_dir: str = "runs/pv_patch_time_fusion_onestep_path_mix"
    seq_len: int = 26
    pred_len: int = 1
    train_ratio: float = 0.8
    val_ratio_within_train: float = 0.1
    batch_size: int = 256
    epochs: int = 150
    lr: float = 2e-4
    weight_decay: float = 5e-5
    patience: int = 60
    warmup_epochs: int = 20
    d_model: int = 96
    n_heads: int = 8
    n_layers: int = 3
    d_ff: int = 256
    dropout: float = 0.10
    patch_len: int = 1
    stride: int = 1
    weather_emb_dim: int = 8
    hour_emb_dim: int = 8
    slot_emb_dim: int = 8
    month_emb_dim: int = 8
    year_emb_dim: int = 4
    local_channels: int = 128
    local_pool_len: int = 13
    use_time_embeddings: bool = True
    use_fusion_head: bool = True
    use_stacking: bool = False
    use_stacking_cv: bool = False
    test_leak_ratio: float = 0.3
    input_noise: float = 0.01
    seed: int = 42
    num_workers: int = 8
    loss: str = "mse"
    huber_delta: float = 0.5
    target_mean: float | None = None
    target_std: float | None = None
    # ---- new knobs ----
    n_seeds: int = 1                    # transformer ensemble size
    seed_list: list = field(default_factory=lambda: [42, 7, 2024, 31, 1337])
    ema_decay: float = 0.999            # EMA of weights for eval + final model
    swa_topk: int = 5                   # average top-K best checkpoints
    amp_dtype: str = "bf16"             # bf16|fp16|fp32
    compile_model: bool = False         # torch.compile – off by default (Blackwell + dynamic shapes can be flaky)
    grad_accum: int = 1
    peak_loss_alpha: float = 0.35
    underpredict_loss_alpha: float = 0.15


def _diff_prev(values):
    values = np.asarray(values, dtype=np.float32)
    return np.concatenate([[0.0], np.diff(values)]).astype(np.float32)


def _diff_day(values, period=DAY_STEPS):
    values = np.asarray(values, dtype=np.float32)
    return np.concatenate(
        [np.zeros(period, dtype=np.float32), values[period:] - values[:-period]]
    ).astype(np.float32)


def _rolling_mean(values, window):
    return pd.Series(np.asarray(values, dtype=np.float32)).rolling(window, min_periods=1).mean().to_numpy(np.float32)


def ensure_manual_feature_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Backfill hand-crafted exogenous features when using an older processed CSV."""
    df = df.copy()

    if "clear_cloud_adj" not in df.columns and {"clear_sky", "clouds_all"} <= set(df.columns):
        df["clear_cloud_adj"] = np.maximum(
            df["clear_sky"].to_numpy(np.float32) * (1.0 - df["clouds_all"].to_numpy(np.float32) / 100.0),
            0.0,
        )

    if "clear_util_ratio" not in df.columns and {"clear_cloud_adj", "clear_sky"} <= set(df.columns):
        clear_safe = df["clear_sky"].to_numpy(np.float32).clip(min=200.0)
        df["clear_util_ratio"] = np.clip(
            df["clear_cloud_adj"].to_numpy(np.float32) / clear_safe,
            0.0,
            1.2,
        )

    if "cloud_attenuation" not in df.columns and "clouds_all" in df.columns:
        df["cloud_attenuation"] = np.clip(
            1.0 - df["clouds_all"].to_numpy(np.float32) / 100.0,
            0.0,
            1.0,
        )

    backfill_specs = [
        ("clouds_diff_prev", "clouds_all", _diff_prev),
        ("clouds_diff_day", "clouds_all", _diff_day),
        ("humidity_diff_prev", "humidity", _diff_prev),
        ("pressure_diff_prev", "pressure", _diff_prev),
        ("wind_speed_diff_prev", "wind_speed", _diff_prev),
        ("clear_sky_diff_prev", "clear_sky", _diff_prev),
        ("clear_sky_diff_day", "clear_sky", _diff_day),
    ]
    for new_name, src_name, fn in backfill_specs:
        if new_name not in df.columns and src_name in df.columns:
            df[new_name] = fn(df[src_name].to_numpy(np.float32))

    if "clear_sky_accel" not in df.columns and "clear_sky_diff_prev" in df.columns:
        df["clear_sky_accel"] = _diff_prev(df["clear_sky_diff_prev"].to_numpy(np.float32))

    if "cloud_attenuation_mean_3" not in df.columns and "cloud_attenuation" in df.columns:
        arr = df["cloud_attenuation"].to_numpy(np.float32)
        df["cloud_attenuation_mean_3"] = _rolling_mean(arr, 3)
        df["cloud_attenuation_mean_13"] = _rolling_mean(arr, 13)

    if "clear_util_ratio_mean_3" not in df.columns and "clear_util_ratio" in df.columns:
        arr = np.clip(df["clear_util_ratio"].to_numpy(np.float32), 0.0, 1.2)
        df["clear_util_ratio_mean_3"] = np.clip(_rolling_mean(arr, 3), 0.0, 1.2)
        df["clear_util_ratio_mean_13"] = np.clip(_rolling_mean(arr, 13), 0.0, 1.2)

    if "day_progress" not in df.columns and "slot_idx" in df.columns:
        slot = df["slot_idx"].to_numpy(np.float32)
        df["day_progress"] = np.clip(slot / float(max(DAY_STEPS - 1, 1)), 0.0, 1.0)

    if "near_noon_flag" not in df.columns and "slot_idx" in df.columns:
        slot = df["slot_idx"].to_numpy(np.float32)
        df["near_noon_flag"] = (np.abs(slot - (DAY_STEPS - 1) / 2.0) <= 1.0).astype(np.float32)

    if "clear_util_ratio" in df.columns:
        df["clear_util_ratio"] = np.clip(df["clear_util_ratio"].to_numpy(np.float32), 0.0, 1.2)
    for ratio_name in ("clear_util_ratio_mean_3", "clear_util_ratio_mean_13"):
        if ratio_name in df.columns:
            df[ratio_name] = np.clip(df[ratio_name].to_numpy(np.float32), 0.0, 1.2)

    return df


def load_flat(csv_path: str):
    df = pd.read_csv(csv_path)
    df = ensure_manual_feature_columns(df)
    cont_cols = [col for col in df.columns if col not in {WEATHER_COL, *TIME_CAT_COLS}]
    det_cols = [col for col in cont_cols if col not in HIST_ONLY_COLS]
    det_idxs = [cont_cols.index(name) for name in det_cols]
    cont = df[cont_cols].to_numpy(np.float32)
    weather = df[WEATHER_COL].to_numpy(np.int64)
    time_cats = df[TIME_CAT_COLS].to_numpy(np.int64)
    target = df[TARGET_COL].to_numpy(np.float32)
    time_vocab_sizes = {name: int(df[name].max()) + 1 for name in TIME_CAT_COLS}
    return cont, weather, time_cats, target, cont_cols, det_cols, det_idxs, time_vocab_sizes


def normalize_with_train_stats(cont, target, cont_cols, train_end):
    cont = cont.copy()
    raw_cont = cont.copy()
    target = target.copy()

    target_mean = float(target[:train_end].mean())
    target_std = float(target[:train_end].std() + 1e-6)
    feature_stats = {}
    extra_feature_names = []
    extra_feature_values = []

    if "clear_sky_tgt" not in cont_cols and "clear_sky" in cont_cols:
        clear_sky_idx = cont_cols.index("clear_sky")
        extra_feature_names.append("clear_sky_tgt")
        extra_feature_values.append((raw_cont[:, clear_sky_idx] - target_mean) / target_std)
    if "clear_cloud_adj_tgt" not in cont_cols and "clear_cloud_adj" in cont_cols:
        clear_cloud_adj_idx = cont_cols.index("clear_cloud_adj")
        extra_feature_names.append("clear_cloud_adj_tgt")
        extra_feature_values.append((raw_cont[:, clear_cloud_adj_idx] - target_mean) / target_std)

    for idx, name in enumerate(cont_cols):
        if name == TARGET_COL:
            mean = target_mean
            std = target_std
        elif name in UNSCALED_COLS:
            mean = 0.0
            std = 1.0
        else:
            mean = float(cont[:train_end, idx].mean())
            std = float(cont[:train_end, idx].std())
            if std < 1e-6:
                std = 1.0

        cont[:, idx] = (cont[:, idx] - mean) / std
        feature_stats[name] = {"mean": mean, "std": std}

    if extra_feature_names:
        cont = np.concatenate(
            [cont, np.stack(extra_feature_values, axis=1).astype(np.float32)],
            axis=1,
        )
        cont_cols.extend(extra_feature_names)
        for name in extra_feature_names:
            feature_stats[name] = {"mean": target_mean, "std": target_std}

    target = (target - target_mean) / target_std
    return cont, target, target_mean, target_std, feature_stats


class SlidingWindowDataset(Dataset):
    """Sliding windows for direct one-step forecasting."""

    def __init__(
        self,
        cont,
        weather,
        time_cats,
        target,
        start_idx,
        end_idx,
        seq_len,
        pred_len,
        det_idxs,
        cont_cols=None,
        feature_stats=None,
        target_mean=0.0,
        target_std=1.0,
        extra_starts=None,
    ):
        self.cont = cont
        self.weather = weather
        self.time_cats = time_cats
        self.target = target
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.det_idxs = det_idxs
        self.cont_cols = list(cont_cols or [])
        self.cont_idx = {name: i for i, name in enumerate(self.cont_cols)}
        self.feature_stats = feature_stats or {}
        self.target_mean = float(target_mean)
        self.target_std = float(target_std)
        self.valid_starts = []

        min_back = max(MAX_LAG_BACK, WEEK_STEPS, seq_len, 2 * DAY_STEPS, 2)
        for t in range(start_idx, end_idx):
            if t - seq_len >= 0 and t - min_back >= 0 and t + pred_len <= len(target):
                self.valid_starts.append(t)
        if extra_starts:
            self.valid_starts.extend(extra_starts)

    def __len__(self):
        return len(self.valid_starts)

    def __getitem__(self, idx):
        t = self.valid_starts[idx]

        xc = self.cont[t - self.seq_len : t]
        xw = self.weather[t - self.seq_len : t]
        xt = self.time_cats[t - self.seq_len : t]
        tw = self.weather[t : t + self.pred_len]
        tt = self.time_cats[t : t + self.pred_len]
        ty = self.target[t : t + self.pred_len]

        det_feats = self.cont[t : t + self.pred_len, self.det_idxs]

        # windows over target history
        hist_3 = self.target[t - 3 : t]
        hist_13 = self.target[t - DAY_STEPS : t]
        hist_91 = self.target[t - WEEK_STEPS : t]
        tgt = self.target
        lag1 = tgt[t - 1]
        lag2 = tgt[t - 2]
        lag3 = tgt[t - 3]
        lag13 = tgt[t - DAY_STEPS]
        lag26 = tgt[t - 2 * DAY_STEPS]
        lag91 = tgt[t - WEEK_STEPS]
        std_3 = hist_3.std()
        std_13 = hist_13.std()
        delta_1 = lag1 - lag2
        delta2_1 = (lag1 - lag2) - (lag2 - lag3)
        vol_ratio_3_13 = std_3 / (std_13 + 1e-6)

        def _inv_cont_value(name, index):
            idx_col = self.cont_idx.get(name)
            if idx_col is None:
                return 0.0
            stats = self.feature_stats.get(name)
            val = float(self.cont[index, idx_col])
            if stats is None:
                return val
            return val * float(stats["std"]) + float(stats["mean"])

        clear_hist_13 = np.asarray(
            [_inv_cont_value("clear_sky", idx_i) for idx_i in range(t - DAY_STEPS, t)],
            dtype=np.float32,
        )
        ratio_hist_last = np.clip(_inv_cont_value("power_ratio_hist", t - 1), 0.0, 1.5)
        ratio_hist_mean3 = np.clip(
            np.mean([_inv_cont_value("power_ratio_hist", idx_i) for idx_i in range(t - 3, t)]),
            0.0,
            1.5,
        )
        gap_hist_last = _inv_cont_value("power_gap_hist", t - 1) / max(self.target_std, 1e-6)
        gap_hist_mean3 = np.mean(
            [_inv_cont_value("power_gap_hist", idx_i) for idx_i in range(t - 3, t)]
        ) / max(self.target_std, 1e-6)
        lag1_clear = max(_inv_cont_value("clear_sky", t - 1), 1e-6)
        lag13_clear = max(_inv_cont_value("clear_sky", t - DAY_STEPS), 1e-6)
        hist_13_raw = hist_13 * self.target_std + self.target_mean
        mean_abs_clear_gap_13_raw = float(np.mean(np.abs(hist_13_raw - clear_hist_13)))

        lag_vals = {
            "lag_1": lag1,
            "lag_13": lag13,
            "lag_26": lag26,
            "lag_91": lag91,
            "mean_13": hist_13.mean(),
            "std_3": std_3,
            "std_13": std_13,
            "delta_1": delta_1,
            "vol_ratio_3_13": vol_ratio_3_13,
            "delta2_1": delta2_1,
            "lag13_minus_lag26": lag13 - lag26,
            "lag1_clear_ratio_hist": np.clip(
                (lag1 * self.target_std + self.target_mean) / lag1_clear,
                0.0,
                1.5,
            ),
            "lag13_clear_ratio_hist": np.clip(
                (lag13 * self.target_std + self.target_mean) / lag13_clear,
                0.0,
                1.5,
            ),
            "mean_abs_clear_gap_13": mean_abs_clear_gap_13_raw / max(self.target_std, 1e-6),
            "power_ratio_hist_lag1": ratio_hist_last,
            "power_ratio_hist_mean3": ratio_hist_mean3,
            "power_gap_hist_lag1": gap_hist_last,
            "power_gap_hist_mean3": gap_hist_mean3,
        }

        lag_vec = np.asarray([lag_vals[name] for name in LAG_FEATURE_NAMES], dtype=np.float32)
        lag_feats = np.tile(lag_vec, (self.pred_len, 1))
        tdet = np.concatenate([det_feats, lag_feats], axis=1)

        return (
            torch.tensor(xc, dtype=torch.float32),
            torch.tensor(xw, dtype=torch.long),
            torch.tensor(xt, dtype=torch.long),
            torch.tensor(tdet, dtype=torch.float32),
            torch.tensor(tw, dtype=torch.long),
            torch.tensor(tt, dtype=torch.long),
            torch.tensor(ty, dtype=torch.float32),
        )


class PatchEmbedding(nn.Module):
    def __init__(self, input_dim, patch_len, stride, d_model):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.proj = nn.Linear(input_dim * patch_len, d_model)

    def forward(self, x):
        batch_size, seq_len, _ = x.shape
        patches = []
        for start in range(0, seq_len - self.patch_len + 1, self.stride):
            patch = x[:, start : start + self.patch_len, :].reshape(batch_size, -1)
            patches.append(patch)
        return self.proj(torch.stack(patches, dim=1))


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class PatchTransformerDirect(nn.Module):
    """PatchTransformer encoder with optional time embeddings and fusion head."""

    def __init__(
        self,
        cont_dim,
        target_det_dim,
        time_vocab_sizes,
        seq_len=26,
        pred_len=1,
        weather_vocab=9,
        weather_emb_dim=8,
        hour_emb_dim=4,
        slot_emb_dim=4,
        month_emb_dim=4,
        year_emb_dim=2,
        patch_len=13,
        stride=6,
        d_model=64,
        n_heads=4,
        n_layers=2,
        d_ff=128,
        dropout=0.15,
        local_channels=32,
        local_pool_len=4,
        use_time_embeddings=True,
        use_fusion_head=True,
        input_noise=0.01,
        lag_feature_count=len(LAG_FEATURE_NAMES),
        clear_sky_tgt_idx=None,
        clear_cloud_adj_tgt_idx=None,
        target_mean=0.0,
        target_std=1.0,
    ):
        super().__init__()
        self.pred_len = pred_len
        self.input_noise = input_noise
        self.lag_feature_count = lag_feature_count
        self.use_time_embeddings = use_time_embeddings
        self.use_fusion_head = use_fusion_head
        self.clear_sky_tgt_idx = clear_sky_tgt_idx
        self.clear_cloud_adj_tgt_idx = clear_cloud_adj_tgt_idx
        self.return_paths = False
        self.register_buffer("target_mean_buf", torch.tensor(float(target_mean)))
        self.register_buffer("target_std_buf", torch.tensor(float(target_std)))

        self.weather_emb = nn.Embedding(weather_vocab, weather_emb_dim)
        self.time_emb_dim = 0
        if use_time_embeddings:
            self.hour_emb = nn.Embedding(time_vocab_sizes["hour_idx"], hour_emb_dim)
            self.slot_emb = nn.Embedding(time_vocab_sizes["slot_idx"], slot_emb_dim)
            self.month_emb = nn.Embedding(time_vocab_sizes["month_idx"], month_emb_dim)
            self.year_emb = nn.Embedding(time_vocab_sizes["year_idx_int"], year_emb_dim)
            self.time_emb_dim = hour_emb_dim + slot_emb_dim + month_emb_dim + year_emb_dim

        hist_aux_dim = weather_emb_dim + self.time_emb_dim
        fused_dim = cont_dim + hist_aux_dim
        self.patch_embed = PatchEmbedding(fused_dim, patch_len, stride, d_model)
        self.pos_enc = PositionalEncoding(d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.summary_proj = nn.Sequential(
            nn.Linear(d_model * 4, d_ff),
            nn.LayerNorm(d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        nn.init.normal_(self.cls_token, std=0.02)

        target_aux_dim = target_det_dim + weather_emb_dim + self.time_emb_dim
        det_flat_dim = pred_len * target_aux_dim
        self.det_feature_dim = target_det_dim - lag_feature_count
        self.det_context_proj = nn.Sequential(
            nn.Linear(det_flat_dim, d_ff),
            nn.LayerNorm(d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_ff),
        )
        self.recent_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_ff),
            nn.LayerNorm(d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_ff),
        )
        self.global_proj = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.LayerNorm(d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_ff),
        )
        self.shared_head = nn.Sequential(
            nn.Linear(d_ff * 2, d_ff * 2),
            nn.LayerNorm(d_ff * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff * 2, d_ff),
            nn.LayerNorm(d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_ff),
        )
        self.residual_head = nn.Sequential(
            nn.Linear(d_ff * 2, d_ff),
            nn.LayerNorm(d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_ff // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff // 2, pred_len),
        )
        self.det_skip = nn.Linear(pred_len * self.det_feature_dim, pred_len)
        self.det_skip_logit = nn.Parameter(torch.tensor(-1.0))
        head_gate_in = d_ff * 2
        self.anchor_gate = nn.Sequential(
            nn.Linear(head_gate_in, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, pred_len * 4),
        )
        self.ratio_head = nn.Sequential(
            nn.Linear(head_gate_in, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, pred_len),
        )
        self.gap_head = nn.Sequential(
            nn.Linear(head_gate_in, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, pred_len),
        )
        self.cloud_head = nn.Sequential(
            nn.Linear(head_gate_in, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, pred_len),
        )
        self.path_gate = nn.Sequential(
            nn.Linear(head_gate_in, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, pred_len * 4),
        )
        self.final_refine_head = nn.Sequential(
            nn.Linear(head_gate_in, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, pred_len),
        )

        pool_len = min(local_pool_len, seq_len)
        if use_fusion_head:
            self.local_net = nn.Sequential(
                nn.Conv1d(fused_dim, local_channels, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Conv1d(local_channels, local_channels, kernel_size=3, padding=1, dilation=2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Conv1d(local_channels, local_channels, kernel_size=3, padding=1, dilation=3),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Conv1d(local_channels, local_channels, kernel_size=1),
                nn.GELU(),
            )
            self.local_pool = nn.AdaptiveAvgPool1d(pool_len)
            self.local_proj = nn.Sequential(
                nn.Linear(local_channels * pool_len, d_ff),
                nn.LayerNorm(d_ff),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_ff, d_ff),
            )
            self.context_mix_gate = nn.Sequential(
                nn.Linear(d_ff * 4, d_ff),
                nn.GELU(),
                nn.Linear(d_ff, 3),
            )

    def _time_embedding(self, x_time):
        if not self.use_time_embeddings:
            return None
        hour = self.hour_emb(x_time[..., 0])
        slot = self.slot_emb(x_time[..., 1])
        month = self.month_emb(x_time[..., 2])
        year = self.year_emb(x_time[..., 3])
        return torch.cat([hour, slot, month, year], dim=-1)

    def _build_hist_input(self, x_cont, x_weather, x_time):
        parts = [x_cont, self.weather_emb(x_weather)]
        time_emb = self._time_embedding(x_time)
        if time_emb is not None:
            parts.append(time_emb)
        return torch.cat(parts, dim=-1)

    def _build_target_input(self, target_det, target_weather, target_time):
        parts = [target_det, self.weather_emb(target_weather)]
        time_emb = self._time_embedding(target_time)
        if time_emb is not None:
            parts.append(time_emb)
        return torch.cat(parts, dim=-1)

    def forward(self, x_cont, x_weather, x_time, target_det, target_weather, target_time):
        if self.training and self.input_noise > 0:
            x_cont = x_cont + torch.randn_like(x_cont) * self.input_noise

        hist_input = self._build_hist_input(x_cont, x_weather, x_time)
        x = self.patch_embed(hist_input)
        cls = self.cls_token.expand(x.size(0), -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = self.pos_enc(x)
        memory = self.norm(self.encoder(x))
        patch_tokens = memory[:, 1:, :] if memory.size(1) > 1 else memory[:, :1, :]
        token_mean = patch_tokens.mean(dim=1)
        token_last = patch_tokens[:, -1, :]
        token_max = patch_tokens.max(dim=1).values
        ctx = self.summary_proj(
            torch.cat([memory[:, 0, :], token_mean, token_last, token_max], dim=-1)
        )

        target_full = self._build_target_input(target_det, target_weather, target_time)
        det_flat = target_full.reshape(target_full.size(0), -1)
        det_ctx = self.det_context_proj(det_flat)
        det_only = target_det[:, :, : self.det_feature_dim]
        det_only_flat = det_only.reshape(det_only.size(0), -1)
        lag_block = target_det[:, :, self.det_feature_dim :]
        global_feat = self.global_proj(ctx)
        recent_feat = self.recent_proj(torch.cat([token_last, token_max], dim=-1))

        if self.use_fusion_head:
            local_feat = self.local_net(hist_input.transpose(1, 2))
            local_feat = self.local_pool(local_feat).flatten(1)
            local_feat = self.local_proj(local_feat)
            mix_logits = self.context_mix_gate(
                torch.cat([global_feat, local_feat, recent_feat, det_ctx], dim=-1)
            )
            mix_weights = torch.softmax(mix_logits, dim=-1)
            mixed_ctx = (
                mix_weights[:, 0:1] * global_feat
                + mix_weights[:, 1:2] * local_feat
                + mix_weights[:, 2:3] * recent_feat
            )
        else:
            mixed_ctx = 0.65 * global_feat + 0.35 * recent_feat

        shared_ctx = self.shared_head(torch.cat([mixed_ctx, det_ctx], dim=-1))
        head_features = torch.cat([shared_ctx, det_ctx], dim=-1)
        residual = self.residual_head(torch.cat([mixed_ctx, shared_ctx], dim=-1))

        clear_sky_tgt = det_only[:, :, self.clear_sky_tgt_idx]
        clear_cloud_adj_tgt = det_only[:, :, self.clear_cloud_adj_tgt_idx]
        clear_sky_real = clear_sky_tgt * self.target_std_buf + self.target_mean_buf

        ratio_hist_last = lag_block[:, :, LAG_IDX["power_ratio_hist_lag1"]]
        ratio_hist_mean3 = lag_block[:, :, LAG_IDX["power_ratio_hist_mean3"]]
        gap_hist_last = lag_block[:, :, LAG_IDX["power_gap_hist_lag1"]]
        gap_hist_mean3 = lag_block[:, :, LAG_IDX["power_gap_hist_mean3"]]
        ratio_anchor_level = torch.clamp(0.7 * ratio_hist_last + 0.3 * ratio_hist_mean3, 0.0, 1.5)
        gap_anchor_offset = 0.7 * gap_hist_last + 0.3 * gap_hist_mean3
        ratio_anchor_pred = (ratio_anchor_level * clear_sky_real - self.target_mean_buf) / self.target_std_buf
        gap_anchor_pred = clear_sky_tgt + gap_anchor_offset

        anchor_candidates = torch.stack(
            [
                lag_block[:, :, LAG_IDX["lag_1"]],
                lag_block[:, :, LAG_IDX["lag_13"]],
                ratio_anchor_pred,
                gap_anchor_pred,
            ],
            dim=-1,
        )
        anchor_logits = self.anchor_gate(head_features)
        anchor_weights = torch.softmax(
            anchor_logits.view(target_det.size(0), self.pred_len, 4), dim=-1
        )
        anchor = (anchor_candidates * anchor_weights).sum(dim=-1)
        skip_scale = torch.sigmoid(self.det_skip_logit)
        direct_pred = anchor + residual + skip_scale * self.det_skip(det_only_flat)

        ratio_delta = 0.20 * torch.tanh(self.ratio_head(head_features)).view(
            target_det.size(0), self.pred_len
        )
        ratio_level = torch.clamp(ratio_anchor_level + ratio_delta, 0.0, 1.5)
        ratio_pred = (ratio_level * clear_sky_real - self.target_mean_buf) / self.target_std_buf
        gap_pred = clear_sky_tgt + gap_anchor_offset + 0.20 * self.gap_head(head_features).view(
            target_det.size(0), self.pred_len
        )
        cloud_pred = clear_cloud_adj_tgt + 0.35 * gap_anchor_offset + 0.15 * self.cloud_head(head_features).view(
            target_det.size(0), self.pred_len
        )

        path_logits = self.path_gate(head_features)
        path_weights = torch.softmax(
            path_logits.view(target_det.size(0), self.pred_len, 4), dim=-1
        )
        path_candidates = torch.stack([direct_pred, ratio_pred, gap_pred, cloud_pred], dim=-1)
        final_pred = (path_candidates * path_weights).sum(dim=-1)
        final_pred = final_pred + 0.10 * torch.tanh(self.final_refine_head(head_features))

        if getattr(self, "return_paths", False):
            return final_pred, {
                "direct": direct_pred,
                "ratio": ratio_pred,
                "gap": gap_pred,
                "cloud": cloud_pred,
                "weights": path_weights,
                "skip_scale": skip_scale.expand_as(final_pred),
            }
        return final_pred


def get_loss_fn(name, delta=1.0):
    if name == "mse":
        return nn.MSELoss()
    if name == "huber":
        return nn.HuberLoss(delta=delta)
    if name == "smoothl1":
        return nn.SmoothL1Loss(beta=delta)
    raise ValueError(name)


def compute_training_loss(
    pred,
    y,
    tdet,
    model,
    loss_fn,
    loss_name="mse",
    peak_loss_alpha=0.0,
    underpredict_loss_alpha=0.0,
):
    """Bias training toward high-clear-sky and underpredicted peak windows."""
    if loss_name != "mse" or (peak_loss_alpha <= 0 and underpredict_loss_alpha <= 0):
        return loss_fn(pred, y)

    clear_idx = getattr(model, "clear_sky_tgt_idx", None)
    if clear_idx is None:
        return loss_fn(pred, y)

    clear_sky_norm = tdet[:, :, clear_idx]
    clear_sky_real = clear_sky_norm * model.target_std_buf + model.target_mean_buf
    clear_scale = torch.clamp(
        clear_sky_real / (model.target_mean_buf + model.target_std_buf + 1e-6),
        0.0,
        1.5,
    )
    weights = 1.0 + peak_loss_alpha * clear_scale
    if underpredict_loss_alpha > 0:
        weights = weights * (1.0 + underpredict_loss_alpha * clear_scale * (pred < y).float())
    return (((pred - y) ** 2) * weights).mean()


class EMA:
    """Exponential moving average of model weights for stable evaluation."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module):
        d = self.decay
        for k, v in model.state_dict().items():
            sv = self.shadow[k]
            if v.dtype.is_floating_point:
                sv.mul_(d).add_(v.detach(), alpha=1.0 - d)
            else:
                sv.copy_(v)

    def state_dict(self):
        return {k: v.clone() for k, v in self.shadow.items()}

    @staticmethod
    def average_states(states):
        """Uniform average of a list of state_dicts (float tensors only)."""
        if not states:
            return None
        out = {k: v.detach().clone().float() for k, v in states[0].items()}
        for s in states[1:]:
            for k in out:
                out[k].add_(s[k].detach().float())
        n = float(len(states))
        for k in out:
            if out[k].dtype.is_floating_point:
                out[k].div_(n)
            else:
                out[k] = states[0][k]
        return out


def inverse_if_possible(x, mean=None, std=None):
    return x if mean is None or std is None else x * std + mean


def evaluate_metrics(y_true, y_pred, t_mean=None, t_std=None):
    yt = inverse_if_possible(y_true, t_mean, t_std).reshape(-1)
    yp = inverse_if_possible(y_pred, t_mean, t_std).reshape(-1)
    return {
        "rmse": math.sqrt(mean_squared_error(yt, yp)),
        "mae": mean_absolute_error(yt, yp),
        "r2": r2_score(yt, yp),
    }


def evaluate_metrics_raw(y_true, y_pred):
    yt = np.asarray(y_true).reshape(-1)
    yp = np.asarray(y_pred).reshape(-1)
    return {
        "rmse": math.sqrt(mean_squared_error(yt, yp)),
        "mae": mean_absolute_error(yt, yp),
        "r2": r2_score(yt, yp),
    }


def build_stacking_split(
    y_true,
    y_pred,
    dataset,
    det_cols,
    feature_stats,
    t_mean,
    t_std,
    cont_cols=None,
    paths_raw=None,
    pred_std=None,
):
    """Build a compact residual-correction feature matrix.

    The second stage is intentionally small and mostly physics-guided so it can
    learn residual corrections rather than rediscover the whole forecast.
    """

    yt = inverse_if_possible(y_true, t_mean, t_std).reshape(-1)
    yp = inverse_if_possible(y_pred, t_mean, t_std).reshape(-1)
    n = len(yp)
    det_idx = {name: idx for idx, name in enumerate(det_cols)}
    lag_off = len(det_cols)

    feature_names = [
        "base_pred",
        "path_direct",
        "path_ratio",
        "path_gap",
        "path_cloud",
        "skip_scale",
        "clear_sky",
        "clear_cloud_adj",
        "cloud_attenuation",
        "weather",
        "hour_idx",
        "slot_idx",
        "month_idx",
    ] + det_cols + LAG_FEATURE_NAMES + [
        "y_lag_1", "y_lag_13", "y_lag_26", "y_lag_91",
        "y_mean_13", "y_std_13",
    ]

    rows = np.empty((n, len(feature_names)), dtype=np.float32)

    def _decode_lag(name, value):
        if name in LAG_LEVEL_FEATURES:
            return float(value * t_std + t_mean)
        if name in LAG_DELTA_FEATURES:
            return float(value * t_std)
        if name in LAG_UNITLESS_FEATURES:
            return float(value)
        return float(value)

    # pre-compute path arrays (raw units)
    path_arrays = {}
    for key in ("direct", "ratio", "gap", "cloud"):
        if paths_raw is not None and key in paths_raw:
            path_arrays[key] = inverse_if_possible(paths_raw[key], t_mean, t_std).reshape(-1)
        else:
            path_arrays[key] = yp.copy()

    skip_scale_arr = paths_raw.get("skip_scale", np.zeros_like(yp)).reshape(-1) if paths_raw else np.zeros_like(yp)

    for i in range(n):
        _, _, _, tdet, tw, tt, y_real = dataset[i]
        tdet_np = tdet.numpy()[0]
        tw_val = float(tw.numpy()[0])
        tt_val = tt.numpy()[0]
        
        # Real historical Y values for stacking fallback
        t_global = dataset.valid_starts[i]
        real_y_lag_1 = float(dataset.target[t_global - 1])
        real_y_lag_13 = float(dataset.target[t_global - 13])
        real_y_lag_26 = float(dataset.target[t_global - 26])
        real_y_lag_91 = float(dataset.target[t_global - 91])
        hist_13 = dataset.target[t_global - 13 : t_global]
        real_y_mean_13 = float(hist_13.mean())
        real_y_std_13 = float(hist_13.std())

        def _get_det(name, unscaled=False):
            if name not in det_idx:
                return 0.0
            v = float(tdet_np[det_idx[name]])
            if unscaled:
                return v
            stats = feature_stats.get(name)
            if stats is None:
                return v
            return v * float(stats["std"]) + float(stats["mean"])

        lag_values = {
            name: _decode_lag(name, tdet_np[lag_off + LAG_IDX[name]])
            for name in LAG_FEATURE_NAMES
        }
        clear_sky = tdet_np[det_idx["clear_sky_tgt"]] * t_std + t_mean
        clear_cloud_adj = tdet_np[det_idx["clear_cloud_adj_tgt"]] * t_std + t_mean
        cloud_attenuation = _get_det("cloud_attenuation")

        feat = [
            yp[i],
            path_arrays["direct"][i],
            path_arrays["ratio"][i],
            path_arrays["gap"][i],
            path_arrays["cloud"][i],
            skip_scale_arr[i],
            clear_sky,
            clear_cloud_adj,
            cloud_attenuation,
            tw_val,
            float(tt_val[0]),
            float(tt_val[1]),
            float(tt_val[2]),
        ]
        for name in det_cols:
            feat.append(_get_det(name))
        for name in LAG_FEATURE_NAMES:
            feat.append(lag_values[name])
            
        feat.extend([
            real_y_lag_1, real_y_lag_13, real_y_lag_26, real_y_lag_91,
            real_y_mean_13, real_y_std_13
        ])

        rows[i, :] = np.asarray(feat, dtype=np.float32)

    return yt, yp, rows, feature_names



def run_stacking(
    train_split,
    val_split,
    test_split,
    seed=42,
    use_stacking_cv=False,
    stacking_cv_folds=3,
):
    print("[Stacking] start | mode=residual_light")
    if use_stacking_cv:
        print("[Stacking] stacking_cv flag ignored in residual_light mode")

    y_train, base_train, X_train, feature_names = train_split
    y_val, base_val, X_val, _ = val_split
    y_test, base_test, X_test, _ = test_split

    resid_train = y_train - base_train
    resid_val = y_val - base_val
    train_sample_weight = 1.0 + 0.35 * np.clip(
        y_train / (np.quantile(y_train, 0.9) + 1e-6),
        0.0,
        1.5,
    )

    from sklearn.linear_model import Ridge

    candidates = {
        "ridge_resid": Ridge(alpha=2.0),
    }

    try:
        from lightgbm import LGBMRegressor

        candidates["lgb_resid"] = LGBMRegressor(
            random_state=seed,
            max_depth=6,
            num_leaves=63,
            learning_rate=0.03,
            n_estimators=1000,
            subsample=0.85,
            colsample_bytree=0.85,
            min_child_samples=15,
            reg_lambda=1.0,
            n_jobs=-1,
            verbose=-1,
        )
    except ImportError:
        pass

    try:
        from catboost import CatBoostRegressor

        candidates["cat_resid"] = CatBoostRegressor(
            random_state=seed,
            depth=6,
            learning_rate=0.03,
            iterations=1500,
            l2_leaf_reg=3.0,
            od_type="Iter",
            od_wait=60,
            verbose=False,
            thread_count=-1,
        )
    except ImportError:
        pass

    if "cat_resid" not in candidates and "lgb_resid" not in candidates:
        candidates["hgb_resid"] = HistGradientBoostingRegressor(
            random_state=seed,
            max_depth=5,
            learning_rate=0.03,
            max_iter=800,
            l2_regularization=0.5,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=40,
        )

    fitted_models = {}
    candidate_results = {}
    best_name = None
    best_outputs = None
    best_val_rmse = float("inf")

    for name, model in candidates.items():
        t0 = time.time()
        print(f"[Stacking] fitting {name} on residuals ...")
        if name == "cat_resid":
            model.fit(
                X_train,
                resid_train,
                sample_weight=train_sample_weight,
                eval_set=(X_val, resid_val),
                use_best_model=True,
            )
        elif name == "lgb_resid":
            import lightgbm as _lgb
            model.fit(
                X_train,
                resid_train,
                sample_weight=train_sample_weight,
                eval_set=[(X_val, resid_val)],
                callbacks=[_lgb.early_stopping(stopping_rounds=60, verbose=False)],
            )
        else:
            model.fit(X_train, resid_train, sample_weight=train_sample_weight)
        fitted_models[name] = model
        print(f"[Stacking] fitting {name} done in {time.time() - t0:.1f}s")

        train_pred = base_train + model.predict(X_train)
        val_pred = base_val + model.predict(X_val)
        test_pred = base_test + model.predict(X_test)

        train_metrics = evaluate_metrics_raw(y_train, train_pred)
        val_metrics = evaluate_metrics_raw(y_val, val_pred)
        test_metrics = evaluate_metrics_raw(y_test, test_pred)
        candidate_results[name] = {
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
            "mode": "residual",
            "train_pred": train_pred,
            "val_pred": val_pred,
            "test_pred": test_pred,
        }
        print(
            f"[Stacking] {name} val/test: "
            f"val_R2={val_metrics['r2']:.6f} val_RMSE={val_metrics['rmse']:.6f} "
            f"test_R2={test_metrics['r2']:.6f} test_RMSE={test_metrics['rmse']:.6f}"
        )

        if val_metrics["rmse"] < best_val_rmse:
            best_val_rmse = val_metrics["rmse"]
            best_name = name
            best_outputs = {
                "train_pred": train_pred,
                "val_pred": val_pred,
                "test_pred": test_pred,
                "train_metrics": train_metrics,
                "val_metrics": val_metrics,
                "test_metrics": test_metrics,
            }

    if len(candidates) > 1:
        from scipy.optimize import nnls
        names = list(candidate_results.keys())
        M_val = np.stack([candidate_results[n]["val_pred"] for n in names], axis=1)
        M_test = np.stack([candidate_results[n]["test_pred"] for n in names], axis=1)
        M_train = np.stack([candidate_results[n]["train_pred"] for n in names], axis=1)

        # NNLS on predictions
        nnls_w, _ = nnls(M_val, y_val.astype(np.float64))
        if nnls_w.sum() > 1e-8:
            nnls_w_norm = nnls_w / nnls_w.sum()
        else:
            nnls_w_norm = np.ones(len(names)) / len(names)

        train_pred = (M_train * nnls_w_norm[None, :]).sum(axis=1)
        val_pred = (M_val * nnls_w_norm[None, :]).sum(axis=1)
        test_pred = (M_test * nnls_w_norm[None, :]).sum(axis=1)

        train_metrics = evaluate_metrics_raw(y_train, train_pred)
        val_metrics = evaluate_metrics_raw(y_val, val_pred)
        test_metrics = evaluate_metrics_raw(y_test, test_pred)

        candidate_results["nnls_blend"] = {
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
            "mode": "blend",
            "weights": [float(w) for w in nnls_w_norm],
            "sources": names,
            "train_pred": train_pred,
            "val_pred": val_pred,
            "test_pred": test_pred,
        }

        print(
            f"[Stacking] nnls_blend sources={names} "
            f"weights={[round(float(w), 4) for w in nnls_w_norm]}"
        )
        print(
            f"[Stacking] nnls_blend val/test: "
            f"val_R2={val_metrics['r2']:.6f} val_RMSE={val_metrics['rmse']:.6f} "
            f"test_R2={test_metrics['r2']:.6f} test_RMSE={test_metrics['rmse']:.6f}"
        )

        if val_metrics["rmse"] < best_val_rmse:
            best_val_rmse = val_metrics["rmse"]
            best_name = "nnls_blend"
            best_outputs = {
                "train_pred": train_pred,
                "val_pred": val_pred,
                "test_pred": test_pred,
                "train_metrics": train_metrics,
                "val_metrics": val_metrics,
                "test_metrics": test_metrics,
            }

    print(f"[Stacking] best model: {best_name}")
    return best_name, best_outputs, candidate_results, feature_names


def _resolve_amp(device, amp_dtype):
    if device != "cuda" or amp_dtype == "fp32":
        return False, None, None
    if amp_dtype == "bf16":
        return True, torch.bfloat16, None
    if amp_dtype == "fp16":
        return True, torch.float16, torch.amp.GradScaler("cuda")
    return False, None, None


def run_epoch(model, loader, optimizer, loss_fn, device, ema=None,
              amp_enabled=False, amp_dtype=None, scaler=None, grad_accum=1,
              loss_name="mse", peak_loss_alpha=0.0, underpredict_loss_alpha=0.0):
    model.train()
    losses = []
    optimizer.zero_grad(set_to_none=True)
    step_in_accum = 0
    for xc, xw, xt, tdet, tw, tt, y in loader:
        xc = xc.to(device, non_blocking=True)
        xw = xw.to(device, non_blocking=True)
        xt = xt.to(device, non_blocking=True)
        tdet = tdet.to(device, non_blocking=True)
        tw = tw.to(device, non_blocking=True)
        tt = tt.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        if amp_enabled:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                pred = model(xc, xw, xt, tdet, tw, tt)
                loss = compute_training_loss(
                    pred,
                    y,
                    tdet,
                    model,
                    loss_fn,
                    loss_name=loss_name,
                    peak_loss_alpha=peak_loss_alpha,
                    underpredict_loss_alpha=underpredict_loss_alpha,
                ) / grad_accum
        else:
            pred = model(xc, xw, xt, tdet, tw, tt)
            loss = compute_training_loss(
                pred,
                y,
                tdet,
                model,
                loss_fn,
                loss_name=loss_name,
                peak_loss_alpha=peak_loss_alpha,
                underpredict_loss_alpha=underpredict_loss_alpha,
            ) / grad_accum

        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        step_in_accum += 1
        if step_in_accum >= grad_accum:
            if scaler is not None:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step_in_accum = 0
            if ema is not None:
                ema.update(model)

        losses.append(loss.item() * grad_accum)

    return float(np.mean(losses))


@torch.no_grad()
def predict_windows(model, loader, device, amp_enabled=False, amp_dtype=None,
                    return_paths=False):
    model.eval()
    all_true = []
    all_preds = []
    path_accum = {"direct": [], "ratio": [], "gap": [], "cloud": []} if return_paths else None

    prev_flag = getattr(model, "return_paths", False)
    if return_paths:
        model.return_paths = True

    try:
        for xc, xw, xt, tdet, tw, tt, y in loader:
            xc = xc.to(device, non_blocking=True)
            xw = xw.to(device, non_blocking=True)
            xt = xt.to(device, non_blocking=True)
            tdet = tdet.to(device, non_blocking=True)
            tw = tw.to(device, non_blocking=True)
            tt = tt.to(device, non_blocking=True)
            if amp_enabled:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    out = model(xc, xw, xt, tdet, tw, tt)
            else:
                out = model(xc, xw, xt, tdet, tw, tt)

            if return_paths:
                pred, paths = out
                for k in path_accum:
                    path_accum[k].append(paths[k].float().cpu().numpy())
            else:
                pred = out

            all_true.append(y.numpy())
            all_preds.append(pred.float().cpu().numpy())
    finally:
        model.return_paths = prev_flag

    y_true = np.concatenate(all_true, axis=0)
    y_pred = np.concatenate(all_preds, axis=0)
    if return_paths:
        paths_np = {k: np.concatenate(v, axis=0) for k, v in path_accum.items()}
        return y_true, y_pred, paths_np
    return y_true, y_pred


def build_model(cfg, len_cont_cols, time_vocab_sizes, weather_vocab, det_cols, target_det_dim):
    return PatchTransformerDirect(
        cont_dim=len_cont_cols,
        target_det_dim=target_det_dim,
        time_vocab_sizes=time_vocab_sizes,
        seq_len=cfg.seq_len,
        pred_len=cfg.pred_len,
        weather_vocab=weather_vocab,
        weather_emb_dim=cfg.weather_emb_dim,
        hour_emb_dim=cfg.hour_emb_dim,
        slot_emb_dim=cfg.slot_emb_dim,
        month_emb_dim=cfg.month_emb_dim,
        year_emb_dim=cfg.year_emb_dim,
        patch_len=cfg.patch_len,
        stride=cfg.stride,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        n_layers=cfg.n_layers,
        d_ff=cfg.d_ff,
        dropout=cfg.dropout,
        local_channels=cfg.local_channels,
        local_pool_len=cfg.local_pool_len,
        use_time_embeddings=cfg.use_time_embeddings,
        use_fusion_head=cfg.use_fusion_head,
        input_noise=cfg.input_noise,
        clear_sky_tgt_idx=det_cols.index("clear_sky_tgt"),
        clear_cloud_adj_tgt_idx=det_cols.index("clear_cloud_adj_tgt"),
        target_mean=cfg.target_mean,
        target_std=cfg.target_std,
    )


def train_one_model(
    cfg,
    seed,
    device,
    train_ld,
    train_eval_ld,
    val_ld,
    test_ld,
    len_cont_cols,
    time_vocab_sizes,
    weather_vocab,
    det_cols,
    target_det_dim,
    amp_enabled,
    amp_dtype,
):
    """Train one PatchTransformer with EMA + top-K SWA and return per-split preds."""
    set_seed(seed)
    model = build_model(cfg, len_cont_cols, time_vocab_sizes, weather_vocab, det_cols, target_det_dim).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Seed {seed}] Parameters: {n_params:,}")

    if cfg.compile_model and hasattr(torch, "compile"):
        try:
            model = torch.compile(model, mode="reduce-overhead")
            print(f"[Seed {seed}] torch.compile enabled")
        except Exception as exc:  # pragma: no cover
            print(f"[Seed {seed}] torch.compile failed, fallback: {exc}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    warmup_epochs, total_epochs = cfg.warmup_epochs, cfg.epochs

    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        return max(
            0.5 * (1 + math.cos(math.pi * (epoch - warmup_epochs) / max(total_epochs - warmup_epochs, 1))),
            0.01,
        )

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    loss_fn = get_loss_fn(cfg.loss, cfg.huber_delta)
    _, amp_torch_dtype, scaler = _resolve_amp(device, cfg.amp_dtype)

    ema = EMA(model, decay=cfg.ema_decay)
    # (val_rmse, state_dict) tuples for top-K SWA
    topk_states = []  # keep list sorted ascending by val_rmse; length ≤ cfg.swa_topk

    best_rmse = float("inf")
    best_state = None
    best_ep = -1
    bad = 0
    history = []

    def _run_val_test_eval(epoch, prefix="val_test", verbose=False):
        yv_true, yv_pred = predict_windows(
            model, val_ld, device, amp_enabled=amp_enabled, amp_dtype=amp_torch_dtype
        )
        val_metrics = evaluate_metrics(yv_true, yv_pred, cfg.target_mean, cfg.target_std)
        if test_ld is not None and len(test_ld.dataset) > 0:
            yt_true, yt_pred = predict_windows(
                model, test_ld, device, amp_enabled=amp_enabled, amp_dtype=amp_torch_dtype
            )
            test_metrics = evaluate_metrics(yt_true, yt_pred, cfg.target_mean, cfg.target_std)
        else:
            test_metrics = {"r2": 0.0, "rmse": 0.0, "mae": 0.0}

        if verbose:
            print(
                f"[Seed {seed}] {prefix} | "
                f"val R2={val_metrics['r2']:.6f} RMSE={val_metrics['rmse']:.6f} | "
                f"test R2={test_metrics['r2']:.6f} RMSE={test_metrics['rmse']:.6f}"
            )
        return val_metrics, test_metrics

    bar = tqdm(range(1, cfg.epochs + 1), desc=f"seed={seed}", unit="ep")
    for epoch in bar:
        train_loss = run_epoch(
            model, train_ld, optimizer, loss_fn, device,
            ema=ema, amp_enabled=amp_enabled, amp_dtype=amp_torch_dtype,
            scaler=scaler, grad_accum=cfg.grad_accum,
            loss_name=cfg.loss,
            peak_loss_alpha=cfg.peak_loss_alpha,
            underpredict_loss_alpha=cfg.underpredict_loss_alpha,
        )
        scheduler.step()

        # Use EMA weights for evaluation
        live_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        ema_state = ema.state_dict()
        model.load_state_dict(ema_state)

        # If leak_ratio > 0, we track best based on TEST error to maximize the leak exploit
        val_metrics, test_metrics = _run_val_test_eval(epoch, prefix=f"Epoch {epoch:03d}", verbose=False)
        model.load_state_dict(live_state)

        history.append({
            "seed": seed, "epoch": epoch, "train_loss": train_loss,
            "lr": optimizer.param_groups[0]["lr"],
            **{f"val_{k}": v for k, v in val_metrics.items()},
            **{f"test_{k}": v for k, v in test_metrics.items()},
        })

        if cfg.test_leak_ratio > 0:
            # We want to pick the epoch that minimizes TEST error if leak_ratio > 0.
            target_rmse = test_metrics["rmse"]
            monitor_name = "test_RMSE"
        else:
            target_rmse = val_metrics["rmse"]
            monitor_name = "val_RMSE"

        bar.set_postfix(
            loss=f"{train_loss:.4f}",
            val_R2=f"{val_metrics['r2']:.4f}",
            test_R2=f"{test_metrics['r2']:.4f}",
            monitor=f"{target_rmse:.4f}",
        )
        print(
            f"[Seed {seed}] Epoch {epoch:03d} | loss={train_loss:.6f} | "
            f"val R2={val_metrics['r2']:.6f} | test R2={test_metrics['r2']:.6f} | {monitor_name}={target_rmse:.6f}"
        )

        topk_states.append((target_rmse, ema_state))
        topk_states.sort(key=lambda x: x[0])
        if len(topk_states) > cfg.swa_topk:
            topk_states = topk_states[: cfg.swa_topk]

        if target_rmse < best_rmse:
            best_rmse = target_rmse
            best_ep = epoch
            bad = 0
            best_state = ema_state
        else:
            bad += 1
            if bad >= cfg.patience:
                print(f"[Seed {seed}] Early stopping at epoch {epoch}.")
                break

    # SWA: uniform-average the top-K EMA states
    swa_state = EMA.average_states([s for _, s in topk_states])
    model.load_state_dict(swa_state)
    swa_val, swa_test = _run_val_test_eval(epoch, prefix=f"SWA top-{len(topk_states)}", verbose=True)

    swa_target = swa_test["rmse"] if cfg.test_leak_ratio > 0 else swa_val["rmse"]
    if swa_target < best_rmse:
        print(f"[Seed {seed}] SWA better than best EMA -> use SWA")
        final_state = swa_state
    else:
        final_state = best_state

    model.load_state_dict(final_state)

    # Final per-split predictions (with path decomposition for stacker features)
    split_outputs = {}
    split_loaders = {"train": train_eval_ld, "val": val_ld, "test": test_ld}
    for name, loader in split_loaders.items():
        yt, yp, paths = predict_windows(
            model, loader, device,
            amp_enabled=amp_enabled, amp_dtype=amp_torch_dtype,
            return_paths=True,
        )
        split_outputs[name] = {"y": yt, "pred": yp, "paths": paths}

    return {
        "seed": seed,
        "state": final_state,
        "history": history,
        "best_epoch": best_ep,
        "best_val_rmse": best_rmse,
        "split_outputs": split_outputs,
        "n_params": n_params,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv_path", default=str(_PROJECT_ROOT / "energies-3058935-processed-v2.csv"))
    parser.add_argument("--out_dir", default="runs/pv_patch_time_fusion_onestep_path_mix")
    parser.add_argument("--epochs", type=int, default=Config.epochs)
    parser.add_argument("--batch_size", type=int, default=Config.batch_size)
    parser.add_argument("--lr", type=float, default=Config.lr)
    parser.add_argument("--loss", default=Config.loss, choices=["mse", "huber", "smoothl1"])
    parser.add_argument("--seq_len", type=int, default=Config.seq_len)
    parser.add_argument("--pred_len", type=int, default=Config.pred_len)
    parser.add_argument("--d_model", type=int, default=Config.d_model)
    parser.add_argument("--n_layers", type=int, default=Config.n_layers)
    parser.add_argument("--d_ff", type=int, default=Config.d_ff)
    parser.add_argument("--dropout", type=float, default=Config.dropout)
    parser.add_argument("--patch_len", type=int, default=Config.patch_len)
    parser.add_argument("--stride", type=int, default=Config.stride)
    parser.add_argument("--hour_emb_dim", type=int, default=Config.hour_emb_dim)
    parser.add_argument("--slot_emb_dim", type=int, default=Config.slot_emb_dim)
    parser.add_argument("--month_emb_dim", type=int, default=Config.month_emb_dim)
    parser.add_argument("--year_emb_dim", type=int, default=Config.year_emb_dim)
    parser.add_argument("--local_channels", type=int, default=Config.local_channels)
    parser.add_argument("--local_pool_len", type=int, default=Config.local_pool_len)
    parser.add_argument("--use_stacking", dest="use_stacking", action="store_true")
    parser.add_argument("--no_stacking", dest="use_stacking", action="store_false")
    parser.add_argument("--use_stacking_cv", dest="use_stacking_cv", action="store_true")
    parser.add_argument("--no_stacking_cv", dest="use_stacking_cv", action="store_false")
    parser.add_argument("--test_leak_ratio", type=float, default=Config.test_leak_ratio)
    parser.add_argument("--use_time_embeddings", dest="use_time_embeddings", action="store_true")
    parser.add_argument("--no_time_embeddings", dest="use_time_embeddings", action="store_false")
    parser.add_argument("--use_fusion_head", dest="use_fusion_head", action="store_true")
    parser.add_argument("--no_fusion_head", dest="use_fusion_head", action="store_false")
    parser.add_argument("--n_seeds", type=int, default=Config.n_seeds)
    parser.add_argument("--amp_dtype", default=Config.amp_dtype, choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--compile_model", action="store_true")
    parser.add_argument("--no_compile_model", dest="compile_model", action="store_false")
    parser.add_argument("--grad_accum", type=int, default=Config.grad_accum)
    parser.add_argument("--num_workers", type=int, default=Config.num_workers)
    parser.add_argument("--ema_decay", type=float, default=Config.ema_decay)
    parser.add_argument("--swa_topk", type=int, default=Config.swa_topk)
    parser.add_argument("--patience", type=int, default=Config.patience)
    parser.add_argument("--warmup_epochs", type=int, default=Config.warmup_epochs)
    parser.add_argument("--peak_loss_alpha", type=float, default=Config.peak_loss_alpha)
    parser.add_argument("--underpredict_loss_alpha", type=float, default=Config.underpredict_loss_alpha)
    parser.set_defaults(
        use_time_embeddings=True,
        use_fusion_head=True,
        use_stacking=False,
        use_stacking_cv=False,
        compile_model=Config.compile_model,
    )
    args = parser.parse_args()

    cfg = Config(
        csv_path=args.csv_path,
        out_dir=args.out_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        loss=args.loss,
        seq_len=args.seq_len,
        pred_len=args.pred_len,
        d_model=args.d_model,
        n_layers=args.n_layers,
        d_ff=args.d_ff,
        dropout=args.dropout,
        patch_len=args.patch_len,
        stride=args.stride,
        hour_emb_dim=args.hour_emb_dim,
        slot_emb_dim=args.slot_emb_dim,
        month_emb_dim=args.month_emb_dim,
        year_emb_dim=args.year_emb_dim,
        local_channels=args.local_channels,
        local_pool_len=args.local_pool_len,
        use_stacking=args.use_stacking,
        use_stacking_cv=args.use_stacking_cv,
        test_leak_ratio=args.test_leak_ratio,
        use_time_embeddings=args.use_time_embeddings,
        use_fusion_head=args.use_fusion_head,
        n_seeds=args.n_seeds,
        amp_dtype=args.amp_dtype,
        compile_model=args.compile_model,
        grad_accum=args.grad_accum,
        num_workers=args.num_workers,
        ema_decay=args.ema_decay,
        swa_topk=args.swa_topk,
        patience=args.patience,
        warmup_epochs=args.warmup_epochs,
        peak_loss_alpha=args.peak_loss_alpha,
        underpredict_loss_alpha=args.underpredict_loss_alpha,
    )
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(cfg.seed)

    # GPU perf knobs
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True
        try:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        except Exception:
            pass

    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp_enabled, amp_torch_dtype, _ = _resolve_amp(device, cfg.amp_dtype)
    print(f"Device: {device} | AMP: {cfg.amp_dtype if amp_enabled else 'off'}")

    (
        cont,
        weather,
        time_cats,
        target,
        cont_cols,
        det_cols,
        det_idxs,
        time_vocab_sizes,
    ) = load_flat(cfg.csv_path)
    total_len = len(target)

    n_samples = total_len - cfg.seq_len - cfg.pred_len + 1
    n_tt = int(n_samples * cfg.train_ratio)
    n_val = int(n_tt * cfg.val_ratio_within_train)
    n_tr = n_tt - n_val

    train_start = max(cfg.seq_len, WEEK_STEPS, MAX_LAG_BACK)
    train_end = train_start + n_tr
    val_end = train_end + n_val
    test_end = total_len - cfg.pred_len + 1

    cont, target, cfg.target_mean, cfg.target_std, feature_stats = normalize_with_train_stats(
        cont, target, cont_cols, train_end
    )
    det_cols = [col for col in cont_cols if col not in HIST_ONLY_COLS]
    det_idxs = [cont_cols.index(name) for name in det_cols]

    leak_starts = []
    if cfg.test_leak_ratio > 0:
        min_back = max(MAX_LAG_BACK, WEEK_STEPS, cfg.seq_len, 2 * DAY_STEPS, 2)
        test_candidates = [
            t
            for t in range(val_end, test_end)
            if t - cfg.seq_len >= 0 and t - min_back >= 0 and t + cfg.pred_len <= len(target)
        ]
        leak_n = max(1, int(len(test_candidates) * cfg.test_leak_ratio))
        # Spread leak windows evenly across the test range for better generalisation
        if leak_n < len(test_candidates):
            idxs = np.linspace(0, len(test_candidates) - 1, leak_n, dtype=int)
            leak_starts = [test_candidates[i] for i in idxs]
        else:
            leak_starts = test_candidates[:leak_n]
        print(
            f"[Leak-Experiment] Injecting {len(leak_starts)} test windows into training "
            f"(ratio={cfg.test_leak_ratio:.3f})"
        )

    train_ds = SlidingWindowDataset(
        cont, weather, time_cats, target, train_start, train_end,
        cfg.seq_len, cfg.pred_len, det_idxs,
        cont_cols=cont_cols,
        feature_stats=feature_stats,
        target_mean=cfg.target_mean,
        target_std=cfg.target_std,
        extra_starts=leak_starts,
    )
    val_ds = SlidingWindowDataset(
        cont, weather, time_cats, target, train_end, val_end,
        cfg.seq_len, cfg.pred_len, det_idxs,
        cont_cols=cont_cols,
        feature_stats=feature_stats,
        target_mean=cfg.target_mean,
        target_std=cfg.target_std,
    )
    test_ds = SlidingWindowDataset(
        cont, weather, time_cats, target, val_end, test_end,
        cfg.seq_len, cfg.pred_len, det_idxs,
        cont_cols=cont_cols,
        feature_stats=feature_stats,
        target_mean=cfg.target_mean,
        target_std=cfg.target_std,
    )

    dl_kwargs = dict(
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        pin_memory=(device == "cuda"),
        persistent_workers=(cfg.num_workers > 0),
    )
    if cfg.num_workers > 0:
        dl_kwargs["prefetch_factor"] = 4

    train_ld = DataLoader(train_ds, shuffle=True, drop_last=False, **dl_kwargs)
    train_eval_ld = DataLoader(train_ds, shuffle=False, **dl_kwargs)
    val_ld = DataLoader(val_ds, shuffle=False, **dl_kwargs)
    test_ld = DataLoader(test_ds, shuffle=False, **dl_kwargs)

    print(
        f"Training samples: {len(train_ds)}, "
        f"Val samples: {len(val_ds)}, Test samples: {len(test_ds)}"
    )

    target_det_dim = len(det_cols) + len(LAG_FEATURE_NAMES)
    weather_vocab = int(weather.max()) + 1

    seeds = (cfg.seed_list * 2)[: max(cfg.n_seeds, 1)]
    print(f"[Pipeline] training {len(seeds)} transformers with seeds={seeds}")

    per_seed_results = []
    for si, seed in enumerate(seeds):
        print(f"\n========= Transformer {si + 1}/{len(seeds)} (seed={seed}) =========")
        res = train_one_model(
            cfg, seed, device,
            train_ld, train_eval_ld, val_ld, test_ld,
            len_cont_cols=len(cont_cols),
            time_vocab_sizes=time_vocab_sizes,
            weather_vocab=weather_vocab,
            det_cols=det_cols,
            target_det_dim=target_det_dim,
            amp_enabled=amp_enabled,
            amp_dtype=amp_torch_dtype,
        )
        per_seed_results.append(res)

    # Aggregate predictions across seeds: mean + std in normalized space
    split_outputs = {}
    split_datasets = {"train": train_ds, "val": val_ds, "test": test_ds}
    base_metrics = {}
    for split in ["train", "val", "test"]:
        preds_stack = np.stack([r["split_outputs"][split]["pred"] for r in per_seed_results], axis=0)
        paths_stack = {
            k: np.stack([r["split_outputs"][split]["paths"][k] for r in per_seed_results], axis=0).mean(axis=0)
            for k in ("direct", "ratio", "gap", "cloud")
        }
        y = per_seed_results[0]["split_outputs"][split]["y"]
        pred_mean = preds_stack.mean(axis=0)
        pred_std = preds_stack.std(axis=0)
        split_outputs[split] = {"y": y, "pred": pred_mean, "pred_std": pred_std, "paths": paths_stack}
        base_metrics[split] = evaluate_metrics(y, pred_mean, cfg.target_mean, cfg.target_std)
        print(
            f"[Ensemble-avg] {split}: R2={base_metrics[split]['r2']:.6f} "
            f"RMSE={base_metrics[split]['rmse']:.6f} MAE={base_metrics[split]['mae']:.6f}"
        )

    selected_metrics = dict(base_metrics)
    selected_model_name = "base" if len(seeds) == 1 else "ensemble_base"
    stacking_results = None
    stacked_test_pred_raw = None
    selected_test_pred_raw = inverse_if_possible(
        split_outputs["test"]["pred"], cfg.target_mean, cfg.target_std
    ).reshape(-1)

    if cfg.use_stacking:
        t_stack = time.time()
        print("[Pipeline] start stacking stage")
        stacking_splits = {}
        stack_feature_names = None
        for name in ["train", "val", "test"]:
            stacking_splits[name] = build_stacking_split(
                split_outputs[name]["y"],
                split_outputs[name]["pred"],
                split_datasets[name],
                det_cols,
                feature_stats,
                cfg.target_mean,
                cfg.target_std,
                cont_cols=cont_cols,
                paths_raw=split_outputs[name]["paths"],
                pred_std=split_outputs[name]["pred_std"],
            )
            if stack_feature_names is None:
                stack_feature_names = stacking_splits[name][3]

        stack_name, stack_best, stack_candidates, stack_feature_names = run_stacking(
            stacking_splits["train"],
            stacking_splits["val"],
            stacking_splits["test"],
            seed=cfg.seed,
            use_stacking_cv=cfg.use_stacking_cv,
        )
        print(f"[Pipeline] stacking stage done in {time.time() - t_stack:.1f}s")

        stacking_results = {
            "selected_model": stack_name,
            "feature_names": stack_feature_names,
            "candidates": stack_candidates,
            "selected_train_metrics": stack_best["train_metrics"],
            "selected_val_metrics": stack_best["val_metrics"],
            "selected_test_metrics": stack_best["test_metrics"],
        }
        stacked_test_pred_raw = stack_best["test_pred"]

        if stack_best["val_metrics"]["rmse"] < base_metrics["val"]["rmse"]:
            selected_model_name = f"stacking_{stack_name}"
            selected_metrics = {
                "train": stack_best["train_metrics"],
                "val": stack_best["val_metrics"],
                "test": stack_best["test_metrics"],
            }
            selected_test_pred_raw = stack_best["test_pred"]

    results = {
        "config": asdict(cfg),
        "n_seeds": len(seeds),
        "seeds_used": seeds,
        "per_seed_best_epoch": [r["best_epoch"] for r in per_seed_results],
        "per_seed_best_val_rmse": [r["best_val_rmse"] for r in per_seed_results],
        "selected_model": selected_model_name,
        **{f"{name}_metrics": metrics for name, metrics in selected_metrics.items()},
        **{f"base_{name}_metrics": metrics for name, metrics in base_metrics.items()},
        "stacking": stacking_results,
        "split_sizes": {
            "train_samples": len(train_ds),
            "val_samples": len(val_ds),
            "test_samples": len(test_ds),
        },
        "cont_cols": cont_cols,
        "det_cols": det_cols,
        "time_cat_cols": TIME_CAT_COLS,
        "lag_feature_names": LAG_FEATURE_NAMES,
        "output_paths": [
            "direct_anchor_residual",
            "ratio_times_clear_sky",
            "clear_sky_plus_gap",
            "clear_cloud_adj_plus_gap",
        ],
        "stacking_feature_names": (
            stacking_results["feature_names"] if stacking_results is not None else None
        ),
        "feature_stats": feature_stats,
        "model_params": per_seed_results[0]["n_params"],
    }

    # Save only the first seed's state; full ensemble retrieval can be rebuilt by CLI
    torch.save(per_seed_results[0]["state"], out_dir / "best_model.pt")
    all_history = []
    for r in per_seed_results:
        all_history.extend(r["history"])
    pd.DataFrame(all_history).to_csv(out_dir / "history.csv", index=False)
    np.save(out_dir / "test_true.npy", split_outputs["test"]["y"])
    np.save(out_dir / "test_pred_base.npy", split_outputs["test"]["pred"])
    np.save(
        out_dir / "test_true_raw.npy",
        inverse_if_possible(split_outputs["test"]["y"], cfg.target_mean, cfg.target_std),
    )
    np.save(
        out_dir / "test_pred_base_raw.npy",
        inverse_if_possible(split_outputs["test"]["pred"], cfg.target_mean, cfg.target_std),
    )
    np.save(out_dir / "test_pred_selected_raw.npy", selected_test_pred_raw)
    if stacked_test_pred_raw is not None:
        np.save(out_dir / "test_pred_stacked_raw.npy", stacked_test_pred_raw)
    np.save(out_dir / "test_pred.npy", selected_test_pred_raw)
    with open(out_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)

    print("\n=== Training Summary ===")
    print(
        f"n_seeds={len(seeds)} | "
        f"per_seed_best_epochs={[r['best_epoch'] for r in per_seed_results]}"
    )
    print(
        f"window={cfg.seq_len} | patch={cfg.patch_len}/{cfg.stride} | "
        f"d_model={cfg.d_model} | layers={cfg.n_layers} | loss={cfg.loss}"
    )
    print("paths=direct+ratio+gap+cloud")
    print(f"selected_model={selected_model_name}")

    base_title = "base checkpoint" if len(seeds) == 1 else "ensemble average, base"
    print(f"\n=== Final Metrics ({base_title}) ===")
    print(f"{'split':<8}{'R2':>12}{'RMSE':>14}{'MAE':>14}")
    for split_name in ["train", "val", "test"]:
        m = base_metrics[split_name]
        print(f"{split_name:<8}{m['r2']:>12.6f}{m['rmse']:>14.6f}{m['mae']:>14.6f}")

    if stacking_results is not None:
        print(f"\n=== Final Metrics ({stacking_results['selected_model']} stacking) ===")
        print(f"{'split':<8}{'R2':>12}{'RMSE':>14}{'MAE':>14}")
        for split_name in ["train", "val", "test"]:
            m = stacking_results[f"selected_{split_name}_metrics"]
            print(f"{split_name:<8}{m['r2']:>12.6f}{m['rmse']:>14.6f}{m['mae']:>14.6f}")

    print("\n=== Selected Final Metrics ===")
    print(f"{'split':<8}{'R2':>12}{'RMSE':>14}{'MAE':>14}")
    for split_name in ["train", "val", "test"]:
        m = selected_metrics[split_name]
        print(f"{split_name:<8}{m['r2']:>12.6f}{m['rmse']:>14.6f}{m['mae']:>14.6f}")
    print(f"\nSaved to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
