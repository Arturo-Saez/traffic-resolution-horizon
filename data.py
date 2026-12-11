"""Preprocesado y construcción de datasets multi-resolución."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import holidays
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import RobustScaler
from torch.utils.data import Dataset


RESOLUTIONS = {
    "1min": "1min",
    "5min": "5min",
    "15min": "15min",
    "30min": "30min",
    "60min": "60min",
}

# Horizontes de predicción en pasos (de la resolución correspondiente).
HORIZON_STEPS = (1, 3, 6)

FEATURE_COLS = [
    "gem_intensiteit",
    "gem_snelheid",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
    "doy_sin",
    "doy_cos",
    "is_weekend",
    "is_holiday",
    "lag1_int",
    "lag1_spd",
    "lag2_int",
    "lag2_spd",
    "lag3_int",
    "lag3_spd",
    "roll_mean_int",
    "roll_mean_spd",
    "roll_std_int",
    "roll_std_spd",
    "diff1_int",
    "diff1_spd",
]
TARGET_COLS = ["gem_intensiteit", "gem_snelheid"]


@dataclass
class ResolutionData:
    resolution: str
    lane: str
    df: pd.DataFrame
    feature_scaler: RobustScaler
    target_scaler: RobustScaler
    sequences: np.ndarray
    targets: np.ndarray
    timestamps: pd.DatetimeIndex
    seq_length: int


def _cyclic(x: np.ndarray, period: int) -> tuple[np.ndarray, np.ndarray]:
    return np.sin(2 * np.pi * x / period), np.cos(2 * np.pi * x / period)


def load_raw(csv_path: str | Path, max_speed: float | None = None) -> pd.DataFrame:
    df = pd.read_csv(csv_path, parse_dates=["start_meetperiode"])
    df = df.sort_values("start_meetperiode")
    df = df[(df["gem_intensiteit"] > 0) & (df["gem_snelheid"] > 0)]
    if max_speed is not None:
        df = df[df["gem_snelheid"] <= max_speed]
    return df.reset_index(drop=True)


def resample_lane(df: pd.DataFrame, lane: str, freq: str) -> pd.DataFrame:
    sub = df[df["rijstrook_rijbaan"] == lane].copy()
    sub = sub.set_index("start_meetperiode")[["gem_intensiteit", "gem_snelheid"]]
    sub = sub.resample(freq).mean()
    sub = sub.interpolate(method="time", limit=12).dropna()
    return sub


def add_features(df: pd.DataFrame, country: str = "NL", roll_window: int = 6) -> pd.DataFrame:
    out = df.copy()
    idx = out.index

    h_sin, h_cos = _cyclic(idx.hour.values, 24)
    d_sin, d_cos = _cyclic(idx.dayofweek.values, 7)
    m_sin, m_cos = _cyclic(idx.month.values, 12)
    doy_sin, doy_cos = _cyclic(idx.dayofyear.values, 365)

    out["hour_sin"], out["hour_cos"] = h_sin, h_cos
    out["dow_sin"], out["dow_cos"] = d_sin, d_cos
    out["month_sin"], out["month_cos"] = m_sin, m_cos
    out["doy_sin"], out["doy_cos"] = doy_sin, doy_cos
    out["is_weekend"] = (idx.dayofweek >= 5).astype(int)

    years = range(idx.year.min(), idx.year.max() + 1)
    hols = holidays.country_holidays(country, years=list(years))
    out["is_holiday"] = idx.normalize().isin(hols).astype(int)

    out["lag1_int"] = out["gem_intensiteit"].shift(1)
    out["lag1_spd"] = out["gem_snelheid"].shift(1)
    out["lag2_int"] = out["gem_intensiteit"].shift(2)
    out["lag2_spd"] = out["gem_snelheid"].shift(2)
    out["lag3_int"] = out["gem_intensiteit"].shift(3)
    out["lag3_spd"] = out["gem_snelheid"].shift(3)
    out["roll_mean_int"] = out["gem_intensiteit"].rolling(roll_window, min_periods=1).mean()
    out["roll_mean_spd"] = out["gem_snelheid"].rolling(roll_window, min_periods=1).mean()
    out["roll_std_int"] = out["gem_intensiteit"].rolling(roll_window, min_periods=1).std().fillna(0)
    out["roll_std_spd"] = out["gem_snelheid"].rolling(roll_window, min_periods=1).std().fillna(0)
    out["diff1_int"] = out["gem_intensiteit"].diff(1).fillna(0)
    out["diff1_spd"] = out["gem_snelheid"].diff(1).fillna(0)

    return out.dropna()


def build_sequences(
    df: pd.DataFrame, seq_length: int, horizons: tuple[int, ...] = HORIZON_STEPS
) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    max_h = max(horizons)
    features = df[FEATURE_COLS].to_numpy(dtype=np.float32)
    targets_raw = df[TARGET_COLS].to_numpy(dtype=np.float32)

    n = len(df) - seq_length - max_h
    if n <= 0:
        raise ValueError(f"Datos insuficientes: {len(df)} filas, se necesitan >{seq_length + max_h}")

    seqs = np.empty((n, seq_length, len(FEATURE_COLS)), dtype=np.float32)
    tgts = np.empty((n, len(horizons), len(TARGET_COLS)), dtype=np.float32)
    times = []
    for i in range(n):
        seqs[i] = features[i : i + seq_length]
        for h_idx, h in enumerate(horizons):
            tgts[i, h_idx] = targets_raw[i + seq_length + h - 1]
        times.append(df.index[i + seq_length])
    return seqs, tgts, pd.DatetimeIndex(times)


def fit_scalers(seqs: np.ndarray, tgts: np.ndarray) -> tuple[RobustScaler, RobustScaler]:
    feat_scaler = RobustScaler().fit(seqs.reshape(-1, seqs.shape[-1]))
    tgt_scaler = RobustScaler().fit(tgts.reshape(-1, tgts.shape[-1]))
    return feat_scaler, tgt_scaler


def apply_scalers(
    seqs: np.ndarray,
    tgts: np.ndarray,
    feat_scaler: RobustScaler,
    tgt_scaler: RobustScaler,
) -> tuple[np.ndarray, np.ndarray]:
    shape_s = seqs.shape
    shape_t = tgts.shape
    s = feat_scaler.transform(seqs.reshape(-1, shape_s[-1])).reshape(shape_s).astype(np.float32)
    t = tgt_scaler.transform(tgts.reshape(-1, shape_t[-1])).reshape(shape_t).astype(np.float32)
    return s, t


def temporal_split(n: int, train: float = 0.7, val: float = 0.15) -> tuple[slice, slice, slice]:
    i_train = int(n * train)
    i_val = int(n * (train + val))
    return slice(0, i_train), slice(i_train, i_val), slice(i_val, n)


class SeqDataset(Dataset):
    def __init__(self, seqs: np.ndarray, tgts: np.ndarray, lane_id: int):
        self.seqs = torch.from_numpy(seqs).float()
        self.tgts = torch.from_numpy(tgts).float()
        self.lane_id = lane_id

    def __len__(self) -> int:
        return self.seqs.shape[0]

    def __getitem__(self, idx: int):
        return self.seqs[idx], self.tgts[idx], torch.tensor(self.lane_id, dtype=torch.long)


def prepare_resolution(
    raw: pd.DataFrame, lane: str, resolution: str, seq_length: int, country: str = "NL"
) -> ResolutionData:
    freq = RESOLUTIONS[resolution]
    res_df = resample_lane(raw, lane, freq)
    feat_df = add_features(res_df, country=country)
    seqs, tgts, times = build_sequences(feat_df, seq_length=seq_length)
    feat_scaler, tgt_scaler = fit_scalers(seqs, tgts)
    return ResolutionData(
        resolution=resolution,
        lane=lane,
        df=feat_df,
        feature_scaler=feat_scaler,
        target_scaler=tgt_scaler,
        sequences=seqs,
        targets=tgts,
        timestamps=times,
        seq_length=seq_length,
    )


def prepare_for_inference(
    raw: pd.DataFrame, lane: str, resolution: str, seq_length: int, country: str = "NL"
) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """Construye secuencias sin ajustar escaladores (para inferencia con escaladores guardados)."""
    freq = RESOLUTIONS[resolution]
    res_df = resample_lane(raw, lane, freq)
    feat_df = add_features(res_df, country=country)
    seqs, tgts, times = build_sequences(feat_df, seq_length=seq_length)
    return seqs, tgts, times


DEFAULT_SEQ_LENGTH = {
    "1min": 60,
    "5min": 24,
    "15min": 16,
    "30min": 12,
    "60min": 12,
}
