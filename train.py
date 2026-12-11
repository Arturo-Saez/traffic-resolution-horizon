"""Bucle de entrenamiento por resolución con early stopping y callback de progreso."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from data import (
    DEFAULT_SEQ_LENGTH,
    FEATURE_COLS,
    HORIZON_STEPS,
    ResolutionData,
    SeqDataset,
    apply_scalers,
    prepare_for_inference,
    prepare_resolution,
    temporal_split,
)
from metrics import EvalReport, evaluate
from model import TrafficLSTM


def _config_from_state(state: dict) -> dict:
    """Infiere parámetros de arquitectura a partir del state dict del modelo."""
    hidden = state["lstm.weight_ih_l0"].shape[0] // 4
    n_layers = sum(1 for k in state if k.startswith("lstm.weight_hh_l") and "_reverse" not in k)
    bidirectional = any("_reverse" in k for k in state)
    n_lanes = state["lane_emb.weight"].shape[0]
    return {"hidden": hidden, "n_layers": n_layers, "bidirectional": bidirectional, "n_lanes": n_lanes}


def infer_on_data(
    raw,
    lane: str,
    resolution: str,
    lane_id: int,
    seq_length: int,
    model_state: dict,
    feature_scaler_state: dict,
    target_scaler_state: dict,
    country: str = "NL",
) -> tuple[np.ndarray, np.ndarray, list]:
    """Ejecuta inferencia sobre nuevos datos usando pesos y escaladores guardados."""
    from sklearn.preprocessing import RobustScaler as _RS

    seqs, tgts, times = prepare_for_inference(
        raw, lane=lane, resolution=resolution, seq_length=seq_length, country=country
    )

    feat_scaler = _RS()
    feat_scaler.center_ = np.array(feature_scaler_state["center_"])
    feat_scaler.scale_ = np.array(feature_scaler_state["scale_"])

    tgt_scaler = _RS()
    tgt_scaler.center_ = np.array(target_scaler_state["center_"])
    tgt_scaler.scale_ = np.array(target_scaler_state["scale_"])

    seqs_s, tgts_s = apply_scalers(seqs, tgts, feat_scaler, tgt_scaler)

    arch = _config_from_state(model_state)
    dev = _device()
    model = TrafficLSTM(
        n_features=len(FEATURE_COLS),
        n_lanes=arch["n_lanes"],
        hidden=arch["hidden"],
        n_layers=arch["n_layers"],
        dropout=0.0,
        n_horizons=len(HORIZON_STEPS),
        bidirectional=arch["bidirectional"],
    ).to(dev)
    model.load_state_dict(model_state)
    model.eval()

    loader = _to_loader(seqs_s, tgts_s, lane_id, batch=512, shuffle=False)
    preds, trues = [], []
    with torch.no_grad():
        for xb, yb, lb in loader:
            xb, lb = xb.to(dev), lb.to(dev)
            with torch.amp.autocast(device_type=dev.type, enabled=(dev.type == "cuda")):
                preds.append(model(xb, lb).cpu().numpy())
            trues.append(yb.numpy())

    y_pred_s = np.concatenate(preds, axis=0)
    y_true_s = np.concatenate(trues, axis=0)
    shape = y_pred_s.shape
    y_pred = tgt_scaler.inverse_transform(y_pred_s.reshape(-1, shape[-1])).reshape(shape)
    y_true = tgt_scaler.inverse_transform(y_true_s.reshape(-1, shape[-1])).reshape(shape)
    return y_pred, y_true, times.tolist()


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    """Fija la semilla global (Python, NumPy, PyTorch CPU/GPU) para que un
    entrenamiento sea reproducible. Necesario para poder atribuir diferencias
    entre variantes del modelo al diseño, y no a la inicialización aleatoria."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@dataclass
class TrainConfig:
    epochs: int = 80
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 8
    hidden: int = 192
    n_layers: int = 2
    dropout: float = 0.25
    bidirectional: bool = True
    use_amp: bool = True
    use_attention: bool = True
    use_lane_embedding: bool = True
    seed: int = 42


@dataclass
class TrainResult:
    resolution: str
    lane: str
    seq_length: int
    model_state: dict
    feature_scaler_state: dict
    target_scaler_state: dict
    history: list[dict] = field(default_factory=list)
    test_report: EvalReport | None = None
    test_predictions: np.ndarray | None = None
    test_targets: np.ndarray | None = None
    test_timestamps: list = field(default_factory=list)


ProgressCb = Callable[[dict], None]


def _to_loader(seqs: np.ndarray, tgts: np.ndarray, lane_id: int, batch: int, shuffle: bool) -> DataLoader:
    return DataLoader(
        SeqDataset(seqs, tgts, lane_id),
        batch_size=batch,
        shuffle=shuffle,
        pin_memory=True,
        num_workers=0,
        drop_last=False,
    )


def _scaler_state(scaler) -> dict:
    return {"center_": scaler.center_, "scale_": scaler.scale_}


def train_single(
    raw,
    lane: str,
    resolution: str,
    lane_id: int,
    cfg: TrainConfig | None = None,
    progress_cb: ProgressCb | None = None,
    stop_flag: Callable[[], bool] | None = None,
    country: str = "NL",
) -> TrainResult:
    cfg = cfg or TrainConfig()
    set_seed(cfg.seed)
    seq_len = DEFAULT_SEQ_LENGTH[resolution]
    rd: ResolutionData = prepare_resolution(
        raw, lane=lane, resolution=resolution, seq_length=seq_len, country=country
    )

    sl_tr, sl_va, sl_te = temporal_split(len(rd.sequences))
    s_tr, t_tr = apply_scalers(rd.sequences[sl_tr], rd.targets[sl_tr], rd.feature_scaler, rd.target_scaler)
    s_va, t_va = apply_scalers(rd.sequences[sl_va], rd.targets[sl_va], rd.feature_scaler, rd.target_scaler)
    s_te, t_te = apply_scalers(rd.sequences[sl_te], rd.targets[sl_te], rd.feature_scaler, rd.target_scaler)

    dev = _device()
    model = TrafficLSTM(
        n_features=len(FEATURE_COLS),
        n_lanes=max(2, lane_id + 1),
        hidden=cfg.hidden,
        n_layers=cfg.n_layers,
        dropout=cfg.dropout,
        n_horizons=len(HORIZON_STEPS),
        bidirectional=cfg.bidirectional,
        use_attention=cfg.use_attention,
        use_lane_embedding=cfg.use_lane_embedding,
    ).to(dev)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    train_loader = _to_loader(s_tr, t_tr, lane_id, cfg.batch_size, shuffle=True)
    val_loader = _to_loader(s_va, t_va, lane_id, cfg.batch_size, shuffle=False)

    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=cfg.lr * 5, steps_per_epoch=max(1, len(train_loader)), epochs=cfg.epochs
    )
    loss_fn = nn.HuberLoss(delta=1.0)
    scaler = torch.amp.GradScaler("cuda", enabled=(cfg.use_amp and dev.type == "cuda"))

    history: list[dict] = []
    best_val = float("inf")
    best_state = None
    no_improve = 0

    for epoch in range(cfg.epochs):
        if stop_flag and stop_flag():
            break
        t0 = time.perf_counter()
        model.train()
        tr_loss = 0.0
        for xb, yb, lb in train_loader:
            xb, yb, lb = xb.to(dev), yb.to(dev), lb.to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=dev.type, enabled=scaler.is_enabled()):
                pred = model(xb, lb)
                loss = loss_fn(pred, yb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tr_loss += loss.item()
        tr_loss /= max(1, len(train_loader))

        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for xb, yb, lb in val_loader:
                xb, yb, lb = xb.to(dev), yb.to(dev), lb.to(dev)
                with torch.amp.autocast(device_type=dev.type, enabled=scaler.is_enabled()):
                    pred = model(xb, lb)
                    loss = loss_fn(pred, yb)
                va_loss += loss.item()
        va_loss /= max(1, len(val_loader))

        epoch_time = time.perf_counter() - t0
        history.append({"epoch": epoch + 1, "train_loss": tr_loss, "val_loss": va_loss, "lr": sched.get_last_lr()[0]})
        if progress_cb:
            progress_cb({
                "resolution": resolution,
                "lane": lane,
                "epoch": epoch + 1,
                "epochs": cfg.epochs,
                "train_loss": tr_loss,
                "val_loss": va_loss,
                "epoch_time": epoch_time,
            })

        if va_loss + 1e-4 < best_val:
            best_val = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= cfg.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    # Evaluación sobre test
    model.eval()
    test_loader = _to_loader(s_te, t_te, lane_id, cfg.batch_size, shuffle=False)
    preds, trues = [], []
    with torch.no_grad():
        for xb, yb, lb in test_loader:
            xb, lb = xb.to(dev), lb.to(dev)
            p = model(xb, lb).cpu().numpy()
            preds.append(p)
            trues.append(yb.numpy())
    y_pred_scaled = np.concatenate(preds, axis=0)
    y_true_scaled = np.concatenate(trues, axis=0)

    # Invertir escala
    shape = y_pred_scaled.shape
    y_pred = rd.target_scaler.inverse_transform(y_pred_scaled.reshape(-1, shape[-1])).reshape(shape)
    y_true = rd.target_scaler.inverse_transform(y_true_scaled.reshape(-1, shape[-1])).reshape(shape)

    report = evaluate(y_true, y_pred, horizons=list(HORIZON_STEPS))

    test_times = rd.timestamps[sl_te].tolist()

    return TrainResult(
        resolution=resolution,
        lane=lane,
        seq_length=seq_len,
        model_state={k: v.detach().cpu() for k, v in model.state_dict().items()},
        feature_scaler_state=_scaler_state(rd.feature_scaler),
        target_scaler_state=_scaler_state(rd.target_scaler),
        history=history,
        test_report=report,
        test_predictions=y_pred,
        test_targets=y_true,
        test_timestamps=test_times,
    )
