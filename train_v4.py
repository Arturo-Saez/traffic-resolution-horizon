"""train_v4.py — Entrenamiento/evaluación sobre data_v4.DS (datos en crudo, 24 h).

Novedad frente a train_main_v3: la velocidad target puede ser NaN (bins sin vehículos);
la pérdida Huber se enmascara y las métricas ignoran esos valores.

Mismo bucle que v1/v2/CPT (AdamW, OneCycleLR max_lr = 5·lr, Huber δ=1, clip 1.0,
AMP en CUDA, early stopping sobre la pérdida de validación) pero las ventanas se
construyen por lotes con un gather sobre la matriz de features (en GPU si hay),
en lugar de materializar N × contexto × features en memoria.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from data import FEATURE_COLS
from data_v4 import DS as MainDataset
from model import TrafficLSTM
from train import set_seed


@dataclass
class Cfg:
    hidden: int = 192
    n_layers: int = 2
    dropout: float = 0.20
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 256
    bidirectional: bool = True
    use_attention: bool = True
    epochs: int = 80
    patience: int = 8
    use_amp: bool = True
    seed: int = 42

    def to_dict(self) -> dict:
        return asdict(self)


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Batcher:
    """Genera lotes (x, y) a partir de índices de origen sin copiar las ventanas."""

    def __init__(self, ds: MainDataset, split: str, dev: torch.device):
        # Una sola copia de X por dataset y dispositivo, guardada en el propio objeto
        # (no en un caché global por id(), que podría reutilizarse tras liberar memoria).
        cached = getattr(ds, "_X_dev", None)
        if cached is None or cached.device.type != torch.device(dev).type:
            cached = torch.from_numpy(np.nan_to_num(ds.X, nan=0.0)).to(dev)
            ds._X_dev = cached
        self.X = cached
        self.o = torch.from_numpy(ds.origins[split].astype(np.int64)).to(dev)
        ys = ds.Y_scaled[split]
        self.m = torch.from_numpy(~np.isnan(ys)).to(dev)                 # máscara de targets válidos
        self.y = torch.from_numpy(np.nan_to_num(ys, nan=0.0)).to(dev)
        self.off = torch.arange(-ds.context_steps, 0, device=dev)
        self.dev = dev

    def __len__(self) -> int:
        return len(self.o)

    def batches(self, bs: int, shuffle: bool, gen: torch.Generator | None = None):
        n = len(self.o)
        order = (torch.randperm(n, generator=gen).to(self.dev) if shuffle
                 else torch.arange(n, device=self.dev))
        for k in range(0, n, bs):
            idx = order[k:k + bs]
            w = self.o[idx][:, None] + self.off[None, :]
            yield self.X[w], self.y[idx], self.m[idx]


def build_model(cfg: Cfg, n_horizons: int) -> TrafficLSTM:
    return TrafficLSTM(n_features=len(FEATURE_COLS), n_lanes=2, hidden=cfg.hidden,
                       n_layers=cfg.n_layers, dropout=cfg.dropout, n_horizons=n_horizons,
                       n_targets=2, bidirectional=cfg.bidirectional,
                       use_attention=cfg.use_attention, use_lane_embedding=False)


def fit(ds: MainDataset, cfg: Cfg, trial=None, max_epochs: int | None = None) -> dict:
    """Entrena y devuelve el mejor estado (por pérdida de validación) y el historial.

    Si se pasa un trial de Optuna, reporta la pérdida por época y permite la poda.
    """
    set_seed(cfg.seed)
    dev = device()
    tr, va = Batcher(ds, "tr", dev), Batcher(ds, "va", dev)
    model = build_model(cfg, len(ds.horizons)).to(dev)
    lane0 = torch.zeros(1, dtype=torch.long, device=dev)       # ignorado (sin lane embedding)
    epochs = max_epochs or cfg.epochs
    steps = max(1, -(-len(tr) // cfg.batch_size))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr * 5, steps_per_epoch=steps, epochs=epochs)
    loss_fn = masked_huber
    use_amp = cfg.use_amp and dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    gen = torch.Generator().manual_seed(cfg.seed)

    best, best_state, best_epoch, bad = float("inf"), None, 0, 0
    hist = []
    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        tl, nb = 0.0, 0
        for xb, yb, mb in tr.batches(cfg.batch_size, True, gen):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=dev.type, enabled=use_amp):
                out = model(xb, lane0.expand(len(xb)))
            loss = loss_fn(out.float(), yb, mb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tl += loss.item()
            nb += 1
        vl = evaluate_loss(model, va, cfg.batch_size, loss_fn, use_amp, dev)
        hist.append({"epoch": ep + 1, "train_loss": tl / max(1, nb), "val_loss": vl})
        if trial is not None:
            trial.report(vl, ep)
            if trial.should_prune():
                import optuna
                raise optuna.exceptions.TrialPruned()
        if vl + 1e-4 < best:
            best, best_epoch, bad = vl, ep + 1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    if best_state is None:
        # Ninguna época con pérdida de validación finita (NaN/inf): no devolver un modelo
        # silenciosamente roto. En Optuna se registra como trial fallido.
        raise RuntimeError(f"Entrenamiento sin época válida (val_loss={hist[-1]['val_loss'] if hist else None})")
    model.load_state_dict(best_state)
    return {"model": model, "best_val_loss": best, "best_epoch": best_epoch,
            "epochs_trained": len(hist), "train_seconds": round(time.perf_counter() - t0, 1),
            "history": hist}


def masked_huber(pred, y, m, delta: float = 1.0):
    """Huber elemento a elemento, media sobre los targets válidos (m=True)."""
    l = nn.functional.huber_loss(pred, y, reduction="none", delta=delta)
    m = m.to(l.dtype)
    return (l * m).sum() / m.sum().clamp_min(1.0)


@torch.no_grad()
def evaluate_loss(model, b: Batcher, bs: int, loss_fn, use_amp: bool, dev) -> float:
    model.eval()
    lane0 = torch.zeros(1, dtype=torch.long, device=dev)
    tot, n = 0.0, 0.0
    for xb, yb, mb in b.batches(bs, False):
        with torch.amp.autocast(device_type=dev.type, enabled=use_amp):
            out = model(xb, lane0.expand(len(xb)))
        k = float(mb.sum().item())
        tot += loss_fn(out.float(), yb, mb).item() * k
        n += k
    return tot / max(1.0, n)        # media por target válido (no por lote)


@torch.no_grad()
def predict(model, ds: MainDataset, split: str, bs: int = 2048) -> np.ndarray:
    dev = next(model.parameters()).device
    model.eval()
    b = Batcher(ds, split, dev)
    lane0 = torch.zeros(1, dtype=torch.long, device=dev)
    out = [model(xb, lane0.expand(len(xb))).float().cpu().numpy() for xb, _, _ in b.batches(bs, False)]
    ps = np.concatenate(out)
    shp = ps.shape
    return ds.tgt_scaler.inverse_transform(ps.reshape(-1, 2)).reshape(shp)


def _m(yt: np.ndarray, yp: np.ndarray) -> dict:
    ok = ~np.isnan(yt) & ~np.isnan(yp)
    yt, yp = yt[ok].astype(np.float64), yp[ok].astype(np.float64)
    if len(yt) < 2:                     # p. ej. baselines sin predicción de velocidad
        return {"n": int(len(yt)), **{k: float("nan") for k in ("mae", "rmse", "nmae", "nrmse", "r2", "wape", "ref")}}
    e = yp - yt
    mae, rmse = np.abs(e).mean(), np.sqrt((e ** 2).mean())
    rng = yt.max() - yt.min()
    return {"n": int(ok.sum()), "mae": mae, "rmse": rmse, "nmae": mae / rng, "nrmse": rmse / rng,
            "r2": 1 - (e ** 2).sum() / ((yt - yt.mean()) ** 2).sum(),
            "wape": np.abs(e).sum() / np.abs(yt).sum(), "ref": rng}


def metrics_arrays(y_true: np.ndarray, y_pred: np.ndarray, horizons, mask: np.ndarray | None = None) -> list[dict]:
    """Métricas por horizonte; la velocidad ignora targets NaN (bins sin vehículos)."""
    if mask is not None:
        y_true, y_pred = y_true[mask], y_pred[mask]
    out = []
    for hi, h in enumerate(horizons):
        d = {"h": h}
        for j, nm in ((0, "int"), (1, "spd")):
            for k, v in _m(y_true[:, hi, j], y_pred[:, hi, j]).items():
                d[f"{k}_{nm}"] = float(v)
        out.append(d)
    return out


def test_metrics(ds: MainDataset, y_pred: np.ndarray) -> list[dict]:
    return metrics_arrays(ds.Y["te"], y_pred, ds.horizons)
