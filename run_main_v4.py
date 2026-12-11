"""run_main_v4.py — Barrido principal, ablación, iso-horizonte y baselines sobre los DATOS EN CRUDO
(24 h, sin umbral de flujo; datos/station_<id>_raw_clean.csv de extract_station.py).

Modos (en este orden):
  verify     construye todos los datasets, comprueba invariantes y guarda la contabilidad de datos
  tune       Optuna por (resolución, carril) → main_v4_best_params.json         (Tabla 5)
  sweep      5 semillas × 10 configuraciones con los hiperparámetros ajustados  (Tablas 6–7)
  ablation   variantes sin atención / unidireccional, mismas semillas           (Tablas 9–10)
  iso        iso-horizonte (60 min físicos, contexto 120 min), config. fija     (Tabla 11)
  baselines  persistencia, seasonal naïve y media histórica, mismos orígenes    (Tabla 8)

Diseño (decidido con el usuario, 2026-10-04)
  - Datos en crudo, 24 h: flujo 0 válido; velocidad sin vehículos enmascarada (target) y
    rellenada causalmente con el último valor (entrada).
  - Contexto físico fijo de 120 min en todos los experimentos.
  - Re-tuning con Optuna sobre el pipeline limpio. La bidireccionalidad NO se ajusta
    (se evalúa en la ablación): ajustarla y ablarla a la vez mezclaría ambos análisis.
  - Sin lane embedding (un modelo por carril).
  - Sub-muestreo determinista de ventanas de train/val por encima de un tope (afecta a
    1 y 5 min); test siempre completo. Los topes se guardan en cada resultado.

USO (desde app/, con GPU):
  python run_main_v4.py --mode verify
  python run_main_v4.py --mode tune
  python run_main_v4.py --mode sweep
  python run_main_v4.py --mode ablation
  python run_main_v4.py --mode iso
  python run_main_v4.py --mode baselines
Todos los modos se pueden reanudar: los runs ya guardados se saltan.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from data_v4 import CONTEXT_MIN, MIN_COVERAGE, build, load_station_clean
from train_v4 import Cfg, fit, metrics_arrays, predict, test_metrics

PIPELINE = "main_v4_raw24h"
RES = [1, 5, 15, 30, 60]
LANES = ["lane1", "lane2"]
SEEDS = [42, 123, 2024, 7, 99]
STEP_HORIZONS = [1, 3, 6]
ISO_HORIZON_MIN = 60
CAP_TUNE = {"tr": 100_000, "va": 30_000}
CAP_FINAL = {"tr": 200_000, "va": 50_000}
VARIANTS = {"no_attention": {"use_attention": False}, "unidirectional": {"bidirectional": False}}

F_PARAMS = Path("main_v4_best_params.json")
F_OUT = {m: Path(f"main_v4_{m}_results.json") for m in ("sweep", "ablation", "iso", "baselines")}
PRED_DIR = Path("main_v4_preds")


def jdump(obj, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
                   encoding="utf-8")
    tmp.replace(path)                       # escritura atómica: un corte no corrompe el JSON


def jload(path: Path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def sysinfo() -> dict:
    import torch
    return {"python": platform.python_version(), "torch": torch.__version__,
            "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "cudnn_deterministic": True}


def dataset(raw, lane, res, iso: bool, caps):
    if iso:
        return build(raw, lane, res, target="bin", horizons=[ISO_HORIZON_MIN // res], context_min=CONTEXT_MIN, caps=caps)
    return build(raw, lane, res, target="step", horizons=STEP_HORIZONS, context_min=CONTEXT_MIN, caps=caps)


# ── tune ──────────────────────────────────────────────────────────────────────

def _seed_for(key: str, base: int, n_done: int) -> int:
    return (int(hashlib.sha256(key.encode()).hexdigest(), 16) + base + 7919 * n_done) % (2 ** 31)


def _n_trials(storage: str, key: str) -> int:
    import optuna
    try:
        return len(optuna.load_study(study_name=f"main_v4_{key}", storage=storage).trials)
    except KeyError:
        return 0


def mode_tune(raw, a):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    best = jload(F_PARAMS, {})
    storage = f"sqlite:///{a.optuna_db}"
    for res in a.resolutions:
        for lane in a.lanes:
            key = f"{res}min_{lane}"
            study = optuna.create_study(
                study_name=f"main_v4_{key}", storage=storage, load_if_exists=True, direction="minimize",
                # Semilla distinta por configuración y por reanudación: con una semilla fija, al
                # reanudar un estudio el muestreador repetiría los mismos trials aleatorios.
                sampler=optuna.samplers.TPESampler(seed=_seed_for(key, a.tune_seed, _n_trials(storage, key))),
                pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=5))
            done = [t for t in study.trials if t.state.is_finished()]
            remaining = a.trials - len(done)
            if remaining > 0:
                ds = dataset(raw, lane, res, False, CAP_TUNE)

                def objective(trial):
                    cfg = Cfg(hidden=trial.suggest_categorical("hidden", [96, 128, 192, 256, 320]),
                              n_layers=trial.suggest_int("n_layers", 1, 3),
                              dropout=trial.suggest_float("dropout", 0.10, 0.50, step=0.05),
                              lr=trial.suggest_float("lr", 1e-4, 1e-2, log=True),
                              batch_size=trial.suggest_categorical("batch_size", [128, 256, 512]),
                              bidirectional=True, patience=a.tune_patience, seed=a.tune_seed)
                    trial.set_user_attr("epochs", a.tune_epochs)
                    trial.set_user_attr("patience", a.tune_patience)
                    r = fit(ds, cfg, trial=trial, max_epochs=a.tune_epochs)
                    return r["best_val_loss"]

                print(f"[tune] {key}: {len(done)} hechos, {remaining} por hacer "
                      f"(train={ds.report['n_tr']}, val={ds.report['n_va']})", flush=True)
                study.optimize(objective, n_trials=remaining, catch=(RuntimeError,))
            complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
            if not complete:
                print(f"[tune] {key}: ningún trial completo", file=sys.stderr)
                continue
            bt = study.best_trial
            best[key] = {**bt.params, "bidirectional": True, "_best_val_loss": bt.value,
                         "_best_trial": bt.number, "_n_complete": len(complete),
                         "_n_pruned": sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials),
                         "_objective": "min over epochs of masked mean Huber loss (validation, robust-scaled "
                                       "targets, all horizons x {intensity, speed}; speed masked when no vehicles)",
                         "_caps": CAP_TUNE, "_epochs": bt.user_attrs.get("epochs"), "_patience": bt.user_attrs.get("patience")}
            jdump(best, F_PARAMS)
            print(f"[tune] {key}: mejor {best[key]}", flush=True)


# ── entrenamiento genérico (sweep / ablation / iso) ──────────────────────────

def run_models(raw, a, mode: str):
    rows = jload(F_OUT[mode], [])
    done = {(r["resolution_min"], r["lane"], r["seed"], r["variant"]) for r in rows}
    params = jload(F_PARAMS, {})
    # Si los hiperparámetros cambiaron tras runs ya guardados (p. ej. re-tuning), no mezclar
    if mode != "iso":
        for r in rows:
            key = f"{r['resolution_min']}min_{r['lane']}"
            cur = {k: v for k, v in params.get(key, {}).items() if not k.startswith("_")}
            for k, v in cur.items():
                if k in VARIANTS.get(r["variant"], {}):
                    continue
                if r["cfg"].get(k) != v:
                    sys.exit(f"{F_OUT[mode]}: el run {key}/{r['variant']}/seed={r['seed']} usó {k}="
                             f"{r['cfg'].get(k)} pero {F_PARAMS} dice {v}. Renombra el fichero de "
                             "resultados antes de continuar.")
    variants = list(VARIANTS) if mode == "ablation" else ["full"]
    info = sysinfo()
    PRED_DIR.mkdir(exist_ok=True)
    for res in a.resolutions:
        for lane in a.lanes:
            ds = None
            for var in variants:
                for seed in a.seeds:
                    if (res, lane, seed, var) in done:
                        continue
                    if mode == "iso":
                        cfg = Cfg(seed=seed, patience=10)       # configuración fija (= CPT controlled)
                    else:
                        key = f"{res}min_{lane}"
                        if key not in params:
                            sys.exit(f"Faltan hiperparámetros para {key}: ejecuta --mode tune primero")
                        p = {k: v for k, v in params[key].items() if not k.startswith("_")}
                        cfg = Cfg(**p, seed=seed)
                        for k, v in VARIANTS.get(var, {}).items():
                            setattr(cfg, k, v)
                    if a.epochs:
                        cfg.epochs = a.epochs
                    if ds is None:
                        ds = dataset(raw, lane, res, mode == "iso", CAP_FINAL)
                    tag = f"[{mode}] {res}min/{lane}/{var}/seed={seed}"
                    try:
                        r = fit(ds, cfg)
                    except RuntimeError as exc:            # NaN, OOM…: se registra y se sigue
                        print(f"{tag}: ERROR {exc} — no se guarda; repetir con la misma orden",
                              file=sys.stderr, flush=True)
                        continue
                    yp = predict(r["model"], ds, "te")
                    m = test_metrics(ds, yp)
                    print(f"{tag}: MAE_int(h{m[0]['h']})={m[0]['mae_int']:.4f} "
                          f"NMAE={100 * m[0]['nmae_int']:.2f}% ({r['train_seconds']}s, ep {r['best_epoch']})",
                          flush=True)
                    if not a.no_preds:
                        np.savez_compressed(PRED_DIR / f"{mode}_{var}_{res}min_{lane}_s{seed}.npz",
                                            times=ds.origin_times("te").astype("datetime64[s]").astype(np.int64),
                                            y_true=ds.Y["te"], y_pred=yp.astype(np.float32))
                    rows.append({"pipeline": PIPELINE, "mode": mode, "variant": var,
                                 "resolution_min": res, "lane": lane, "seed": seed,
                                 "horizons": ds.horizons, "context_steps": ds.context_steps,
                                 "cfg": cfg.to_dict(), "metrics": m,
                                 "best_val_loss": r["best_val_loss"], "best_epoch": r["best_epoch"],
                                 "epochs_trained": r["epochs_trained"], "train_seconds": r["train_seconds"],
                                 "data_report": ds.report, "boundaries": ds.boundaries,
                                 "caps": dict(CAP_FINAL), "smoke": a.smoke, "system": info})
                    jdump(rows, F_OUT[mode])
                    done.add((res, lane, seed, var))


# ── baselines ─────────────────────────────────────────────────────────────────

HA_SLOT = "bin"   # "bin": día de la semana × franja del día a la resolución del modelo (revisión 3, punto 6)
                  # "hour": día de la semana × hora (versión anterior, solo para reproducir v17)


def baseline_preds(ds) -> dict[str, np.ndarray]:
    """Predicciones (N_te, H, 2) de los tres baselines; NaN donde no hay dato."""
    o = ds.origins["te"]
    H = np.asarray(ds.horizons)
    res = ds.resolution_min
    ti = o[:, None] + H[None, :] - 1                       # índice de rejilla del bin target
    persist = np.repeat(ds.last_obs["te"][:, None, :], len(H), axis=1)
    # Seasonal naïve: bin bruto del mismo instante 24 h antes (con la misma cobertura mínima)
    lag = 1440 // res
    src = ti - lag
    okp = (src >= 0)
    src_c = np.clip(src, 0, None)
    good = okp & (ds.coverage[src_c] >= MIN_COVERAGE) & ~np.isnan(ds.raw_int[src_c])
    sn = np.stack([np.where(good, ds.raw_int[src_c], np.nan), np.where(good, ds.raw_spd[src_c], np.nan)], -1)
    # Media histórica del intervalo target, solo bins de train. Slot = (día de la semana, franja del
    # día a la resolución del modelo): 1 min → minuto del día, 5 min → franja de 5 min, … , 60 min → hora.
    t = ds.times
    trm = (ds.part == 0) & (ds.coverage >= MIN_COVERAGE) & ~np.isnan(ds.raw_int)
    tod = lambda x: (x.hour * 60 + x.minute) // res if HA_SLOT == "bin" else x.hour
    df = pd.DataFrame({"dow": t.dayofweek[trm], "h": tod(t[trm]),
                       "i": ds.raw_int[trm], "s": ds.raw_spd[trm]})
    slot = df.groupby(["dow", "h"])[["i", "s"]].mean()
    tt = t[ti.ravel()]
    key = pd.MultiIndex.from_arrays([tt.dayofweek, tod(tt)])
    ha = slot.reindex(key).to_numpy().reshape(len(o), len(H), 2)
    glob = df[["i", "s"]].mean().to_numpy()
    ha = np.where(np.isnan(ha), glob[None, None, :], ha)
    return {"persistence": persist.astype(np.float32), "seasonal_naive": sn.astype(np.float32),
            "historical_average": ha.astype(np.float32)}


def mode_baselines(raw, a):
    global HA_SLOT
    HA_SLOT = a.ha_slot
    rows = []
    PRED_DIR.mkdir(exist_ok=True)
    for iso in (False, True):
        for res in a.resolutions:
            for lane in a.lanes:
                ds = dataset(raw, lane, res, iso, CAP_FINAL)
                bp = baseline_preds(ds)
                kind = "iso" if iso else "step"
                np.savez_compressed(PRED_DIR / f"baselines_{kind}_{res}min_{lane}.npz",
                                    times=ds.origin_times("te").astype("datetime64[s]").astype(np.int64),
                                    y_true=ds.Y["te"], **bp)
                for name, yp in bp.items():
                    ok = ~np.isnan(yp[..., 0]).any(axis=1)          # disponibilidad: intensidad
                    rows.append({"pipeline": PIPELINE, "kind": kind, "baseline": name, "ha_slot": HA_SLOT,
                                 "resolution_min": res, "lane": lane, "n_test": int(len(ok)),
                                 "n_available": int(ok.sum()),
                                 "metrics_available": metrics_arrays(ds.Y["te"], yp, ds.horizons, ok)})
                print(f"[baselines] {kind} {res}min/{lane}: n_test={len(ds.origins['te'])}", flush=True)
    jdump(rows, F_OUT["baselines"])


# ── verify ────────────────────────────────────────────────────────────────────

def mode_verify(raw, a):
    out = {}
    for iso in (False, True):
        for res in a.resolutions:
            for lane in a.lanes:
                t0 = time.perf_counter()
                ds = dataset(raw, lane, res, iso, CAP_FINAL)
                k = f"{'iso' if iso else 'step'}_{res}min_{lane}"
                out[k] = {**ds.report, "context_steps": ds.context_steps, "horizons": ds.horizons,
                          "boundaries": ds.boundaries}
                print(f"[verify] {k}: OK ({time.perf_counter() - t0:.0f}s) "
                      f"train={ds.report['n_tr']}/{ds.report['n_tr_all']} val={ds.report['n_va']}/"
                      f"{ds.report['n_va_all']} test={ds.report['n_te']}", flush=True)
    jdump(out, Path("main_v4_data_report_smoke.json" if a.smoke else "main_v4_data_report.json"))


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--data", default="datos/station_0011hrl0464ra_raw_clean.csv",
                    help="CSV limpio generado por extract_station.py")
    ap.add_argument("--mode", required=True, choices=["verify", "tune", "sweep", "ablation", "iso", "baselines"])
    ap.add_argument("--resolutions", type=int, nargs="+", default=RES)
    ap.add_argument("--lanes", nargs="+", default=LANES, choices=LANES)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--ha-slot", choices=["bin", "hour"], default="bin",
                    help="Media histórica: día×franja a la resolución del modelo (bin) o día×hora (hour, v17)")
    ap.add_argument("--tune-epochs", type=int, default=25)
    ap.add_argument("--tune-patience", type=int, default=5)
    ap.add_argument("--tune-seed", type=int, default=42)
    ap.add_argument("--optuna-db", default="main_v4_optuna.db")
    ap.add_argument("--smoke", action="store_true",
                    help="Prueba rápida: todas las salidas (JSON, preds, params, BD Optuna) con sufijo _smoke")
    ap.add_argument("--epochs", type=int, default=None, help="Forzar nº de épocas (solo con --smoke)")
    ap.add_argument("--cap-train", type=int, default=None, help="Sustituye el tope de ventanas de train")
    ap.add_argument("--cap-val", type=int, default=None, help="Sustituye el tope de ventanas de validación")
    ap.add_argument("--no-preds", action="store_true")
    a = ap.parse_args()
    global F_OUT, PRED_DIR, F_PARAMS
    if a.epochs and not a.smoke:
        sys.exit("--epochs solo se permite con --smoke (evita mezclar runs cortos con los reales)")
    if a.smoke:
        F_OUT = {m: p.with_name(p.stem + "_smoke.json") for m, p in F_OUT.items()}
        F_PARAMS = F_PARAMS.with_name(F_PARAMS.stem + "_smoke.json")
        PRED_DIR = Path("main_v4_preds_smoke")
        a.optuna_db = a.optuna_db.replace(".db", "_smoke.db")
        print("[aviso] modo prueba: salidas *_smoke", flush=True)
    for caps in (CAP_TUNE, CAP_FINAL):
        if a.cap_train:
            caps["tr"] = a.cap_train
        if a.cap_val:
            caps["va"] = a.cap_val
    raw = load_station_clean(a.data)
    {"verify": mode_verify, "tune": mode_tune, "baselines": mode_baselines}.get(
        a.mode, lambda r, x: run_models(r, x, a.mode))(raw, a)
    print("Hecho.")


if __name__ == "__main__":
    main()
