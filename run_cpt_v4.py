"""run_cpt_v4.py — Experimento Common Physical Target sobre los DATOS EN CRUDO (24 h).

Usa el mismo pipeline que el barrido principal (data_v4 / train_v4). Respecto a CPT v3.1:
  - datos sin umbral de flujo (flujo 0 válido; velocidad sin vehículos enmascarada);
  - imputación solo de huecos completos ≤ 12 bins; velocidad de entrada causal;
  - tuning por (resolución, carril) con Optuna (antes: parámetros de una versión antigua).
Orígenes horarios IDÉNTICOS entre resoluciones en train/val/test (build_cpt_set lo verifica).

Modos: verify → tune → controlled → best → baselines.
Salidas compatibles con stats_cpt.py y make_cpt_tex.py (--tag v4):
  cpt_controlled_v4_results.json, cpt_best_v4_results.json, cpt_v4_preds/,
  cpt_v4_target_verification_<lane>_h60.json, cpt_v4_best_params.json, baselines_cpt_v4.json

USO (desde app/):
  python run_cpt_v4.py --mode verify
  python run_cpt_v4.py --mode tune
  python run_cpt_v4.py --mode controlled
  python run_cpt_v4.py --mode best
  python run_cpt_v4.py --mode baselines
  python stats_cpt.py --controlled cpt_controlled_v4_results.json --best cpt_best_v4_results.json --preds cpt_v4_preds --tag v4
  python make_cpt_tex.py --tag v4
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from data_v4 import MIN_COVERAGE, SPLITS, build_cpt_set, cpt_targets, lane_1min, load_station_clean
from train_v4 import Cfg, fit, metrics_arrays, predict

PIPELINE = "cpt_v4_raw24h"
RES = [1, 5, 15, 30, 60]
LANES = ["lane1", "lane2"]
SEEDS = [7, 9, 17, 42, 97, 99, 123, 137, 205, 271, 314, 577, 1024, 1337, 2024]
CONTROLLED = dict(hidden=192, n_layers=2, dropout=0.20, lr=1e-3, batch_size=256, weight_decay=1e-4,
                  epochs=80, patience=10, bidirectional=True, use_attention=True)
LABEL = {"controlled": "CONTROLLED ARCHITECTURE", "best": "BEST-PER-RESOLUTION"}


class Paths:
    def __init__(self, tag: str):
        self.tag = tag
        self.out = {m: Path(f"cpt_{m}_{tag}_results.json") for m in ("controlled", "best")}
        self.params = Path(f"cpt_{tag}_best_params.json")
        self.preds = Path(f"cpt_{tag}_preds")
        self.base = Path(f"baselines_cpt_{tag}.json")
        self.db = f"cpt_{tag}_optuna.db"
        self.ver = lambda lane: Path(f"cpt_{tag}_target_verification_{lane}_h60.json")


def jdump(obj, p: Path):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    tmp.replace(p)


def jload(p: Path, d):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else d


def datasets(raw, lane, P: Paths):
    sets, rep = build_cpt_set(raw, lane, RES)
    ref = sets[1]
    yt = ref.Y["te"][:, 0, 0]
    jdump({"lane": lane, "pass": rep["pass"], "pipeline_version": PIPELINE,
           "summary": {"n_common_test_origins": int(len(ref.origins["te"])),
                       "n_train": int(len(ref.origins["tr"])), "n_val": int(len(ref.origins["va"])),
                       # comprobación por variable y con sus unidades (revisión del director, punto 2)
                       "max_abs_target_diff_test": max(v for k, v in rep["max_abs_diff_int"].items() if k.endswith("_te")),
                       "max_abs_diff_int_veh_min": {sp: max(v for k, v in rep["max_abs_diff_int"].items() if k.endswith("_" + sp))
                                                    for sp in ("tr", "va", "te")},
                       "max_abs_diff_spd_km_h": {sp: max(v for k, v in rep["max_abs_diff_spd"].items() if k.endswith("_" + sp))
                                                 for sp in ("tr", "va", "te")},
                       "spd_nan_mask_equal_all": all(rep["spd_nan_mask_equal"].values()),
                       "spd_target_defined_frac_test": float(np.mean(~np.isnan(ref.Y["te"][:, 0, 1]))),
                       "first_test_origin": str(ref.origin_times("te")[0]),
                       "last_test_origin": str(ref.origin_times("te")[-1]),
                       "target_mean": float(yt.mean()), "target_std": float(yt.std(ddof=1))},
           "drops_first_pass": rep["drops_first_pass"]}, P.ver(lane))
    return sets


# ── tune ──────────────────────────────────────────────────────────────────────

def mode_tune(raw, a, P: Paths):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    best = jload(P.params, {})
    storage = f"sqlite:///{P.db}"
    for lane in a.lanes:
        sets = None
        for res in a.resolutions:
            key = f"{res}min_{lane}"
            try:
                n_done = len(optuna.load_study(study_name=f"cpt_{P.tag}_{key}", storage=storage).trials)
            except KeyError:
                n_done = 0
            seed = (int(hashlib.sha256(key.encode()).hexdigest(), 16) + a.tune_seed + 7919 * n_done) % 2 ** 31
            study = optuna.create_study(study_name=f"cpt_{P.tag}_{key}", storage=storage, load_if_exists=True,
                                        direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed),
                                        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=5))
            remaining = a.trials - len([t for t in study.trials if t.state.is_finished()])
            if remaining > 0:
                sets = sets or datasets(raw, lane, P)
                ds = sets[res]

                def objective(trial):
                    cfg = Cfg(hidden=trial.suggest_categorical("hidden", [96, 128, 192, 256, 320]),
                              n_layers=trial.suggest_int("n_layers", 1, 3),
                              dropout=trial.suggest_float("dropout", 0.10, 0.50, step=0.05),
                              lr=trial.suggest_float("lr", 1e-4, 1e-2, log=True),
                              batch_size=trial.suggest_categorical("batch_size", [128, 256, 512]),
                              weight_decay=1e-4, bidirectional=True, patience=a.tune_patience, seed=a.tune_seed)
                    trial.set_user_attr("epochs", a.tune_epochs)
                    trial.set_user_attr("patience", a.tune_patience)
                    return fit(ds, cfg, trial=trial, max_epochs=a.tune_epochs)["best_val_loss"]

                print(f"[tune] {key}: {remaining} trials por hacer", flush=True)
                study.optimize(objective, n_trials=remaining, catch=(RuntimeError,))
            done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
            if not done:
                continue
            bt = study.best_trial
            best[key] = {**bt.params, "bidirectional": True, "_best_val_loss": bt.value, "_n_complete": len(done),
                         "_n_pruned": sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials),
                         "_epochs": bt.user_attrs.get("epochs"), "_patience": bt.user_attrs.get("patience")}
            jdump(best, P.params)
            print(f"[tune] {key}: {best[key]}", flush=True)


# ── controlled / best ─────────────────────────────────────────────────────────

def mode_train(raw, a, P: Paths, mode: str):
    rows = jload(P.out[mode], [])
    done = {(r["resolution_min"], r["lane"], r["seed"]) for r in rows}
    params = jload(P.params, {})
    P.preds.mkdir(exist_ok=True)
    for lane in a.lanes:
        sets = None
        for res in a.resolutions:
            for seed in a.seeds:
                if (res, lane, seed) in done:
                    continue
                if mode == "controlled":
                    cfg = Cfg(**CONTROLLED, seed=seed)
                else:
                    key = f"{res}min_{lane}"
                    if key not in params:
                        sys.exit(f"Faltan parámetros para {key}: ejecuta --mode tune")
                    p = {k: v for k, v in params[key].items() if not k.startswith("_")}
                    cfg = Cfg(**{**CONTROLLED, **p}, seed=seed)
                    for r in rows:                      # no mezclar parámetros distintos
                        if r["resolution_min"] == res and r["lane"] == lane and any(r.get(k) != v for k, v in p.items()):
                            sys.exit(f"{P.out[mode]} tiene runs de {key} con otros parámetros: renómbralo")
                if a.epochs:
                    cfg.epochs = a.epochs
                sets = sets or datasets(raw, lane, P)
                ds = sets[res]
                try:
                    r = fit(ds, cfg)
                except RuntimeError as exc:
                    print(f"[{mode}] {res}min/{lane}/s{seed}: ERROR {exc}", file=sys.stderr, flush=True)
                    continue
                yp = predict(r["model"], ds, "te")
                m = metrics_arrays(ds.Y["te"], yp, ds.horizons)[0]
                print(f"[{mode}] {res}min/{lane}/s{seed}: MAE={m['mae_int']:.4f} R2={m['r2_int']:.4f} "
                      f"({r['train_seconds']}s, ep {r['best_epoch']})", flush=True)
                np.savez_compressed(P.preds / f"{mode}_{res}min_{lane}_s{seed}.npz",
                                    times=ds.origin_times("te").astype("datetime64[s]").astype(np.int64),
                                    y_true=ds.Y["te"][:, 0, :], y_pred=yp[:, 0, :].astype(np.float32))
                yt = ds.Y["te"][:, 0, 0]
                rows.append({"experiment": LABEL[mode], "pipeline_version": PIPELINE, "smoke": bool(a.epochs),
                             "resolution_min": res, "lane": lane, "seed": seed, "horizon_min": 60,
                             "context_min": 120, "context_steps": ds.context_steps, **cfg.to_dict(),
                             "use_lane_embedding": False,
                             "MAE_int": m["mae_int"], "RMSE_int": m["rmse_int"], "R2_int": m["r2_int"],
                             "WAPE_int": m["wape_int"], "MAE_spd": m["mae_spd"], "RMSE_spd": m["rmse_spd"],
                             "R2_spd": m["r2_spd"], "WAPE_spd": m["wape_spd"], "n_spd_valid": m["n_spd"],
                             "best_epoch": r["best_epoch"], "epochs_trained": r["epochs_trained"],
                             "train_seconds": r["train_seconds"], "best_val_loss": r["best_val_loss"],
                             "n_train": int(len(ds.origins["tr"])), "n_val": int(len(ds.origins["va"])),
                             "n_test": int(len(ds.origins["te"])),
                             "target_stats": {"h60": {"intensity": {"mean": float(yt.mean()), "std": float(yt.std(ddof=1))}}}})
                jdump(rows, P.out[mode])
                done.add((res, lane, seed))


# ── baselines ─────────────────────────────────────────────────────────────────

def mode_baselines(raw, a, P: Paths):
    out = {}
    for lane in LANES:
        ds = datasets(raw, lane, P)[1]
        T, Ttr = ds.origin_times("te"), ds.origin_times("tr")
        y = ds.Y["te"][:, 0, :]
        s1 = lane_1min(raw, lane)
        t0, t1 = ds.times[0], ds.times[-1] + pd.Timedelta(minutes=1)
        grid1 = pd.date_range(t0, t1 - pd.Timedelta(minutes=1), freq="min")
        ct = cpt_targets(s1, grid1)
        q = s1["gem_intensiteit"].reindex(grid1)
        # Persistencia: media de los minutos observados en [T−60, T−1]
        trail = q.rolling(60, min_periods=int(MIN_COVERAGE * 60)).mean()
        pers = trail.reindex(T - pd.Timedelta(minutes=1)).to_numpy()
        sn = ct["int"].reindex(T - pd.Timedelta(days=1)).to_numpy()
        tr = pd.DataFrame({"y": ct["int"].reindex(Ttr).to_numpy(), "dow": Ttr.dayofweek, "h": Ttr.hour})
        slot = tr.groupby(["dow", "h"])["y"].mean()
        ha = slot.reindex(pd.MultiIndex.from_arrays([T.dayofweek, T.hour])).to_numpy()
        ha = np.where(np.isnan(ha), tr["y"].mean(), ha)
        res = {"n_test": int(len(T))}
        for name, p in (("persistence_60", pers), ("seasonal_naive_24h", sn), ("historical_average", ha)):
            ok = ~np.isnan(p)
            yp = np.stack([p, np.full_like(p, np.nan)], -1)[:, None, :]
            mm = metrics_arrays(ds.Y["te"], yp, [60], ok)[0]
            res[name] = {"n": int(ok.sum()), "n_missing_pred": int((~ok).sum()), "MAE_int": mm["mae_int"],
                         "RMSE_int": mm["rmse_int"], "R2_int": mm["r2_int"]}
        out[lane] = res
    out["mean_over_lanes"] = {b: {m: float(np.mean([out[l][b][m] for l in LANES])) for m in ("MAE_int", "RMSE_int", "R2_int")}
                              for b in ("persistence_60", "seasonal_naive_24h", "historical_average")}
    jdump(out, P.base)
    print(json.dumps(out["mean_over_lanes"], indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="datos/station_0011hrl0464ra_raw_clean.csv")
    ap.add_argument("--mode", required=True, choices=["verify", "tune", "controlled", "best", "baselines"])
    ap.add_argument("--tag", default="v4")
    ap.add_argument("--resolutions", type=int, nargs="+", default=RES)
    ap.add_argument("--lanes", nargs="+", default=LANES, choices=LANES)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--tune-epochs", type=int, default=25)
    ap.add_argument("--tune-patience", type=int, default=5)
    ap.add_argument("--tune-seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true", help="Pruebas: etiqueta <tag>_smoke en todas las salidas")
    ap.add_argument("--epochs", type=int, default=None, help="Solo con --smoke")
    a = ap.parse_args()
    if a.epochs and not a.smoke:
        sys.exit("--epochs solo con --smoke")
    P = Paths(a.tag + ("_smoke" if a.smoke else ""))
    raw = load_station_clean(a.data)
    if a.mode == "verify":
        for lane in a.lanes:
            datasets(raw, lane, P)
            print(f"[verify] {lane}: {json.loads(P.ver(lane).read_text())['summary']}", flush=True)
    elif a.mode == "tune":
        mode_tune(raw, a, P)
    elif a.mode == "baselines":
        mode_baselines(raw, a, P)
    else:
        mode_train(raw, a, P, a.mode)
    print("Hecho.")


if __name__ == "__main__":
    main()
