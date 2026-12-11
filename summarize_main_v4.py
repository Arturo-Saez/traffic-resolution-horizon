"""summarize_main_v4.py — Resume los resultados de run_main_v4.py (datos en crudo) (Tablas 5–11 + datos).

Entradas (app/): main_v4_best_params.json, main_v4_{sweep,ablation,iso,baselines}_results.json,
                 main_v4_preds/*.npz, main_v4_data_report.json
Salidas:        summary_main_v4.md, summary_main_v4.json

USO:  python summarize_main_v4.py            (añade --smoke para leer las salidas *_smoke)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

RES = [1, 5, 15, 30, 60]
LANES = ["lane1", "lane2"]


def holm(p: dict) -> dict:
    ks = sorted(p, key=p.get)
    out, prev = {}, 0.0
    for i, k in enumerate(ks):
        prev = max(prev, min(1.0, (len(ks) - i) * p[k]))
        out[k] = prev
    return out


def ms(x, d=3, pct=False):
    x = np.asarray(x, float) * (100 if pct else 1)
    return f"{x.mean():.{d}f} ± {x.std(ddof=1):.{d}f}" if len(x) > 1 else f"{x.mean():.{d}f}"


def metric(row, name, h_idx=0):
    return row["metrics"][h_idx][name]


def subset_metrics(y, p):
    """MAE, NMAE (rango del subconjunto) y R² de intensidad, por horizonte."""
    out = []
    for h in range(y.shape[1]):
        yt, yp = y[:, h, 0], p[:, h, 0]
        mae = np.abs(yt - yp).mean()
        rng = yt.max() - yt.min()
        r2 = 1 - ((yt - yp) ** 2).sum() / ((yt - yt.mean()) ** 2).sum()
        out.append({"mae": mae, "nmae": mae / rng, "r2": r2})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    suf = "_smoke" if a.smoke else ""
    P = lambda m: Path(f"main_v4_{m}_results{suf}.json")
    load = lambda p: json.loads(Path(p).read_text(encoding="utf-8")) if Path(p).exists() else None
    params = load(f"main_v4_best_params{suf}.json") or {}
    sweep, abl, iso, base = (load(P(m)) or [] for m in ("sweep", "ablation", "iso", "baselines"))
    drep = load(f"main_v4_data_report{suf}.json") or {}
    pred_dir = Path(f"main_v4_preds{suf}")
    for rows in (sweep, abl, iso):
        bad = [r for r in rows if r.get("smoke") != a.smoke]
        if bad:
            raise SystemExit("Mezcla de runs smoke y reales en los resultados")
    S, L = {}, ["# Resumen barrido principal (pipeline main_v4)", ""]

    # Tabla 5
    L += ["## Tabla 5 — hiperparámetros ajustados", "", "| Config | H | capas | dropout | lr | batch | val loss | trials (compl./podados) |",
          "|---|---|---|---|---|---|---|---|"]
    for res in RES:
        for lane in LANES:
            p = params.get(f"{res}min_{lane}")
            if p:
                L.append(f"| {res} min/{lane} | {p['hidden']} | {p['n_layers']} | {p['dropout']:.2f} | {p['lr']:.2e} | "
                         f"{p['batch_size']} | {p['_best_val_loss']:.4f} | {p['_n_complete']}/{p['_n_pruned']} |")
    S["params"] = params

    # Tabla 6 (seed 42) y 7 (5 semillas × 2 carriles)
    L += ["", "## Tabla 6 — seed 42, h=1", "", "| Config | NMAE int % | NMAE spd % | NRMSE int % | NRMSE spd % | R² int | R² spd | MAE int |",
          "|---|---|---|---|---|---|---|---|"]
    for res in RES:
        for lane in LANES:
            r = next((x for x in sweep if x["resolution_min"] == res and x["lane"] == lane and x["seed"] == 42), None)
            if r:
                g = lambda k: metric(r, k)
                L.append(f"| {res} min/{lane} | {100*g('nmae_int'):.2f} | {100*g('nmae_spd'):.2f} | {100*g('nrmse_int'):.2f} | "
                         f"{100*g('nrmse_spd'):.2f} | {g('r2_int'):.3f} | {g('r2_spd'):.3f} | {g('mae_int'):.3f} |")
    L += ["", "## Tabla 7 — h=1, media ± SD sobre 5 semillas × 2 carriles", "",
          "| Res | n | MAE int | RMSE int | NMAE int % | NRMSE int % | R² int | n_test (L1/L2) |", "|---|---|---|---|---|---|---|---|"]
    S["table7"] = {}
    for res in RES:
        rr = [x for x in sweep if x["resolution_min"] == res]
        if not rr:
            continue
        col = lambda k: [metric(x, k) for x in rr]
        nte = "/".join(str(next((x["data_report"]["n_te"] for x in rr if x["lane"] == l), "–")) for l in LANES)
        L.append(f"| {res} | {len(rr)} | {ms(col('mae_int'))} | {ms(col('rmse_int'))} | {ms(col('nmae_int'), 2, True)} | "
                 f"{ms(col('nrmse_int'), 2, True)} | {ms(col('r2_int'))} | {nte} |")
        S["table7"][res] = {k: [float(np.mean(col(k))), float(np.std(col(k), ddof=1)) if len(rr) > 1 else 0.0]
                            for k in ("mae_int", "rmse_int", "nmae_int", "nrmse_int", "r2_int")}

    # Tabla 7b — mismas métricas solo en orígenes diurnos (06:00–20:59, hora local).
    # Con datos de 24 h la noche (flujo casi nulo y muy predecible) infla R² y abarata el MAE;
    # esta tabla permite comprobar que las conclusiones no dependen de ello.
    L += ["", "## Tabla 7b — h=1, solo orígenes diurnos (06–21 h), media ± SD", "",
          "| Res | n runs | MAE int | NMAE int % | R² int |", "|---|---|---|---|---|"]
    S["table7_day"] = {}
    for res in RES:
        vals = []
        for f in sorted(pred_dir.glob(f"sweep_full_{res}min_*_s*.npz")):
            z = np.load(f)
            hrs = (z["times"].astype("datetime64[s]").astype("datetime64[h]").astype(np.int64) % 24)
            day = (hrs >= 6) & (hrs < 21)
            vals.append(subset_metrics(z["y_true"][day], z["y_pred"][day])[0])
        if vals:
            L.append(f"| {res} | {len(vals)} | {ms([v['mae'] for v in vals])} | {ms([v['nmae'] for v in vals], 2, True)} | "
                     f"{ms([v['r2'] for v in vals])} |")
            S["table7_day"][res] = {k: float(np.mean([v[k] for v in vals])) for k in ("mae", "nmae", "r2")}

    # Tabla 8 — modelo vs baselines sobre el MISMO subconjunto (orígenes con seasonal naïve disponible)
    L += ["", "## Tabla 8 — NMAE int (%) modelo vs baselines, mismo subconjunto de test", "",
          "| Config | h | n | BiLSTM-Att (5 semillas) | Persistencia | Seasonal naïve | Media histórica |", "|---|---|---|---|---|---|---|"]
    S["table8"] = []
    for res in RES:
        for lane in LANES:
            fb = pred_dir / f"baselines_step_{res}min_{lane}.npz"
            fm = sorted(pred_dir.glob(f"sweep_full_{res}min_{lane}_s*.npz"))
            if not fb.exists() or not fm:
                continue
            b = np.load(fb)
            ok = ~np.isnan(b["seasonal_naive"]).any(axis=(1, 2))
            y = b["y_true"][ok]
            mods = []
            for f in fm:
                z = np.load(f)
                assert np.array_equal(z["times"], b["times"]), f"orígenes distintos: {f}"
                mods.append(subset_metrics(y, z["y_pred"][ok]))
            bl = {k: subset_metrics(y, b[k][ok]) for k in ("persistence", "seasonal_naive", "historical_average")}
            for hi, h in enumerate([1, 3, 6]):
                mm = [100 * m[hi]["nmae"] for m in mods]
                row = {"res": res, "lane": lane, "h": h, "n": int(ok.sum()), "model": [float(np.mean(mm)), float(np.std(mm, ddof=1)) if len(mm) > 1 else 0.0],
                       **{k: 100 * v[hi]["nmae"] for k, v in bl.items()}}
                S["table8"].append(row)
                L.append(f"| {res} min/{lane} | {h} | {row['n']} | {ms(mm, 2)} | {row['persistence']:.2f} | "
                         f"{row['seasonal_naive']:.2f} | {row['historical_average']:.2f} |")

    # Tablas 9–10 — ablación (full = runs del sweep con las mismas semillas)
    L += ["", "## Tabla 9 — ablación, NMAE int (%) h=1, media ± SD (5 semillas)", "",
          "| Res | Lane | Persistencia | Full | Sin atención | Unidireccional |", "|---|---|---|---|---|---|"]
    tests, rows10 = {}, {}
    for res in RES:
        for lane in LANES:
            full = {x["seed"]: metric(x, "nmae_int") for x in sweep if x["resolution_min"] == res and x["lane"] == lane}
            var = {v: {x["seed"]: metric(x, "nmae_int") for x in abl if x["resolution_min"] == res and x["lane"] == lane and x["variant"] == v}
                   for v in ("no_attention", "unidirectional")}
            per = next((b["metrics_available"][0]["nmae_int"] for b in base if b["kind"] == "step" and b["baseline"] == "persistence"
                        and b["resolution_min"] == res and b["lane"] == lane), float("nan"))
            if not full:
                continue
            cell = lambda d: ms(list(d.values()), 2, True) if d else "–"
            L.append(f"| {res} | {lane} | {100*per:.2f} | {cell(full)} | {cell(var['no_attention'])} | {cell(var['unidirectional'])} |")
            for v, d in var.items():
                seeds = sorted(set(full) & set(d))
                if len(seeds) < 3:
                    continue
                diff = np.array([full[s] - d[s] for s in seeds]) * 100
                t, p = stats.ttest_1samp(diff, 0.0)
                ci = stats.t.interval(0.95, len(diff) - 1, loc=diff.mean(), scale=diff.std(ddof=1) / np.sqrt(len(diff)))
                k = f"{res}min_{lane}_{v}"
                tests[k] = float(p)
                rows10[k] = {"n": len(diff), "delta": float(diff.mean()), "ci95": [float(ci[0]), float(ci[1])],
                             "t": float(t), "p": float(p), "dz": float(diff.mean() / diff.std(ddof=1))}
    adj = holm(tests)
    for k in rows10:
        rows10[k]["p_holm"] = adj[k]
        rows10[k]["p_bonf"] = min(1.0, tests[k] * len(tests))
    L += ["", f"## Tabla 10 — t pareado full − variante (n=5), Holm y Bonferroni sobre {len(tests)} comparaciones", "",
          "| Comparación | ΔNMAE (pp) | IC95 | t | p | p Holm | d_z |", "|---|---|---|---|---|---|---|"]
    for k, v in rows10.items():
        L.append(f"| {k} | {v['delta']:+.3f} | [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}] | {v['t']:+.2f} | {v['p']:.3f} | "
                 f"{v['p_holm']:.3f} | {v['dz']:+.2f} |")
    S["table10"] = rows10

    # Tabla 11 — iso-horizonte
    L += ["", "## Tabla 11 — iso-horizonte (60 min físicos, contexto 120 min), media ± SD (5 semillas × 2 carriles)", "",
          "| Res | h (pasos) | n | MAE int | RMSE int | R² int | WAPE int % |", "|---|---|---|---|---|---|---|"]
    S["table11"] = {}
    for res in RES:
        rr = [x for x in iso if x["resolution_min"] == res]
        if not rr:
            continue
        col = lambda k: [metric(x, k) for x in rr]
        L.append(f"| {res} | {rr[0]['horizons'][0]} | {len(rr)} | {ms(col('mae_int'))} | {ms(col('rmse_int'))} | "
                 f"{ms(col('r2_int'))} | {ms(col('wape_int'), 2, True)} |")
        S["table11"][res] = {k: float(np.mean(col(k))) for k in ("mae_int", "rmse_int", "r2_int", "wape_int")}

    # Contabilidad de datos
    if drep:
        L += ["", "## Contabilidad de datos (rejilla, imputación y exclusiones)", "",
              "| Config | bins | NaN brutos | flujo 0 | imputados | ctx incompleto | G1 | G2 | target | train (usado/total) | val | test |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for k, r in drep.items():
            L.append(f"| {k} | {r['grid_bins']} | {r['raw_nan_bins']} | {r['zero_flow_bins']} | {r['imputed_bins']} | "
                     f"{r['drop_context']} | {r['drop_G1']} | {r['drop_G2']} | {r['drop_target']} | "
                     f"{r['n_tr']}/{r['n_tr_all']} | {r['n_va']}/{r['n_va_all']} | {r['n_te']} |")
    S["data_report"] = drep

    Path(f"summary_main_v4{suf}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    Path(f"summary_main_v4{suf}.json").write_text(json.dumps(S, indent=2, default=float), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
