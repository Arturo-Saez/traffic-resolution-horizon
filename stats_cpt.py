"""stats_cpt.py — Análisis estadístico reproducible del experimento CPT.

Sustituye a los cálculos hechos "a mano" que alimentaban el artículo
(p. ej. "all pairwise Wilcoxon p > 0.10", "variance grows 1.9×", "70×").

Unidad de análisis
    PRIMARIO (v4.1, revisión del director): media de los dos carriles por
    semilla, n = 15. Los dos carriles comparten detector y periodo de test,
    así que los 30 runs NO son 30 unidades independientes; el análisis con
    n = 30 pares (carril, semilla) queda como sensibilidad descriptiva.
    Alcance: la variabilidad que capturan estos tests es la del entrenamiento
    (semillas) sobre un test FIJO; la incertidumbre por muestreo de orígenes
    la cubre el análisis Diebold–Mariano (complementario).

Contenido
    1. Descriptivos por resolución (controlled y best).
    2. Friedman (ómnibus) + Wilcoxon pareado entre las 10 parejas de
       resoluciones, corrección de Holm.
    3. TOST (equivalencia) pareado con margen ±Δ (veh/min) — intersección-unión:
       "todas equivalentes" solo si cada pareja lo es.
    3b. Tabla de equivalencia n = 15 (función `equivalence`): 6 pares 1–30 min
       con Δ, IC90, IC95, p_TOST y p_TOST Holm (6); 4 pares con 60 min con Δ,
       IC95, t pareado y Holm (4). Sensibilidades: n = 30 y TOST de Welch sin
       emparejar por semilla (la semilla no vincula causalmente resoluciones).
    4. Best vs Controlled por resolución: Wilcoxon pareado + Holm (5 tests).
    5. Dispersión entre semillas: ratio de varianzas y Brown–Forsythe.
    6. Tiempo de entrenamiento por resolución.
    7. (Opcional, si existen predicciones por timestamp) Diebold–Mariano por
       carril sobre el error absoluto del ensemble de semillas en cada origen,
       con varianza HAC (Newey–West) y corrección de Harvey, + Holm.
       Protocolo (punto 3 de la revisión):
         · ensemble = media de las predicciones de las 15 semillas en cada origen;
         · los orígenes de test son idénticos en las 5 resoluciones (assert);
         · pérdida absoluta, d_t = |e_a,t| − |e_b,t| (a = resolución más fina);
         · varianza de largo plazo Newey–West (Bartlett), 24 retardos = 1 día de
           orígenes horarios; Harvey et al. (1997) con h = 1 (los targets de
           orígenes consecutivos no se solapan);
         · Holm sobre los 10 pares dentro de cada carril.
       Sensibilidad (`dm_sensitivity`): retardos 9 (regla 4(n/100)^{2/9}), 24, 48
       y 168 (una semana); versión "gap-aware" que coloca d_t sobre la rejilla
       horaria y solo usa pares de orígenes separados exactamente k horas; y
       Holm conjunto sobre los 20 tests de ambos carriles.

USO
    python stats_cpt.py --controlled cpt_controlled_v3_results.json \
                        --best cpt_best_v3_results.json \
                        --preds cpt_v3_preds --margin 0.10 --tag v3
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from scipy import stats

RES = [1, 5, 15, 30, 60]


# ── utilidades ────────────────────────────────────────────────────────────────

def holm(pvals: dict) -> dict:
    """Holm–Bonferroni step-down; devuelve p ajustados (monótonos)."""
    keys = sorted(pvals, key=lambda k: pvals[k])
    m, prev, out = len(keys), 0.0, {}
    for i, k in enumerate(keys):
        prev = max(prev, min(1.0, (m - i) * pvals[k]))
        out[k] = prev
    return out


def load(path: str | None) -> dict:
    if not path or not Path(path).exists():
        return {}
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    out: dict = {}
    for r in rows:
        key = (r["resolution_min"], r["lane"], r["seed"])
        if key in out:
            raise ValueError(f"Run duplicado en {path}: {key}")
        out[key] = r
    return out


def matrix(runs: dict, metric: str) -> tuple[dict, list]:
    """{res: vector} alineado por (lane, seed) comunes a todas las resoluciones."""
    pairs = sorted({(l, s) for (_, l, s) in runs})
    pairs = [p for p in pairs if all((r, *p) in runs for r in RES)]
    return {r: np.array([runs[(r, *p)][metric] for p in pairs]) for r in RES}, pairs


def lane_avg(vec: np.ndarray, pairs: list) -> np.ndarray:
    seeds = sorted({s for _, s in pairs})
    idx = {p: i for i, p in enumerate(pairs)}
    return np.array([np.mean([vec[idx[(l, s)]] for (l, ss) in pairs if ss == s]) for s in seeds])


def wilcoxon_p(a: np.ndarray, b: np.ndarray) -> float:
    d = a - b
    if np.allclose(d, 0):
        return 1.0
    return float(stats.wilcoxon(a, b).pvalue)


def tost_paired(d: np.ndarray, margin: float, alpha: float = 0.05) -> dict:
    n, m, sd = len(d), d.mean(), d.std(ddof=1)
    se = sd / np.sqrt(n)
    p_low = 1 - stats.t.cdf((m + margin) / se, n - 1)
    p_up = stats.t.cdf((m - margin) / se, n - 1)
    tcrit = stats.t.ppf(1 - alpha, n - 1)
    return {"mean_diff": m, "ci90": [m - tcrit * se, m + tcrit * se],
            "p_tost": float(max(p_low, p_up)), "equivalent": bool(max(p_low, p_up) < alpha)}


def welch_tost(x: np.ndarray, y: np.ndarray, margin: float, alpha: float = 0.05) -> dict:
    """TOST de dos muestras independientes (Welch) sobre mean(x) − mean(y)."""
    nx, ny = len(x), len(y)
    vx, vy = x.var(ddof=1) / nx, y.var(ddof=1) / ny
    se = np.sqrt(vx + vy)
    df = (vx + vy) ** 2 / (vx ** 2 / (nx - 1) + vy ** 2 / (ny - 1))
    m = x.mean() - y.mean()
    p_low = 1 - stats.t.cdf((m + margin) / se, df)
    p_up = stats.t.cdf((m - margin) / se, df)
    tcrit = stats.t.ppf(1 - alpha, df)
    return {"mean_diff": float(m), "ci90": [float(m - tcrit * se), float(m + tcrit * se)], "df": float(df),
            "p_tost": float(max(p_low, p_up)), "equivalent": bool(max(p_low, p_up) < alpha)}


def paired_ci(d: np.ndarray, level: float) -> list:
    n, m, se = len(d), d.mean(), d.std(ddof=1) / np.sqrt(len(d))
    tc = stats.t.ppf(0.5 + level / 2, n - 1)
    return [float(m - tc * se), float(m + tc * se)]


DM_MARGIN = 0.10   # se sobrescribe desde --margin


def _hac_equiv(dbar: float, se: float, n: int, alpha: float = 0.05) -> dict:
    """IC90 HAC de la diferencia media de pérdida y TOST a nivel de origen (±DM_MARGIN)."""
    tc = stats.t.ppf(1 - alpha, n - 1)
    p_low = 1 - stats.t.cdf((dbar + DM_MARGIN) / se, n - 1)
    p_up = stats.t.cdf((dbar - DM_MARGIN) / se, n - 1)
    return {"se_hac": float(se), "ci90": [float(dbar - tc * se), float(dbar + tc * se)],
            "p_tost": float(max(p_low, p_up)), "equivalent": bool(max(p_low, p_up) < alpha)}


def dm_gap_aware(e1: np.ndarray, e2: np.ndarray, times: np.ndarray, lag: int) -> dict:
    """DM con autocovarianzas calculadas sobre la rejilla horaria real.

    Los orígenes de test tienen huecos (datos ausentes, cambio de hora); la
    versión estándar trata la serie como contigua. Aquí γ_k usa solo pares de
    orígenes separados exactamente k horas (estimador de series con
    observaciones ausentes, divisor n = número de orígenes observados).
    """
    d = np.abs(e1) - np.abs(e2)
    n, dbar = len(d), d.mean()
    idx = ((times - times[0]) // 3600).astype(np.int64)
    g = np.full(idx[-1] + 1, np.nan)
    g[idx] = d - dbar
    obs = ~np.isnan(g)
    z = np.where(obs, g, 0.0)
    gamma = [float(np.dot(z[k:], z[:len(z) - k])) / n for k in range(lag + 1)]
    var = gamma[0] + 2 * sum((1 - k / (lag + 1)) * gamma[k] for k in range(1, lag + 1))
    dm = dbar / np.sqrt(var / n)
    corr = np.sqrt((n + 1 - 2 + 0) / n)          # Harvey con h = 1
    stat = dm * corr
    p = 2 * (1 - stats.t.cdf(abs(stat), n - 1))
    out = {"mean_loss_diff": float(dbar), "dm_stat": float(stat), "p": float(p), "n": int(n),
           "n_grid": int(len(g)), "n_gaps": int((np.diff(idx) > 1).sum())}
    out.update(_hac_equiv(dbar, np.sqrt(var / n) / corr, n))
    return out


def diebold_mariano(e1: np.ndarray, e2: np.ndarray, lag: int) -> dict:
    """DM con pérdida |e|, varianza Newey–West y corrección de Harvey et al. (1997)."""
    d = np.abs(e1) - np.abs(e2)
    n, dbar = len(d), d.mean()
    dc = d - dbar
    gamma = [np.dot(dc[k:], dc[:n - k]) / n for k in range(lag + 1)]
    var = gamma[0] + 2 * sum((1 - k / (lag + 1)) * gamma[k] for k in range(1, lag + 1))
    dm = dbar / np.sqrt(var / n)
    h = 1  # un único horizonte (60 min) por origen
    corr = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = dm * corr
    p = 2 * (1 - stats.t.cdf(abs(stat), n - 1))
    out = {"mean_loss_diff": float(dbar), "dm_stat": float(stat), "p": float(p), "n": int(n)}
    out.update(_hac_equiv(dbar, np.sqrt(var / n) / corr, n))
    return out


# ── análisis ──────────────────────────────────────────────────────────────────

def _ensembles(pred_dir: Path, mode: str) -> dict:
    by: dict = {}
    for f in pred_dir.glob(f"{mode}_*min_*_s*.npz"):
        _, res, lane, seed = f.stem.split("_")
        by.setdefault(lane, {}).setdefault(int(res.replace("min", "")), []).append(np.load(f))
    out = {}
    for lane, d in by.items():
        if set(d) != set(RES):
            continue
        t0 = d[RES[0]][0]["times"]
        ens = {}
        for r in RES:
            for z in d[r]:
                assert np.array_equal(z["times"], t0), f"timestamps distintos en {lane}/{r}"
            ens[r] = np.mean([z["y_pred"][:, 0] for z in d[r]], axis=0) - d[r][0]["y_true"][:, 0]
        out[lane] = (t0.astype(np.int64), ens)
    return out


def dm_sensitivity(pred_dir: Path, mode: str, lags: list, ref_lag: int) -> dict:
    """¿Cambian las conclusiones (pares significativos tras Holm) con el retardo,
    con el tratamiento de huecos o con Holm conjunto sobre los dos carriles?"""
    E = _ensembles(pred_dir, mode)
    if not E:
        return {}
    pairs = [f"{a}-{b}" for a, b in itertools.combinations(RES, 2)]
    out: dict = {"lags": lags, "ref_lag": ref_lag, "variants": {}}
    for variant in ("contiguous", "gap_aware"):
        for lag in lags:
            raw = {}
            for lane, (t, ens) in E.items():
                for a, b in itertools.combinations(RES, 2):
                    k = f"{a}-{b}"
                    r = (diebold_mariano(ens[a], ens[b], lag) if variant == "contiguous"
                         else dm_gap_aware(ens[a], ens[b], t, lag))
                    raw[(lane, k)] = r
            per_lane = {}
            for lane in E:
                h = holm({k: raw[(lane, k)]["p"] for k in pairs})
                per_lane[lane] = {k: {"dm_stat": raw[(lane, k)]["dm_stat"], "p": raw[(lane, k)]["p"],
                                      "p_holm": h[k]} for k in pairs}
            hj = holm({f"{l}|{k}": raw[(l, k)]["p"] for l in E for k in pairs})
            out["variants"][f"{variant}_lag{lag}"] = {
                "per_lane": per_lane,
                "sig_holm_lane": {l: sorted(k for k in pairs if per_lane[l][k]["p_holm"] < 0.05) for l in E},
                "sig_holm_joint20": {l: sorted(k for k in pairs if hj[f"{l}|{k}"] < 0.05) for l in E},
                "max_p_holm_60": max(per_lane[l][k]["p_holm"] for l in E for k in pairs if "60" in k)}
    ref = out["variants"][f"contiguous_lag{ref_lag}"]["sig_holm_lane"]
    changes = {}
    for name, v in out["variants"].items():
        for key in ("sig_holm_lane", "sig_holm_joint20"):
            for l in E:
                diff = sorted(set(v[key][l]) ^ set(ref[l]))
                if diff:
                    changes[f"{name}/{key}/{l}"] = diff
    out["changes_vs_reference"] = changes
    out["sixty_always_sig"] = all(v["max_p_holm_60"] < 0.05 for v in out["variants"].values())
    out["sixty_max_p_holm_any_variant"] = max(v["max_p_holm_60"] for v in out["variants"].values())
    out["gap_info"] = {l: {"n": int(len(t)), "n_gaps": int((np.diff(t) > 3600).sum()),
                           "max_gap_h": int(np.diff(t).max() // 3600)} for l, (t, _) in E.items()}
    return out


def descriptives(runs: dict) -> dict:
    out = {}
    for r in RES:
        rr = [v for (res, _, _), v in runs.items() if res == r]
        if not rr:
            continue
        d = {"n_runs": len(rr)}
        for m in ("MAE_int", "RMSE_int", "R2_int", "WAPE_int", "train_seconds"):
            x = np.array([v[m] for v in rr], dtype=float)
            d[m] = {"mean": x.mean(), "sd": x.std(ddof=1)}
        for lane in sorted({v["lane"] for v in rr}):
            x = np.array([v["MAE_int"] for v in rr if v["lane"] == lane])
            d[f"MAE_int_{lane}"] = {"mean": x.mean(), "sd": x.std(ddof=1), "n": len(x)}
        d["n_test"] = sorted({v["n_test"] for v in rr})
        d["n_train"] = sorted({v["n_train"] for v in rr})
        out[r] = d
    return out


def between_resolutions(runs: dict, margin: float) -> dict:
    M, pairs = matrix(runs, "MAE_int")
    out: dict = {"n_pairs": len(pairs)}
    out["friedman_p"] = float(stats.friedmanchisquare(*[M[r] for r in RES]).pvalue)
    Ml = {r: lane_avg(M[r], pairs) for r in RES}
    out["friedman_p_laneavg"] = float(stats.friedmanchisquare(*[Ml[r] for r in RES]).pvalue)

    raw, raw_l, lanes_p = {}, {}, {}
    rows = {}
    for a, b in itertools.combinations(RES, 2):
        k = f"{a}-{b}"
        raw[k] = wilcoxon_p(M[a], M[b])
        raw_l[k] = wilcoxon_p(Ml[a], Ml[b])
        rows[k] = {"mean_diff": float((M[a] - M[b]).mean()),
                   "tost_n30": tost_paired(M[a] - M[b], margin),
                   "tost_laneavg_n15": tost_paired(Ml[a] - Ml[b], margin)}
        for lane in sorted({l for l, _ in pairs}):
            sel = [i for i, (l, _) in enumerate(pairs) if l == lane]
            lanes_p.setdefault(lane, {})[k] = wilcoxon_p(M[a][sel], M[b][sel])
    adj, adj_l = holm(raw), holm(raw_l)
    for k in rows:
        rows[k].update({"p_wilcoxon_n30": raw[k], "p_holm_n30": adj[k],
                        "p_wilcoxon_laneavg": raw_l[k], "p_holm_laneavg": adj_l[k]})
    for lane, d in lanes_p.items():
        h = holm(d)
        for k in rows:
            rows[k][f"p_{lane}"] = d[k]
            rows[k][f"p_holm_{lane}"] = h[k]
    out["pairs"] = rows
    out["all_equivalent_n30"] = all(v["tost_n30"]["equivalent"] for v in rows.values())
    out["all_equivalent_laneavg"] = all(v["tost_laneavg_n15"]["equivalent"] for v in rows.values())
    out["min_raw_p_n30"] = min(raw.values())
    out["any_holm_sig_n30"] = any(v < 0.05 for v in adj.values())
    out["any_holm_sig_laneavg"] = any(v < 0.05 for v in adj_l.values())
    return out


def equivalence(runs: dict, margin: float) -> dict:
    """Análisis inferencial PRIMARIO (n = 15, media de carriles por semilla).

    Diferencias definidas como MAE(fila) − MAE(columna) con la resolución más
    fina primero en los pares 1–30 min, y MAE(60) − MAE(r) en los pares con 60
    (positivo = penalización de 60 min).
    """
    M, pairs = matrix(runs, "MAE_int")
    Ml = {r: lane_avg(M[r], pairs) for r in RES}
    fine = [r for r in RES if r != 60]
    eq, raw = {}, {}
    for a, b in itertools.combinations(fine, 2):
        k = f"{a}-{b}"
        d = Ml[a] - Ml[b]
        t = tost_paired(d, margin)
        raw[k] = t["p_tost"]
        eq[k] = {"n": len(d), "mean_a": float(Ml[a].mean()), "mean_b": float(Ml[b].mean()),
                 "mean_diff": float(d.mean()), "sd_diff": float(d.std(ddof=1)),
                 "ci90": [float(x) for x in t["ci90"]], "ci95": paired_ci(d, 0.95),
                 "p_tost": t["p_tost"], "equivalent": t["equivalent"],
                 "sens_n30": tost_paired(M[a] - M[b], margin),
                 "sens_welch_n15": welch_tost(Ml[a], Ml[b], margin)}
    adj = holm(raw)
    for k in eq:
        eq[k]["p_tost_holm"] = adj[k]
        eq[k]["equivalent_holm"] = bool(adj[k] < 0.05)
    pen, rawp = {}, {}
    for r in fine:
        k = f"60-{r}"
        d = Ml[60] - Ml[r]
        rawp[k] = float(stats.ttest_rel(Ml[60], Ml[r]).pvalue)
        t = tost_paired(d, margin)
        pen[k] = {"n": len(d), "mean_diff": float(d.mean()), "sd_diff": float(d.std(ddof=1)),
                  "pct_vs_finer": float(100 * d.mean() / Ml[r].mean()),
                  "ci95": paired_ci(d, 0.95), "ci90": [float(x) for x in t["ci90"]],
                  "p_t": rawp[k], "p_tost": t["p_tost"], "equivalent": t["equivalent"],
                  "sens_n30_ci95": paired_ci(M[60] - M[r], 0.95),
                  "sens_welch_n15": welch_tost(Ml[60], Ml[r], margin)}
    adjp = holm(rawp)
    for k in pen:
        pen[k]["p_t_holm"] = adjp[k]
    return {"unit": "seed (lane-averaged MAE), n = 15", "margin": margin,
            "all_equivalent": all(v["equivalent"] for v in eq.values()),
            "all_equivalent_holm": all(v["equivalent_holm"] for v in eq.values()),
            "all_equivalent_welch": all(v["sens_welch_n15"]["equivalent"] for v in eq.values()),
            "all_equivalent_n30": all(v["sens_n30"]["equivalent"] for v in eq.values()),
            "max_abs_ci90_bound": float(max(max(abs(x) for x in v["ci90"]) for v in eq.values())),
            "fine_pairs": eq, "sixty_pairs": pen,
            "any_sixty_equivalent": any(v["equivalent"] for v in pen.values())}


def tuning(ctrl: dict, best: dict) -> dict:
    raw, rows = {}, {}
    for r in RES:
        keys = sorted(k for k in ctrl if k[0] == r and k in best)
        if not keys:
            continue
        c = np.array([ctrl[k]["MAE_int"] for k in keys])
        b = np.array([best[k]["MAE_int"] for k in keys])
        raw[r] = wilcoxon_p(b, c)
        rows[r] = {"n": len(keys), "ctrl_mean": c.mean(), "best_mean": b.mean(),
                   "delta": float((b - c).mean()), "delta_pct": float(100 * (b.mean() - c.mean()) / c.mean())}
    adj = holm(raw)
    for r in rows:
        rows[r].update({"p_wilcoxon": raw[r], "p_holm": adj[r]})
    return rows


def dispersion(runs: dict) -> dict:
    M, _ = matrix(runs, "MAE_int")
    v1 = M[1].var(ddof=1)
    out = {r: {"sd": float(M[r].std(ddof=1)), "var_ratio_vs_1min": float(M[r].var(ddof=1) / v1)} for r in RES}
    out["brown_forsythe_p"] = float(stats.levene(*[M[r] for r in RES], center="median").pvalue)
    t = {r: np.mean([v["train_seconds"] for (res, _, _), v in runs.items() if res == r]) for r in RES}
    out["train_seconds_mean"] = t
    out["train_time_ratio_max_min"] = float(max(t.values()) / min(t.values()))
    return out


def origin_level(pred_dir: Path, mode: str, lag: int) -> dict:
    files = list(pred_dir.glob(f"{mode}_*min_*_s*.npz"))
    if not files:
        return {}
    by: dict = {}
    for f in files:
        _, res, lane, seed = f.stem.split("_")
        z = np.load(f)
        by.setdefault(lane, {}).setdefault(int(res.replace("min", "")), []).append(z)
    out = {}
    for lane, d in by.items():
        if set(d) != set(RES):
            continue
        t0 = d[RES[0]][0]["times"]
        ens = {}
        for r in RES:
            for z in d[r]:
                assert np.array_equal(z["times"], t0), f"timestamps distintos en {lane}/{r}"
            ytrue = d[r][0]["y_true"][:, 0]
            ens[r] = np.mean([z["y_pred"][:, 0] for z in d[r]], axis=0) - ytrue
        raw = {f"{a}-{b}": diebold_mariano(ens[a], ens[b], lag) for a, b in itertools.combinations(RES, 2)}
        adj = holm({k: v["p"] for k, v in raw.items()})
        for k in raw:
            raw[k]["p_holm"] = adj[k]
        fine = [k for k in raw if "60" not in k]
        out[lane] = {"n_seeds": {r: len(d[r]) for r in RES},
                     "ensemble_MAE": {r: float(np.abs(ens[r]).mean()) for r in RES},
                     "dm": raw,
                     "fine_all_equivalent": all(raw[k]["equivalent"] for k in fine),
                     "fine_max_abs_ci90": float(max(max(abs(x) for x in raw[k]["ci90"]) for k in fine)),
                     "fine_max_abs_diff": float(max(abs(raw[k]["mean_loss_diff"]) for k in fine)),
                     "sixty_any_equivalent": any(raw[k]["equivalent"] for k in raw if "60" in k)}
    return out


# ── informe ───────────────────────────────────────────────────────────────────

def markdown(res: dict, margin: float) -> str:
    L = ["# Estadística CPT", ""]
    d = res["descriptives_controlled"]
    L += ["## Descriptivos (MAE_int, veh/min, media ± SD sobre runs)", "",
          "| Res | n | Controlled | Best | n_test | n_train |", "|---|---|---|---|---|---|"]
    for r in RES:
        if r not in d:
            continue
        b = res["descriptives_best"].get(r)
        bs = f"{b['MAE_int']['mean']:.4f} ± {b['MAE_int']['sd']:.4f}" if b else "—"
        L.append(f"| {r} | {d[r]['n_runs']} | {d[r]['MAE_int']['mean']:.4f} ± {d[r]['MAE_int']['sd']:.4f} | "
                 f"{bs} | {d[r]['n_test']} | {d[r]['n_train']} |")
    br = res["between_resolutions_controlled"]
    L += ["", f"## Entre resoluciones (controlled) — n pares = {br['n_pairs']}", "",
          f"Friedman p = {br['friedman_p']:.3f} (n=30); {br['friedman_p_laneavg']:.3f} (media por semilla, n=15).", "",
          f"| Par | ΔMAE | p (n=30) | p Holm | p (n=15) | p Holm | TOST ±{margin} n=30 | TOST n=15 |",
          "|---|---|---|---|---|---|---|---|"]
    for k, v in br["pairs"].items():
        L.append(f"| {k} | {v['mean_diff']:+.4f} | {v['p_wilcoxon_n30']:.3f} | {v['p_holm_n30']:.3f} | "
                 f"{v['p_wilcoxon_laneavg']:.3f} | {v['p_holm_laneavg']:.3f} | "
                 f"{v['tost_n30']['p_tost']:.3f} | {v['tost_laneavg_n15']['p_tost']:.3f} |")
    L += ["", f"Mínimo p sin corregir (n=30): {br['min_raw_p_n30']:.3f}. "
          f"¿Alguna significativa tras Holm? n=30: {br['any_holm_sig_n30']}; n=15: {br['any_holm_sig_laneavg']}.",
          f"¿Todas equivalentes (±{margin} veh/min)? n=30: {br['all_equivalent_n30']}; n=15: {br['all_equivalent_laneavg']}."]
    eqv = res.get("equivalence_controlled")
    if eqv:
        L += ["", f"## Equivalencia — análisis PRIMARIO ({eqv['unit']}), margen ±{margin}", "",
              "| Par | Δ (a−b) | IC90 | IC95 | p_TOST | p_TOST Holm (6) | Welch p_TOST | n=30 p_TOST |",
              "|---|---|---|---|---|---|---|---|"]
        for k, v in eqv["fine_pairs"].items():
            L.append(f"| {k} | {v['mean_diff']:+.4f} | [{v['ci90'][0]:+.4f}, {v['ci90'][1]:+.4f}] | "
                     f"[{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] | {v['p_tost']:.4f} | {v['p_tost_holm']:.4f} | "
                     f"{v['sens_welch_n15']['p_tost']:.4f} | {v['sens_n30']['p_tost']:.4f} |")
        L += ["", f"¿Todas equivalentes? bruto: {eqv['all_equivalent']}; Holm: {eqv['all_equivalent_holm']}; "
              f"Welch: {eqv['all_equivalent_welch']}; n=30: {eqv['all_equivalent_n30']}. "
              f"Máx |límite IC90| = {eqv['max_abs_ci90_bound']:.4f}.", "",
              "| Par | Δ = MAE60 − MAEr | % | IC95 | p (t pareado) | p Holm (4) | p_TOST |", "|---|---|---|---|---|---|---|"]
        for k, v in eqv["sixty_pairs"].items():
            L.append(f"| {k} | {v['mean_diff']:+.4f} | {v['pct_vs_finer']:+.1f} | "
                     f"[{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] | {v['p_t']:.2g} | {v['p_t_holm']:.2g} | {v['p_tost']:.3f} |")
    if res.get("tuning"):
        L += ["", "## Best vs Controlled (Wilcoxon pareado, Holm sobre 5)", "",
              "| Res | Δ (veh/min) | Δ% | p | p Holm |", "|---|---|---|---|---|"]
        for r, v in res["tuning"].items():
            L.append(f"| {r} | {v['delta']:+.4f} | {v['delta_pct']:+.1f} | {v['p_wilcoxon']:.4f} | {v['p_holm']:.4f} |")
    ds = res["dispersion_controlled"]
    L += ["", "## Dispersión y coste (controlled)", "",
          "Ratio de varianzas vs 1 min: " + ", ".join(f"{r} min {ds[r]['var_ratio_vs_1min']:.2f}" for r in RES),
          f"Brown–Forsythe p = {ds['brown_forsythe_p']:.3f}.",
          "Tiempo medio de entrenamiento (s): " + ", ".join(f"{r}: {ds['train_seconds_mean'][r]:.1f}" for r in RES),
          f"Ratio máx/mín = {ds['train_time_ratio_max_min']:.1f}×."]
    for mode in ("controlled", "best"):
        ol = res.get(f"origin_level_{mode}")
        if ol:
            L += ["", f"## Nivel de origen — Diebold–Mariano ({mode}, ensemble de semillas)", ""]
            for lane, v in ol.items():
                L.append(f"**{lane}** MAE del ensemble: " + ", ".join(f"{r}: {v['ensemble_MAE'][r]:.4f}" for r in RES))
                L.append("")
                L.append(f"| Par | Δ|e| | DM | p | p Holm | IC90 HAC | p_TOST ±{margin} |")
                L.append("|---|---|---|---|---|---|---|")
                for k, t in v["dm"].items():
                    ci = t.get("ci90", [float("nan")] * 2)
                    L.append(f"| {k} | {t['mean_loss_diff']:+.4f} | {t['dm_stat']:+.2f} | {t['p']:.3f} | {t['p_holm']:.3f} | "
                             f"[{ci[0]:+.4f}, {ci[1]:+.4f}] | {t.get('p_tost', float('nan')):.4f} |")
                if "fine_all_equivalent" in v:
                    L.append("")
                    L.append(f"1–30 min, equivalencia a nivel de origen: {v['fine_all_equivalent']} "
                             f"(máx |Δ| = {v['fine_max_abs_diff']:.4f}; máx |límite IC90| = {v['fine_max_abs_ci90']:.4f}); "
                             f"¿algún par con 60 equivalente? {v['sixty_any_equivalent']}.")
                L.append("")
    sens = res.get("dm_sensitivity_controlled")
    if sens:
        L += ["", "## Sensibilidad Diebold–Mariano (controlled)", "",
              "Huecos en la serie de orígenes de test: " + "; ".join(
                  f"{l}: n={g['n']}, huecos={g['n_gaps']}, máx {g['max_gap_h']} h" for l, g in sens["gap_info"].items()), "",
              "| Variante | Pares sig. Holm (carril) L1 | L2 | Holm conjunto (20) L1 | L2 | máx p_Holm pares con 60 |",
              "|---|---|---|---|---|---|"]
        for name, v in sens["variants"].items():
            f_ = lambda xs: ", ".join(xs) or "—"
            L.append(f"| {name} | {f_(v['sig_holm_lane'].get('lane1', []))} | {f_(v['sig_holm_lane'].get('lane2', []))} | "
                     f"{f_(v['sig_holm_joint20'].get('lane1', []))} | {f_(v['sig_holm_joint20'].get('lane2', []))} | "
                     f"{v['max_p_holm_60']:.2g} |")
        L += ["", f"Cambios respecto a la referencia (contiguous, lag {sens['ref_lag']}): "
              + (json.dumps(sens["changes_vs_reference"], ensure_ascii=False) if sens["changes_vs_reference"] else "ninguno"),
              f"¿Pares con 60 min significativos en todas las variantes? {sens['sixty_always_sig']} "
              f"(máx p_Holm = {sens['sixty_max_p_holm_any_variant']:.2g})."]
    return "\n".join(L)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--controlled", required=True)
    p.add_argument("--best", default=None)
    p.add_argument("--preds", default=None, help="Carpeta con *.npz por run (v3)")
    p.add_argument("--margin", type=float, default=0.10, help="Margen de equivalencia TOST (veh/min)")
    p.add_argument("--dm-lag", type=int, default=24, help="Retardos Newey–West (orígenes horarios)")
    p.add_argument("--dm-sens-lags", default="9,24,48,168",
                   help="Retardos para la sensibilidad Diebold–Mariano (separados por comas)")
    p.add_argument("--tag", default="v3")
    p.add_argument("--origin-from", default=None,
                   help="Reutiliza el bloque Diebold–Mariano de un stats_cpt_*.json previo si no hay --preds")
    a = p.parse_args()

    global DM_MARGIN
    DM_MARGIN = a.margin
    ctrl, best = load(a.controlled), load(a.best)
    res = {"inputs": vars(a),
           "descriptives_controlled": descriptives(ctrl),
           "descriptives_best": descriptives(best) if best else {},
           "between_resolutions_controlled": between_resolutions(ctrl, a.margin),
           "equivalence_controlled": equivalence(ctrl, a.margin),
           "dispersion_controlled": dispersion(ctrl)}
    if best:
        res["tuning"] = tuning(ctrl, best)
        res["dispersion_best"] = dispersion(best)
    if a.preds and Path(a.preds).exists():
        res["origin_level_controlled"] = origin_level(Path(a.preds), "controlled", a.dm_lag)
        res["origin_level_best"] = origin_level(Path(a.preds), "best", a.dm_lag)
        lags = [int(x) for x in a.dm_sens_lags.split(",") if x]
        res["dm_sensitivity_controlled"] = dm_sensitivity(Path(a.preds), "controlled", lags, a.dm_lag)
    elif a.origin_from:
        prev = json.loads(Path(a.origin_from).read_text(encoding="utf-8"))
        for k in ("origin_level_controlled", "origin_level_best"):
            if k in prev:
                res[k] = prev[k]
                for v in res[k].values():   # JSON convierte las claves int en str
                    v["ensemble_MAE"] = {int(r): x for r, x in v["ensemble_MAE"].items()}
                    v["n_seeds"] = {int(r): x for r, x in v["n_seeds"].items()}
        res["origin_level_source"] = a.origin_from

    Path(f"stats_cpt_{a.tag}.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    md = markdown(res, a.margin)
    Path(f"stats_cpt_{a.tag}.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
