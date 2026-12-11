"""run_ffill_sens.py — Sensibilidad del tratamiento de la velocidad de ENTRADA sin vehículos (CPT).

Pregunta (punto 8 de la revisión del director): ¿cambian las conclusiones del CPT si la
velocidad de entrada de los intervalos con flujo cero NO se arrastra desde la última
observación? El arrastre afecta al 48 % de los contextos a 1 min y al 1.4 % a 60 min, así que
podría explicar parte de la diferencia entre resoluciones (p. ej. la ligera ventaja de 1 min).

Diseño
  · Mismo experimento que `run_cpt_v4.py --mode controlled`: mismos hiperparámetros
    (CONTROLLED), mismas semillas, mismos orígenes y targets (los comunes a las 5
    resoluciones, verificados), mismo código de entrenamiento.
  · Solo cambia `zero_speed` en data_v4.build:
        median   velocidad de entrada sin vehículos = mediana de train (constante)   [por defecto]
        ffill15  arrastre solo si la última velocidad tiene ≤ 15 min; si no, la mediana
  · Referencia ("ffill") = los runs ya existentes de cpt_controlled_v4_results.json con las
    mismas semillas (cudnn determinista). Con --rerun-baseline se reentrenan también y se
    comprueba que reproducen los valores guardados.
  · Análisis por semilla (media de los dos carriles, n = nº de semillas), pareado:
      1) efecto de la variante en cada resolución: MAE(variante) − MAE(ffill);
      2) diferencias entre resoluciones con cada variante (1−5, 1−60, 5−60, …) y su cambio
         (interacción = Δ_variante − Δ_ffill), con IC95;
      3) ¿se mantiene la conclusión? (60 min peor que las finas; |Δ| entre finas < margen).

Coste estimado (RTX 5060 Ti, por los tiempos del CPT v4): 1 min ≈ 60 s/run, 5 min ≈ 15 s,
60 min ≈ 10 s → configuración por defecto (3 resoluciones × 2 carriles × 5 semillas × 1
variante = 30 runs) ≈ 15–20 min más ~2 min de preparación de datos por carril. Las 5
resoluciones con 15 semillas (150 runs) ≈ 1–1.5 h.

USO (desde app/):
  python run_ffill_sens.py                                   # 1/5/60 min, 5 semillas, variante median
  python run_ffill_sens.py --variants median,ffill15
  python run_ffill_sens.py --res 1,5,15,30,60 --seeds all    # versión completa
  python run_ffill_sens.py --rerun-baseline                  # reentrena también ffill y lo compara
  python run_ffill_sens.py --analyze-only                    # rehace el resumen sin entrenar
  python run_ffill_sens.py --smoke --res 5,60                # prueba rápida (2 épocas, 2 semillas; salidas *_smoke_*)

Salidas:
  cpt_ffill_sens_results.json     un registro por run (reanudable)
  cpt_ffill_sens_preds/*.npz      predicciones de test por run
  cpt_ffill_sens_data.json        verificación de orígenes/targets y contabilidad del arrastre
  cpt_ffill_sens_summary.json/.md resumen del análisis
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

from data_v4 import SPLITS, build, build_cpt_set, load_station_clean
from run_cpt_v4 import CONTROLLED, LANES, PIPELINE, RES as RES_ALL, SEEDS as SEEDS_ALL
from train_v4 import Cfg, fit, metrics_arrays, predict

MARGIN = 0.10
OUT = Path("cpt_ffill_sens_results.json")
PREDS = Path("cpt_ffill_sens_preds")
DATA = Path("cpt_ffill_sens_data.json")
SUMMARY = Path("cpt_ffill_sens_summary")
BASE = Path("cpt_controlled_v4_results.json")


def jdump(obj, p: Path):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")
    tmp.replace(p)


def jload(p: Path, d):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else d


# ── datos ─────────────────────────────────────────────────────────────────────

def datasets(raw, lane, res_list, variants, data_rep):
    """Conjuntos CPT con los orígenes comunes a las 5 resoluciones (como run_cpt_v4) y sus
    versiones con otra velocidad de entrada, restringidas EXACTAMENTE a los mismos orígenes."""
    base, rep = build_cpt_set(raw, lane, RES_ALL)
    if not rep["pass"]:
        raise SystemExit(f"{lane}: la verificación CPT de referencia no pasa")
    keep = {s: base[1].origin_times(s) for s in SPLITS}
    out = {("ffill", r): base[r] for r in res_list}
    for v in variants:
        for r in res_list:
            ds = build(raw, lane, r, target="cpt", hourly_origins=True, keep=keep, zero_speed=v)
            for s in SPLITS:                       # mismos orígenes y mismos targets que la referencia
                if not ds.origin_times(s).equals(base[r].origin_times(s)):
                    raise SystemExit(f"{lane}/{r}min/{v}/{s}: orígenes distintos de la referencia")
                y, y0 = ds.Y[s], base[r].Y[s]
                if not (np.array_equal(np.isnan(y), np.isnan(y0)) and np.allclose(y, y0, equal_nan=True)):
                    raise SystemExit(f"{lane}/{r}min/{v}/{s}: targets distintos de la referencia")
            bp = ds.report["by_part"]
            data_rep[f"{lane}_{r}min_{v}"] = {
                "n": {s: int(len(ds.origins[s])) for s in SPLITS},
                "spd_median_train": ds.report["spd_median_train"],
                "eligible_ctx_with_replaced_speed_pct": {
                    s: 100 * bp[s]["eligible_ctx_with_ffill"] / bp[s]["eligible"] for s in SPLITS},
                "identical_origins_and_targets": True}
            out[(v, r)] = ds
    for r in res_list:
        bp = base[r].report["by_part"]
        data_rep[f"{lane}_{r}min_ffill"] = {
            "n": {s: int(len(base[r].origins[s])) for s in SPLITS},
            "eligible_ctx_with_replaced_speed_pct": {
                s: 100 * bp[s]["eligible_ctx_with_ffill"] / bp[s]["eligible"] for s in SPLITS}}
    return out


# ── entrenamiento ─────────────────────────────────────────────────────────────

def train_all(raw, a, res_list, seeds, variants):
    rows = jload(OUT, [])
    done = {(r["variant"], r["resolution_min"], r["lane"], r["seed"]) for r in rows}
    PREDS.mkdir(exist_ok=True)
    data_rep = jload(DATA, {})
    train_variants = list(variants) + (["ffill"] if a.rerun_baseline else [])
    for lane in LANES:
        todo = [(v, r, s) for v in train_variants for r in res_list for s in seeds if (v, r, lane, s) not in done]
        if not todo:
            continue
        sets = datasets(raw, lane, res_list, variants, data_rep)
        jdump(data_rep, DATA)
        for v, r, seed in todo:
            cfg = Cfg(**CONTROLLED, seed=seed)
            if a.smoke:
                cfg.epochs = 2
            ds = sets[(v, r)]
            try:
                fr = fit(ds, cfg)
            except RuntimeError as exc:
                print(f"[ffill-sens] {v} {r}min/{lane}/s{seed}: ERROR {exc}", file=sys.stderr, flush=True)
                continue
            yp = predict(fr["model"], ds, "te")
            m = metrics_arrays(ds.Y["te"], yp, ds.horizons)[0]
            print(f"[ffill-sens] {v:8s} {r:2d}min/{lane}/s{seed}: MAE={m['mae_int']:.4f} "
                  f"({fr['train_seconds']}s, ep {fr['best_epoch']})", flush=True)
            np.savez_compressed(PREDS / f"{v}_{r}min_{lane}_s{seed}.npz",
                                times=ds.origin_times("te").astype("datetime64[s]").astype(np.int64),
                                y_true=ds.Y["te"][:, 0, :], y_pred=yp[:, 0, :].astype(np.float32))
            rows.append({"experiment": "CPT controlled — zero-flow input-speed sensitivity",
                         "pipeline_version": PIPELINE, "variant": v, "smoke": bool(a.smoke),
                         "resolution_min": r, "lane": lane, "seed": seed, **cfg.to_dict(),
                         "MAE_int": m["mae_int"], "RMSE_int": m["rmse_int"], "R2_int": m["r2_int"],
                         "best_epoch": fr["best_epoch"], "epochs_trained": fr["epochs_trained"],
                         "train_seconds": fr["train_seconds"], "best_val_loss": fr["best_val_loss"],
                         "n_train": int(len(ds.origins["tr"])), "n_test": int(len(ds.origins["te"]))})
            jdump(rows, OUT)


# ── análisis ──────────────────────────────────────────────────────────────────

def paired(d: np.ndarray) -> dict:
    n = len(d)
    m, sd = float(d.mean()), float(d.std(ddof=1)) if n > 1 else float("nan")
    if n < 2:
        return {"n": n, "mean": m, "sd": sd, "ci95": [float("nan")] * 2, "p": float("nan")}
    se = sd / np.sqrt(n)
    tc = stats.t.ppf(0.975, n - 1)
    p = float(stats.ttest_1samp(d, 0).pvalue) if sd > 0 else 1.0
    return {"n": n, "mean": m, "sd": sd, "ci95": [m - tc * se, m + tc * se], "p": p}


def analyze(res_list, seeds, variants, smoke, allow_smoke_baseline=False):
    rows = [r for r in jload(OUT, []) if r["smoke"] == smoke]
    base_rows = jload(BASE, [])
    if not base_rows:
        raise SystemExit(f"Falta {BASE}: es la referencia ffill")
    M = {}                                                    # (variant, res, lane, seed) → MAE
    for r in base_rows:
        if r.get("pipeline_version") == PIPELINE and not r.get("smoke"):
            M[("ffill", r["resolution_min"], r["lane"], r["seed"])] = r["MAE_int"]
    repro = {}
    for r in rows:
        key = (r["variant"], r["resolution_min"], r["lane"], r["seed"])
        if r["variant"] == "ffill":
            stored = M.get(key)
            repro["/".join(map(str, key[1:]))] = {"stored": stored, "rerun": r["MAE_int"],
                                                  "abs_diff": abs(r["MAE_int"] - stored) if stored is not None else None}
            continue                                          # la referencia sigue siendo la guardada
        M[key] = r["MAE_int"]

    all_vars = ["ffill"] + list(variants)
    usable = [s for s in seeds if all((v, r, l, s) in M for v in all_vars for r in res_list for l in LANES)]
    if len(usable) < 2:
        raise SystemExit(f"Hacen falta ≥2 semillas completas para el análisis (hay {len(usable)})")
    S = {(v, r): np.array([np.mean([M[(v, r, l, s)] for l in LANES]) for s in usable])
         for v in all_vars for r in res_list}
    out = {"seeds_used": usable, "n": len(usable), "resolutions": res_list, "variants": all_vars,
           "unit": "seed (MAE averaged over the two lanes)", "margin": MARGIN,
           "mean_MAE": {f"{v}_{r}": float(S[(v, r)].mean()) for v in all_vars for r in res_list},
           "effect_of_variant": {}, "between_resolutions": {}, "interaction": {}, "baseline_reproduction": repro}
    for v in variants:
        for r in res_list:
            out["effect_of_variant"][f"{v}_{r}"] = paired(S[(v, r)] - S[("ffill", r)])
    for v in all_vars:
        for a_, b_ in itertools.combinations(res_list, 2):
            out["between_resolutions"][f"{v}_{a_}-{b_}"] = paired(S[(v, a_)] - S[(v, b_)])
    for v in variants:
        for a_, b_ in itertools.combinations(res_list, 2):
            d = (S[(v, a_)] - S[(v, b_)]) - (S[("ffill", a_)] - S[("ffill", b_)])
            out["interaction"][f"{v}_{a_}-{b_}"] = paired(d)
    # ¿se mantienen las conclusiones del CPT?
    concl = {}
    for v in all_vars:
        fine = [r for r in res_list if r != 60]
        c = {}
        if 60 in res_list:
            c["sixty_worse_than_all_finer"] = all(out["between_resolutions"][f"{v}_{r}-60"]["mean"] < 0 for r in fine)
            c["sixty_penalty_pct"] = {r: float(100 * (S[(v, 60)].mean() - S[(v, r)].mean()) / S[(v, r)].mean()) for r in fine}
        pairs_f = [f"{v}_{a_}-{b_}" for a_, b_ in itertools.combinations(fine, 2)]
        c["fine_max_abs_mean_diff"] = max((abs(out["between_resolutions"][k]["mean"]) for k in pairs_f), default=float("nan"))
        c["fine_within_margin"] = bool(c["fine_max_abs_mean_diff"] < MARGIN) if pairs_f else None
        concl[v] = c
    out["conclusions"] = concl
    # Equivalencia (TOST, n = semillas) con cada variante: el mismo análisis que el CPT principal
    from stats_cpt import holm as _holm, tost_paired
    eqv = {}
    if set(RES_ALL) <= set(res_list):
        for v in all_vars:
            fine = [r for r in res_list if r != 60]
            pf = {f"{a_}-{b_}": tost_paired(S[(v, a_)] - S[(v, b_)], MARGIN) for a_, b_ in itertools.combinations(fine, 2)}
            hp = _holm({k: t["p_tost"] for k, t in pf.items()})
            six = {}
            for r in fine:
                d = S[(v, 60)] - S[(v, r)]
                t = tost_paired(d, MARGIN)
                six[f"60-{r}"] = {"mean": float(d.mean()), "pct": float(100 * d.mean() / S[(v, r)].mean()),
                                  "ci90": [float(x) for x in t["ci90"]], "p_tost": t["p_tost"],
                                  "p_t": float(stats.ttest_rel(S[(v, 60)], S[(v, r)]).pvalue)}
            hs = _holm({k: x["p_t"] for k, x in six.items()})
            for k in six:
                six[k]["p_t_holm"] = hs[k]
            eqv[v] = {"fine_all_equivalent": all(t["equivalent"] for t in pf.values()),
                      "fine_max_p_tost": max(t["p_tost"] for t in pf.values()),
                      "fine_n_equiv_holm": int(sum(x < 0.05 for x in hp.values())),
                      "fine_max_abs_ci90": float(max(max(abs(c) for c in t["ci90"]) for t in pf.values())),
                      "sixty": six,
                      "sixty_n_sig_holm": int(sum(x["p_t_holm"] < 0.05 for x in six.values())),
                      "sixty_n_equiv": int(sum(x["p_tost"] < 0.05 for x in six.values())),
                      "sixty_vs_one_sig": bool(six["60-1"]["p_t_holm"] < 0.05)}
        out["equivalence_by_variant"] = eqv
    jdump(out, SUMMARY.with_suffix(".json"))

    L = ["# Sensibilidad de la velocidad de entrada sin vehículos (CPT controlled)", "",
         f"Semillas: {usable} (n = {len(usable)}, media de los dos carriles por semilla). "
         f"Referencia ffill = {BASE} (mismas semillas).", "",
         "## MAE medio (veh/min)", "", "| Res | " + " | ".join(all_vars) + " |", "|---" * (len(all_vars) + 1) + "|"]
    for r in res_list:
        L.append(f"| {r} | " + " | ".join(f"{S[(v, r)].mean():.4f}" for v in all_vars) + " |")
    L += ["", "## Efecto de la variante (variante − ffill), pareado por semilla", "",
          "| Variante | Res | Δ | IC95 | p |", "|---|---|---|---|---|"]
    for k, t in out["effect_of_variant"].items():
        v, r = k.rsplit("_", 1)
        L.append(f"| {v} | {r} | {t['mean']:+.4f} | [{t['ci95'][0]:+.4f}, {t['ci95'][1]:+.4f}] | {t['p']:.3f} |")
    L += ["", "## Diferencias entre resoluciones con cada variante e interacción", "",
          "| Par | Δ ffill | " + " | ".join(f"Δ {v} | cambio {v} (IC95)" for v in variants) + " |",
          "|---" * (2 + 2 * len(variants)) + "|"]
    for a_, b_ in itertools.combinations(res_list, 2):
        cells = [f"{a_}-{b_}", f"{out['between_resolutions'][f'ffill_{a_}-{b_}']['mean']:+.4f}"]
        for v in variants:
            it = out["interaction"][f"{v}_{a_}-{b_}"]
            cells += [f"{out['between_resolutions'][f'{v}_{a_}-{b_}']['mean']:+.4f}",
                      f"{it['mean']:+.4f} [{it['ci95'][0]:+.4f}, {it['ci95'][1]:+.4f}]"]
        L.append("| " + " | ".join(cells) + " |")
    L += ["", "## ¿Se mantienen las conclusiones del CPT?", ""]
    for v, c in concl.items():
        L.append(f"- **{v}**: " + "; ".join(f"{k} = {json.dumps(val, default=float)}" for k, val in c.items()))
    if repro:
        mx = max((x["abs_diff"] for x in repro.values() if x["abs_diff"] is not None), default=float("nan"))
        L += ["", f"Reproducción de la referencia (--rerun-baseline): máx |ΔMAE| = {mx:.2e} veh/min "
              f"sobre {len(repro)} runs."]
    if eqv:
        L += ["", f"## Equivalencia CPT con cada variante (TOST ±{MARGIN}, n = {len(usable)})", "",
              "| Variante | 1–30 todas equiv. | p_TOST máx | equiv. con Holm | máx IC90 | 60 vs r: Δ (%) [p_Holm t; p_TOST] |",
              "|---|---|---|---|---|---|"]
        for v, e in eqv.items():
            six = "; ".join(f"{k}: {x['mean']:+.3f} ({x['pct']:.1f}%) [{x['p_t_holm']:.3f}; {x['p_tost']:.3f}]"
                            for k, x in e["sixty"].items())
            L.append(f"| {v} | {e['fine_all_equivalent']} | {e['fine_max_p_tost']:.3f} | {e['fine_n_equiv_holm']}/6 | "
                     f"{e['fine_max_abs_ci90']:.3f} | {six} |")
        # macros para el artículo
        e0, alt = eqv["ffill"], {v: eqv[v] for v in variants}
        pct_all = [x["pct"] for e in eqv.values() for x in e["sixty"].values()]
        pct_alt = [x["pct"] for e in alt.values() for x in e["sixty"].values()]
        vs1 = [e["sixty"]["60-1"]["mean"] for e in eqv.values()]
        Mx = {"ffsVariants": ", ".join(variants), "ffsNseeds": str(len(usable)),
              "ffsFineEqAll": "yes" if all(e["fine_all_equivalent"] for e in eqv.values()) else "no",
              "ffsFineEqNotIn": ", ".join(v for v, e in eqv.items() if not e["fine_all_equivalent"]) or "none",
              "ffsFineMaxCI": f"{max(e['fine_max_abs_ci90'] for e in eqv.values()):.3f}",
              "ffsFineMaxP": f"{max(e['fine_max_p_tost'] for e in eqv.values()):.2f}",
              "ffsSixtyPctMinAll": f"{min(pct_all):.1f}", "ffsSixtyPctMaxAll": f"{max(pct_all):.1f}",
              "ffsSixtyPctMinAlt": f"{min(pct_alt):.1f}", "ffsSixtyPctMaxAlt": f"{max(pct_alt):.1f}",
              "ffsSixtyVsOneMin": f"{min(vs1):.3f}", "ffsSixtyVsOneMax": f"{max(vs1):.3f}",
              "ffsSixtyVsOneAllSig": "yes" if all(e["sixty_vs_one_sig"] for e in eqv.values()) else "no",
              "ffsSixtyWorseAll": "yes" if all(concl[v].get("sixty_worse_than_all_finer") for v in all_vars) else "no",
              "ffsSixtyEquivPairs": "; ".join(f"{v}: " + ", ".join(k.replace("60-", "") + "~min" for k, x in e["sixty"].items() if x["p_tost"] < 0.05)
                                               for v, e in eqv.items() if e["sixty_n_equiv"]) or "none",
              "ffsEffectMaxAbs": f"{max(abs(t['mean']) for t in out['effect_of_variant'].values()):.3f}",
              "ffsEffectMinP": f"{min(t['p'] for t in out['effect_of_variant'].values()):.3f}"}
        Path("cpt_tex").mkdir(exist_ok=True)
        Path("cpt_tex/ffill_sens_numbers.tex").write_text(
            "% Generado por app/run_ffill_sens.py --analyze-only — NO editar a mano\n"
            + "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in Mx.items()) + "\n", encoding="utf-8")
        L += ["", "Macros escritas en cpt_tex/ffill_sens_numbers.tex"]
    SUMMARY.with_suffix(".md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="datos/station_0011hrl0464ra_raw_clean.csv")
    ap.add_argument("--res", default="1,5,60")
    ap.add_argument("--seeds", default="7,9,17,42,97", help="lista separada por comas o 'all' (15)")
    ap.add_argument("--variants", default="median", help="median, ffill15 o ambas separadas por comas")
    ap.add_argument("--rerun-baseline", action="store_true")
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="2 épocas y 1 semilla, para probar")
    a = ap.parse_args()
    res_list = [int(x) for x in a.res.split(",")]
    if not set(res_list) <= set(RES_ALL):
        raise SystemExit(f"Resoluciones válidas: {RES_ALL}")
    seeds = SEEDS_ALL if a.seeds == "all" else [int(x) for x in a.seeds.split(",")]
    if not set(seeds) <= set(SEEDS_ALL):
        raise SystemExit("Usa semillas del CPT v4 (las de la referencia): " + ", ".join(map(str, SEEDS_ALL)))
    variants = [v for v in a.variants.split(",") if v]
    if not set(variants) <= {"median", "ffill15"}:
        raise SystemExit("Variantes válidas: median, ffill15")
    if a.smoke:
        seeds = seeds[:2]
        global OUT, PREDS, DATA, SUMMARY            # la prueba nunca se mezcla con la ejecución real
        OUT, PREDS = Path("cpt_ffill_sens_smoke_results.json"), Path("cpt_ffill_sens_smoke_preds")
        DATA, SUMMARY = Path("cpt_ffill_sens_smoke_data.json"), Path("cpt_ffill_sens_smoke_summary")
    if not a.analyze_only:
        raw = load_station_clean(a.data)
        train_all(raw, a, res_list, seeds, variants)
    if a.smoke:
        analyze(res_list, seeds, variants, smoke=True, allow_smoke_baseline=True)
        print("[smoke] prueba terminada; salidas *_smoke_* (no afectan a la ejecución real)")
        return
    analyze(res_list, seeds, variants, smoke=False)


if __name__ == "__main__":
    main()
