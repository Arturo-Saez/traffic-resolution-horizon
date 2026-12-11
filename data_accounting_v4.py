"""data_accounting_v4.py — Cobertura, interpolación y descartes por carril y partición.

Responde al punto 8 de la revisión del director (trazabilidad del preprocesamiento).
No entrena nada: reconstruye los mismos conjuntos que run_main_v4.py (target="step")
y run_cpt_v4.py (target="cpt") con data_v4.build y lee la contabilidad `by_part`.

Comprueba además que los conteos finales coinciden con los de los runs:
  main_v4_data_report.json (n_te_all por configuración) y
  cpt_v4_target_verification_<lane>_h60.json (orígenes CPT comunes).

Salidas:
  data_accounting_v4.json           todo el detalle (5 resoluciones × 2 carriles × 3 particiones)
  data_accounting_v4.md             resumen legible
  main_tex/tab_accounting.tex       tabla compacta para el artículo
  main_tex/accounting_numbers.tex   macros \\acc... para el texto

USO:  python data_accounting_v4.py [--data datos/station_0011hrl0464ra_raw_clean.csv]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from data_v4 import IMPUTE_LIMIT, SPLITS, build, build_cpt_set, load_station_clean

RES = [1, 5, 15, 30, 60]
LANES = ["lane1", "lane2"]
OUT = Path("main_tex")
SPLIT_NAME = {"tr": "Train", "va": "Val.", "te": "Test"}


def pct(a, b):
    return 100.0 * a / b if b else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="datos/station_0011hrl0464ra_raw_clean.csv")
    a = ap.parse_args()
    raw = load_station_clean(a.data)
    acc = {"impute_limit_bins": IMPUTE_LIMIT, "step": {}, "cpt": {}}

    # ── barrido principal (target = step, mismos argumentos que run_main_v4) ──
    for lane in LANES:
        for r in RES:
            ds = build(raw, lane, r, target="step", horizons=(1, 3, 6))
            acc["step"][f"{r}_{lane}"] = ds.report["by_part"]
            print(f"[step] {lane} {r} min: n_te_all={ds.report['n_te_all']}", flush=True)
    # ── CPT (orígenes comunes) ──
    for lane in LANES:
        sets, rep = build_cpt_set(raw, lane, RES)
        assert rep["pass"]
        for r, ds in sets.items():
            acc["cpt"][f"{r}_{lane}"] = ds.report["by_part"]
        acc["cpt"][f"common_{lane}"] = {s: int(len(sets[1].origins[s])) for s in SPLITS}
        print(f"[cpt] {lane}: {acc['cpt'][f'common_{lane}']}", flush=True)

    # ── coherencia con los runs ──
    checks = {}
    p = Path("main_v4_data_report.json")
    if p.exists():
        mr = json.loads(p.read_text(encoding="utf-8"))
        for lane in LANES:
            for r in RES:
                k = f"step_{r}min_{lane}"
                if k in mr:
                    checks[k] = acc["step"][f"{r}_{lane}"]["te"]["final_before_caps"] == mr[k]["n_te_all"]
    for lane in LANES:
        p = Path(f"cpt_v4_target_verification_{lane}_h60.json")
        if p.exists():
            v = json.loads(p.read_text(encoding="utf-8"))["summary"]
            checks[f"cpt_{lane}"] = acc["cpt"][f"common_{lane}"]["te"] == v["n_common_test_origins"]
    acc["consistency_checks"] = checks
    if checks and not all(checks.values()):
        raise SystemExit(f"Los conteos no coinciden con los runs: {checks}")

    Path("data_accounting_v4.json").write_text(json.dumps(acc, indent=1), encoding="utf-8")

    # ── tabla compacta (nivel de 1 min = datos de entrada del CPT y del barrido a 1 min) ──
    OUT.mkdir(exist_ok=True)
    L = [r"\begin{table*}[t]",
         r"\caption{Data coverage, interpolation and origin accounting per lane and period at the "
         r"1-min level. Obs./Zero/Miss.: observed, zero-flow and missing minutes (\% of the period; for "
         r"training, excluding the absent year 2023); "
         r"Interp.: minutes filled by interpolation (interior gaps $\le$" + str(IMPUTE_LIMIT) + r" intervals); "
         r"Long gaps: number and total length of unfilled interior gaps (the 2023 gap, absent from the "
         r"export, is excluded and given separately in the text); Spd.\ ffill: zero-flow minutes whose "
         r"input speed is carried forward (\% of observed minutes; median age in min); CPT target: hourly "
         r"slots whose next 60~min have $\ge$45 observed minutes (\% of slots with any observation); "
         r"CPT origins: hourly origins kept after all rules, common to the five resolutions; "
         r"speed masked: \% of those origins whose speed target is undefined.}\label{tab:accounting}",
         r"\centering{\footnotesize", r"\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular}{@{}llrrrrrrrrr@{}}", r"\toprule",
         r"Lane & Period & Obs. & Zero & Miss. & Interp. & Long gaps & Spd.\ ffill & CPT target & CPT origins & Spd.\ masked \\",
         r" & & \% & \% & \% & \% & n / h & \% (age) & \% & n & \% \\", r"\midrule"]
    md = ["# Contabilidad de datos v4", "", f"Límite de interpolación: {IMPUTE_LIMIT} bins (a cualquier resolución).", ""]
    for lane in LANES:
        st, cp = acc["step"][f"1_{lane}"], acc["cpt"][f"1_{lane}"]
        for s in SPLITS:
            b = dict(st[s])
            if s == "tr":                       # excluir el año 2023 (ausente del export) del denominador
                b["bins"] -= b["long_gaps_max_bins"]
                b["missing_int"] -= b["long_gaps_max_bins"]
            ages = b["spd_input_ffill_age_min"] or {"p50": float("nan")}
            lg_n = b["long_gaps_n"] - (1 if s == "tr" else 0)            # el hueco de 2023 está en train
            lg_h = (b["long_gaps_bins_excl_max"] if s == "tr" else b["long_gaps_bins"]) / 60
            c = cp[s]
            L.append(f"{lane[-1] if s == 'tr' else ''} & {SPLIT_NAME[s]} & "
                     f"{pct(b['observed_int'], b['bins']):.1f} & {pct(b['zero_flow'], b['bins']):.1f} & "
                     f"{pct(b['missing_int'], b['bins']):.1f} & {pct(b['imputed'], b['bins']):.2f} & "
                     f"{lg_n} / {lg_h:.0f} & {pct(b['spd_input_ffilled'], b['observed_int']):.1f} ({ages['p50']:.0f}) & "
                     f"{pct(c['cpt_target_cov_ok'], c['cpt_slots_with_any_obs']):.1f} & "
                     f"{acc['cpt'][f'common_{lane}'][s]:,}".replace(",", "\\,") + " & "
                     f"{pct(c['eligible_spd_target_masked'], c['eligible']):.1f} \\\\")
        if lane != LANES[-1]:
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    (OUT / "tab_accounting.tex").write_text("\n".join(L) + "\n", encoding="utf-8")

    # ── resumen por resolución (texto) y macros ──
    md += ["| Exp | Res | Carril | Part | bins | obs % | interp % | huecos largos (n, bins) | ffill % obs | "
           "cand | drop ctx | drop G1 | drop G2 | drop target | elegibles | ctx con interp % | spd target NaN % |",
           "|" + "---|" * 17]
    for exp in ("step", "cpt"):
        for lane in LANES:
            for r in RES:
                for s in SPLITS:
                    b = acc[exp][f"{r}_{lane}"][s]
                    md.append(f"| {exp} | {r} | {lane} | {s} | {b['bins']} | {pct(b['observed_int'], b['bins']):.1f} | "
                              f"{pct(b['imputed'], b['bins']):.2f} | {b['long_gaps_n']}, {b['long_gaps_bins']} | "
                              f"{pct(b['spd_input_ffilled'], b['observed_int']):.1f} | {b['candidates']} | "
                              f"{b['drop_context']} | {b['drop_G1']} | {b['drop_G2']} | {b['drop_target']} | "
                              f"{b['eligible']} | {pct(b['eligible_ctx_with_imputed'], b['eligible']):.1f} | "
                              f"{pct(b['eligible_spd_target_masked'], b['eligible']):.1f} |")
    md += ["", f"Comprobaciones de coherencia con los runs: {checks}"]
    Path("data_accounting_v4.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    def agg(exp, key, res_list=RES, splits=SPLITS):
        return [acc[exp][f"{r}_{l}"][s][key] for r in res_list for l in LANES for s in splits]

    tr_gap = max(acc["step"][f"1_{l}"]["tr"]["long_gaps_max_bins"] for l in LANES) / 60 / 24
    imp_share = {r: max(pct(acc["step"][f"{r}_{l}"][s]["imputed"], acc["step"][f"{r}_{l}"][s]["bins"])
                        for l in LANES for s in SPLITS) for r in RES}
    ctx_imp = {r: max(pct(acc["step"][f"{r}_{l}"][s]["eligible_ctx_with_imputed"], acc["step"][f"{r}_{l}"][s]["eligible"])
                      for l in LANES for s in SPLITS) for r in RES}
    cpt_ctx_imp = max(pct(acc["cpt"][f"{r}_{l}"][s]["eligible_ctx_with_imputed"], acc["cpt"][f"{r}_{l}"][s]["eligible"])
                      for r in RES for l in LANES for s in SPLITS)
    ages = [acc["step"][f"1_{l}"][s]["spd_input_ffill_age_min"] for l in LANES for s in SPLITS]
    drop_ctx_te = {r: max(pct(acc["step"][f"{r}_{l}"]["te"]["drop_context"], acc["step"][f"{r}_{l}"]["te"]["candidates"])
                          for l in LANES) for r in RES}
    cov_ok = [pct(acc["cpt"][f"1_{l}"][s]["cpt_target_cov_ok"], acc["cpt"][f"1_{l}"][s]["cpt_slots_with_any_obs"])
              for l in LANES for s in SPLITS]
    M = {
        "accGapDays": f"{tr_gap:.0f}",
        "accImpMaxOne": f"{imp_share[1]:.2f}", "accImpMaxSixty": f"{imp_share[60]:.2f}",
        "accCtxImpMaxOne": f"{ctx_imp[1]:.1f}", "accCtxImpMaxSixty": f"{ctx_imp[60]:.1f}",
        "accCtxImpMaxCPT": f"{cpt_ctx_imp:.1f}",
        "accFfillAgeMedMax": f"{max(x['p50'] for x in ages if x):.0f}",
        "accFfillAgePninetyfiveMax": f"{max(x['p95'] for x in ages if x):.0f}",
        "accDropCtxTeMin": f"{min(drop_ctx_te.values()):.1f}", "accDropCtxTeMax": f"{max(drop_ctx_te.values()):.1f}",
        "accCPTcovMin": f"{min(cov_ok):.1f}", "accCPTcovMax": f"{max(cov_ok):.1f}",
        "accImpLimitSixtyH": f"{IMPUTE_LIMIT * 60 / 60:.0f}",
        "accCtxImpShareMax": f"{100 * max(acc[e][f'{r}_{l}'][s]['eligible_ctx_imputed_share'] for e in ('step', 'cpt') for r in RES for l in LANES for s in SPLITS):.2f}",
        "accCtxFfillOne": f"{max(pct(acc['cpt'][f'1_{l}'][s]['eligible_ctx_with_ffill'], acc['cpt'][f'1_{l}'][s]['eligible']) for l in LANES for s in SPLITS):.0f}",
        "accCtxFfillSixty": f"{max(pct(acc['cpt'][f'60_{l}'][s]['eligible_ctx_with_ffill'], acc['cpt'][f'60_{l}'][s]['eligible']) for l in LANES for s in SPLITS):.1f}",
        "accFfillShareMaxA": f"{max(pct(acc['step'][f'1_lane1'][s]['spd_input_ffilled'], acc['step'][f'1_lane1'][s]['observed_int']) for s in SPLITS):.0f}",
        "accFfillShareMaxB": f"{max(pct(acc['step'][f'1_lane2'][s]['spd_input_ffilled'], acc['step'][f'1_lane2'][s]['observed_int']) for s in SPLITS):.1f}",
        "accSpdMaskedStepOneMaxA": f"{max(pct(acc['step'][f'1_lane1'][s]['eligible_spd_target_masked'], acc['step'][f'1_lane1'][s]['eligible']) for s in SPLITS):.0f}",
        "accSpdMaskedStepOneMaxB": f"{max(pct(acc['step'][f'1_lane2'][s]['eligible_spd_target_masked'], acc['step'][f'1_lane2'][s]['eligible']) for s in SPLITS):.0f}",
    }
    lines = ["% Generado por app/data_accounting_v4.py — NO editar a mano"]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()]
    (OUT / "accounting_numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(md[:3]))
    for k, v in M.items():
        print(f"  {k} = {v}")
    print("checks:", checks)


if __name__ == "__main__":
    main()
