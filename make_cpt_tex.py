"""make_cpt_tex.py — Genera la Tabla CPT, las macros numéricas y la figura del artículo
directamente desde los JSON (evita copiar números a mano).

Entradas (en app/):
    cpt_controlled_v31_results.json, cpt_best_v31_results.json,
    stats_cpt_v31.json, baselines_cpt_v3.json,
    cpt_v31_target_verification_lane{1,2}_h60.json
Salidas (en app/cpt_tex/):
    table_cpt_v3.tex   → \\input en el artículo (Tabla 12)
    table_cpt_equiv.tex → \\input en el artículo (tabla de equivalencia, análisis n = 15)
    cpt_numbers.tex    → \\input en el preámbulo; define \\cpt... para texto y abstract
    fig_cpt_v3.pdf     → figura única (sustituye a las Figs. 2–5 antiguas)

USO:  python make_cpt_tex.py
      python make_cpt_tex.py --provisional   (permite resultados de código antiguo; marca la tabla)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

RES = [1, 5, 15, 30, 60]
OUT = Path("cpt_tex")


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def by_res(rows, key):
    return {r: np.array([x[key] for x in rows if x["resolution_min"] == r], dtype=float) for r in RES}


def f(x, d=3):
    return f"{x:.{d}f}"


def pfmt(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def main():
    import argparse, os
    ap = argparse.ArgumentParser()
    ap.add_argument("--provisional", action="store_true")
    ap.add_argument("--tag", default="v4", help="v31 (datos filtrados, antiguo) o v4 (datos en crudo)")
    args = ap.parse_args()
    prov, tag = args.provisional, args.tag
    PIPE = {"v31": "v3.1_identical_origins_g1g2", "v4": "cpt_v4_raw24h"}.get(tag.replace("_smoke", ""))
    base_file = "baselines_cpt_v3.json" if tag == "v31" else f"baselines_cpt_{tag}.json"
    expected = 30 if not tag.endswith("_smoke") else None
    OUT.mkdir(exist_ok=True)
    ctrl, best = load(f"cpt_controlled_{tag}_results.json"), load(f"cpt_best_{tag}_results.json")
    st, bl = load(f"stats_cpt_{tag}.json"), load(base_file)
    ver = {l: load(f"cpt_{tag}_target_verification_{l}_h60.json") for l in ("lane1", "lane2")}

    for rows in (ctrl, best):
        if {x["pipeline_version"] for x in rows} != {PIPE} and not prov:
            raise SystemExit(f"Resultados de otra versión de pipeline (se esperaba {PIPE})")
        if any(x.get("smoke") for x in rows) and not tag.endswith("_smoke"):
            raise SystemExit("Hay runs de prueba (smoke) mezclados con los reales")
        assert all(not x["use_lane_embedding"] for x in rows), "runs con lane embedding"
        if expected and len(rows) != 150:
            raise SystemExit(f"se esperaban 150 runs, hay {len(rows)}")
    # Coherencia: los n_test de los runs deben coincidir con la verificación actual
    for l in ("lane1", "lane2"):
        n_ver = ver[l]["summary"]["n_common_test_origins"]
        n_run = {x["n_test"] for x in ctrl + best if x["lane"] == l}
        if n_run != {n_ver}:
            msg = f"{l}: n_test runs {n_run} ≠ verificación {n_ver} (¿código antiguo?)"
            if not prov:
                raise SystemExit(msg)
            print("[PROVISIONAL]", msg)
        assert ver[l]["pass"], f"{l}: la verificación de targets no pasó"
        if "max_abs_diff_spd_km_h" not in ver[l]["summary"]:
            raise SystemExit(f"{l}: verificación antigua (unidades mezcladas); ejecuta run_cpt_v4.py --mode verify")
        assert ver[l]["summary"]["spd_nan_mask_equal_all"], f"{l}: patrón de NaN de velocidad distinto"

    C = {k: by_res(ctrl, k) for k in ("MAE_int", "RMSE_int", "R2_int", "train_seconds")}
    B = {k: by_res(best, k) for k in ("MAE_int", "RMSE_int", "R2_int")}
    tun = {int(k): v for k, v in st["tuning"].items()}
    pairs = st["between_resolutions_controlled"]["pairs"]

    # ── Tabla ────────────────────────────────────────────────────────────────
    best_c = min(RES, key=lambda r: C["MAE_int"][r].mean())
    best_b = min(RES, key=lambda r: B["MAE_int"][r].mean())

    def cell(arr, r, bold):
        s = f"{arr[r].mean():.3f}\\,$\\pm$\\,{arr[r].std(ddof=1):.3f}"
        return f"\\textbf{{{s}}}" if bold else s

    L = [r"\begin{table*}[t]",
         r"\caption{Common Physical Target (CPT) experiment: intensity forecast of the 60-min "
         r"mean, 120-min physical context, identical forecast origins and training sets for all "
         r"resolutions. Mean\,$\pm$\,SD over 30 runs (15 seeds $\times$ 2 lanes); MAE/RMSE in "
         r"veh/min. $\Delta$ = Best$-$Controlled; $p_{\mathrm{Holm}}$: paired Wilcoxon, "
         r"Holm-corrected over the five resolutions. Bold: lowest MAE per block. Baselines are "
         r"resolution-independent and evaluated on the same origins (mean of the two lanes).}"
         r"\label{tab:cpt}",
         r"\centering{\small",
         r"\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{@{}lcccccrrc@{}}",
         r"\toprule",
         r" & \multicolumn{3}{c}{Controlled} & \multicolumn{2}{c}{Best-per-resolution} & & & \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}",
         r"Resolution & MAE & RMSE & $R^2$ & MAE & $R^2$ & $\Delta$MAE & $\Delta$\% & $p_{\mathrm{Holm}}$ \\",
         r"\midrule"]
    for r in RES:
        t = tun[r]
        L.append(f"{r} min & {cell(C['MAE_int'], r, r == best_c)} & {cell(C['RMSE_int'], r, False)} & "
                 f"{f(C['R2_int'][r].mean())} & {cell(B['MAE_int'], r, r == best_b)} & {f(B['R2_int'][r].mean())} & "
                 f"${t['delta']:+.3f}$ & ${t['delta_pct']:+.1f}$ & ${pfmt(t['p_holm'])}$ \\\\")
    L.append(r"\midrule")
    names = {"persistence_60": "Persistence (last 60 min)", "seasonal_naive_24h": "Seasonal na\\\"ive (24 h)",
             "historical_average": "Historical average"}
    for k, nm in names.items():
        m = bl["mean_over_lanes"][k]
        L.append(f"{nm} & {f(m['MAE_int'])} & {f(m['RMSE_int'])} & {f(m['R2_int'])} & & & & & \\\\")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    if prov:
        L.insert(0, "% PROVISIONAL: generado con resultados de código anterior a la corrección G1/G2")
    (OUT / "table_cpt_v3.tex").write_text("\n".join(L) + "\n", encoding="utf-8")

    # ── Tabla de equivalencia (análisis primario n = 15) ─────────────────────
    eqv = st["equivalence_controlled"]
    sg = lambda x, d=3: f"${x:+.{d}f}$".replace("+0.000", "0.000").replace("-0.000", "0.000")
    ci = lambda c: f"[{sg(c[0])}, {sg(c[1])}]"
    E = [r"\begin{table}[t]",
         r"\caption{CPT pairwise comparisons, seed-paired analysis on lane-averaged MAE ($n=15$ seeds; "
         r"veh/min). $\Delta$ = MAE of the first minus the second resolution. Top: TOST "
         r"equivalence tests, $H_0$: $|\Delta|\ge" + f"{eqv['margin']:.2f}" + r"$; equivalence at $\alpha$=0.05 holds "
         r"when the 90\% CI lies inside the margin; $p_{\mathrm{Holm}}$: Holm over the six TOSTs. Bottom: "
         r"difference tests (paired $t$, $H_0$: $\Delta=0$) with 95\% CI, $p_{\mathrm{Holm}}$ over the four "
         r"pairs; $p_{\mathrm{TOST}}$ is reported for the same margin.}\label{tab:cptequiv}",
         r"\centering{\footnotesize", r"\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
         r"Pair & $\Delta$ & CI & $p_{\mathrm{TOST}}$ & $p_{\mathrm{Holm}}$ \\", r"\midrule",
         r"\multicolumn{5}{@{}l}{\emph{Equivalence among 1--30 min (90\% CI)}} \\"]
    for k, v in eqv["fine_pairs"].items():
        a_, b_ = k.split("-")
        E.append(f"{a_} vs {b_} & {sg(v['mean_diff'])} & {ci(v['ci90'])} & "
                 f"${pfmt(v['p_tost'])}$ & ${pfmt(v['p_tost_holm'])}$ \\\\")
    E += [r"\midrule", r"\multicolumn{5}{@{}l}{\emph{Differences involving 60 min (95\% CI)}} \\"]
    for k, v in eqv["sixty_pairs"].items():
        a_, b_ = k.split("-")
        E.append(f"{a_} vs {b_} & {sg(v['mean_diff'])} & {ci(v['ci95'])} & "
                 f"${pfmt(v['p_tost'])}$ & ${pfmt(v['p_t_holm'])}$ \\\\")
    E += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    (OUT / "table_cpt_equiv.tex").write_text("\n".join(E) + "\n", encoding="utf-8")
    fp, sp = eqv["fine_pairs"], eqv["sixty_pairs"]
    holm_eq = [k for k, v in fp.items() if v["equivalent_holm"]]

    # ── Macros ───────────────────────────────────────────────────────────────
    mc = {r: C["MAE_int"][r].mean() for r in RES}
    fine = [1, 5, 15, 30]
    d60 = [mc[60] - mc[r] for r in fine]
    holm_sig = [k for k, v in pairs.items() if v["p_holm_n30"] < 0.05]
    holm_sig_l = [k for k, v in pairs.items() if v["p_holm_laneavg"] < 0.05]
    nice = lambda ks: ", ".join(k.replace("-", " vs.\\ ") + "~min" for k in ks) if ks else "none"
    tmax = max(v["tost_n30"]["p_tost"] for v in pairs.values())
    tmax_l = max(v["tost_laneavg_n15"]["p_tost"] for v in pairs.values())
    ts = {r: C["train_seconds"][r].mean() for r in RES}
    others = [ts[r] for r in RES if r != 1]
    base_best = min(bl["mean_over_lanes"].values(), key=lambda m: m["MAE_int"])["MAE_int"]
    gain = 100 * (1 - max(mc.values()) / base_best)
    disp = st["dispersion_controlled"]
    br = st["between_resolutions_controlled"]
    dm = st.get("origin_level_controlled", {})

    def dm_sig(lane):
        if lane not in dm:
            return "n/a"
        ks = [k for k, v in dm[lane]["dm"].items() if v["p_holm"] < 0.05]
        return nice(ks)

    M = {
        "cptNtestA": ver["lane1"]["summary"]["n_common_test_origins"],
        "cptNtestB": ver["lane2"]["summary"]["n_common_test_origins"],
        "cptNtrainA": ctrl[0]["n_train"] if ctrl[0]["lane"] == "lane1" else next(x["n_train"] for x in ctrl if x["lane"] == "lane1"),
        "cptNtrainB": next(x["n_train"] for x in ctrl if x["lane"] == "lane2"),
        "cptMaxAbsDiff": f"{max(ver[l]['summary']['max_abs_target_diff_test'] for l in ver):.0f}",
        # identidad de targets por variable, todas las particiones (veh/min y km/h por separado)
        "cptMaxAbsDiffInt": f"{max(max(ver[l]['summary']['max_abs_diff_int_veh_min'].values()) for l in ver):g}",
        "cptMaxAbsDiffSpd": f"{max(max(ver[l]['summary']['max_abs_diff_spd_km_h'].values()) for l in ver):g}",
        "cptSpdDefinedMin": f"{100 * min(ver[l]['summary']['spd_target_defined_frac_test'] for l in ver):.1f}",
        "cptSpdDefinedMax": f"{100 * max(ver[l]['summary']['spd_target_defined_frac_test'] for l in ver):.1f}",
        "cptMAEfineMin": f(min(mc[r] for r in fine)), "cptMAEfineMax": f(max(mc[r] for r in fine)),
        "cptMAEsixty": f(mc[60]),
        "cptDsixtyMin": f(min(d60)), "cptDsixtyMax": f(max(d60)),
        # penalización relativa de 60 min respecto a cada resolución más fina: (MAE60 − MAEr) / MAEr
        "cptDsixtyPctMin": f"{min(100 * (mc[60] - mc[r]) / mc[r] for r in fine):.1f}",
        "cptDsixtyPctMax": f"{max(100 * (mc[60] - mc[r]) / mc[r] for r in fine):.1f}",
        "cptFineMinP": f"{min(v['p_wilcoxon_n30'] for k, v in pairs.items() if '60' not in k):.2f}",
        # incluyen el operador: "<0.001" o "=0.054" → en el texto se escribe $p\cptFriedmanP$
        "cptFriedmanP": ("<0.001" if br['friedman_p'] < 0.001 else f"={br['friedman_p']:.3f}"),
        "cptFriedmanPavg": ("<0.001" if br['friedman_p_laneavg'] < 0.001 else f"={br['friedman_p_laneavg']:.3f}"),
        "cptHolmSigPairs": nice(holm_sig), "cptHolmSigPairsAvg": nice(holm_sig_l),
        "cptHolmSigMinP": pfmt(min(v["p_holm_n30"] for v in pairs.values())),
        "cptTOSTmargin": "0.10", "cptTOSTmaxP": pfmt(tmax), "cptTOSTmaxPavg": pfmt(tmax_l),
        "cptTuneDpctMin": f"{min(t['delta_pct'] for t in tun.values()):+.1f}",
        "cptTuneDpctMax": f"{max(t['delta_pct'] for t in tun.values()):+.1f}",
        "cptTuneMinPraw": f"{min(t['p_wilcoxon'] for t in tun.values()):.3f}",
        "cptTuneMinPholm": f"{min(t['p_holm'] for t in tun.values()):.2f}",
        "cptVarRatioSixty": f"{disp['60']['var_ratio_vs_1min'] if '60' in disp else disp[60]['var_ratio_vs_1min']:.2f}",
        "cptBFp": f"{disp['brown_forsythe_p']:.3f}",
        "cptSDmin": f(min(C['MAE_int'][r].std(ddof=1) for r in RES)),
        "cptSDmax": f(max(C['MAE_int'][r].std(ddof=1) for r in RES)),
        "cptTimeOne": f"{ts[1]:.0f}", "cptTimeOthersMin": f"{min(others):.0f}",
        "cptTimeOthersMax": f"{max(others):.0f}", "cptTimeRatio": f"{ts[1] / min(others):.1f}",
        "cptBasePers": f(bl["mean_over_lanes"]["persistence_60"]["MAE_int"]),
        "cptBaseSN": f(bl["mean_over_lanes"]["seasonal_naive_24h"]["MAE_int"]),
        "cptBaseHA": f(bl["mean_over_lanes"]["historical_average"]["MAE_int"]),
        "cptGainPct": f"{gain:.0f}",
        "cptDMsigA": dm_sig("lane1"), "cptDMsigB": dm_sig("lane2"),
        "cptHolmMinP": pfmt(min(v["p_holm_n30"] for v in pairs.values())),
        "cptHolmMinPavg": pfmt(min(v["p_holm_laneavg"] for v in pairs.values())),
        "cptHolmMaxPavgSig": pfmt(max([v["p_holm_laneavg"] for v in pairs.values()
                                       if v["p_holm_laneavg"] < 0.05] or [float("nan")])),
        "cptTOSTfail": nice([k for k, v in pairs.items() if not v["tost_n30"]["equivalent"]]),
        "cptTOSTfailP": pfmt(tmax),
        "cptTuneSig": ", ".join(f"{r}~min (${tun[r]['delta_pct']:+.1f}$\\%, $p_{{\\mathrm{{Holm}}}}={pfmt(tun[r]['p_holm'])}$)"
                                for r in RES if tun[r]["p_holm"] < 0.05) or "none",
        "cptTuneNonSigMinP": pfmt(min([tun[r]["p_holm"] for r in RES if tun[r]["p_holm"] >= 0.05] or [float("nan")])),
        "cptBestTunedRes": f"{min(RES, key=lambda r: B['MAE_int'][r].mean())}",
        "cptBestTunedMAE": f(min(B['MAE_int'][r].mean() for r in RES)),
        "cptMAEbestFive": f(B['MAE_int'][5].mean()),
        "cptLrFive": (lambda v: f"${v / 10 ** np.floor(np.log10(v)):.1f}\\times10^{{{int(np.floor(np.log10(v)))}}}$")(
            next(x['lr'] for x in best if x['resolution_min'] == 5)),
    }
    M.update({
        # análisis primario n = 15
        "cptEqAll": "yes" if eqv["all_equivalent"] else "no",
        "cptEqMaxBound": f"{eqv['max_abs_ci90_bound']:.3f}",
        "cptEqMaxP": pfmt(max(v["p_tost"] for v in fp.values())),
        "cptEqNholm": str(len(holm_eq)),
        "cptEqHolmPairs": nice(holm_eq),
        "cptEqWelchAll": "yes" if eqv["all_equivalent_welch"] else "no",
        "cptEqNthirtyAll": "yes" if eqv["all_equivalent_n30"] else "no",
        "cptEqWelchMaxP": pfmt(max(v["sens_welch_n15"]["p_tost"] for v in fp.values())),
        "cptSixtyDmin": f(min(v["mean_diff"] for v in sp.values())),
        "cptSixtyDmax": f(max(v["mean_diff"] for v in sp.values())),
        "cptSixtyCIlo": f(min(v["ci95"][0] for v in sp.values())),
        "cptSixtyCIhi": f(max(v["ci95"][1] for v in sp.values())),
        "cptSixtyPholmMax": pfmt(max(v["p_t_holm"] for v in sp.values())),
        "cptSixtyTOSTminP": pfmt(min(v["p_tost"] for v in sp.values())),
    })
    # ── Diebold–Mariano (nivel de origen, ensemble de semillas) ─────────────
    sens = st.get("dm_sensitivity_controlled", {})
    if dm and sens:
        lanes = sorted(dm)
        lname = {"lane1": "Lane~1", "lane2": "Lane~2"}
        fine_k = [k for k in dm[lanes[0]]["dm"] if "60" not in k]
        six_k = [k for k in dm[lanes[0]]["dm"] if "60" in k]
        one_sig = [abs(dm[l]["dm"][k]["mean_loss_diff"]) for l in lanes for k in fine_k
                   if k.startswith("1-") and dm[l]["dm"][k]["p_holm"] < 0.05]
        six_eq = [f"{k.split('-')[0]} vs.\\ 60~min in {lname[l]}" for l in lanes for k in six_k
                  if dm[l]["dm"][k].get("equivalent")]
        n_fine_sig = {l: sum(dm[l]["dm"][k]["p_holm"] < 0.05 for k in fine_k) for l in lanes}
        opp = [k for k in fine_k if all(dm[l]["dm"][k]["p_holm"] < 0.05 for l in lanes)
               and np.sign(dm[lanes[0]]["dm"][k]["mean_loss_diff"]) != np.sign(dm[lanes[1]]["dm"][k]["mean_loss_diff"])]
        changed = sorted({x for v in sens["changes_vs_reference"].values() for x in v})
        M.update({
            "cptDMlag": str(sens["ref_lag"]),
            "cptDMsensLags": ", ".join(str(x) for x in sens["lags"]),
            "cptDMensMAEoneA": f(dm["lane1"]["ensemble_MAE"]["1"] if "1" in dm["lane1"]["ensemble_MAE"] else dm["lane1"]["ensemble_MAE"][1]),
            "cptDMfineEqAll": "yes" if all(dm[l]["fine_all_equivalent"] for l in lanes) else "no",
            "cptDMfineMaxAbs": f(max(dm[l]["fine_max_abs_diff"] for l in lanes)),
            "cptDMfineMaxCI": f(max(dm[l]["fine_max_abs_ci90"] for l in lanes)),
            "cptDMfineNsigA": str(n_fine_sig["lane1"]), "cptDMfineNsigB": str(n_fine_sig["lane2"]),
            "cptDMoppPairs": nice(opp),
            "cptDMoneAdvMin": f(min(one_sig)) if one_sig else "n/a",
            "cptDMoneAdvMax": f(max(one_sig)) if one_sig else "n/a",
            "cptDMsixtyMin": f(min(abs(dm[l]["dm"][k]["mean_loss_diff"]) for l in lanes for k in six_k)),
            "cptDMsixtyMax": f(max(abs(dm[l]["dm"][k]["mean_loss_diff"]) for l in lanes for k in six_k)),
            "cptDMsixtyEq": ", ".join(six_eq) if six_eq else "none",
            "cptDMsixtyNeq": str(len(six_eq)),
            "cptDMsensSixtyMaxP": pfmt(sens["sixty_max_p_holm_any_variant"]),
            "cptDMsensChanged": nice(changed),
            "cptDMgapsA": str(sens["gap_info"]["lane1"]["n_gaps"]), "cptDMgapsB": str(sens["gap_info"]["lane2"]["n_gaps"]),
            "cptDMgapMax": str(max(g["max_gap_h"] for g in sens["gap_info"].values())),
        })
    elif not prov:
        raise SystemExit("Faltan los bloques Diebold–Mariano: ejecuta stats_cpt.py con --preds cpt_v4_preds")
    lines = ["% Generado por app/make_cpt_tex.py — NO editar a mano"
             + (" — PROVISIONAL" if prov else "")]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()]
    (OUT / "cpt_numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ── Figura ───────────────────────────────────────────────────────────────
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    pos = np.arange(len(RES))
    for off, D, col, lab in ((-0.18, C, "#2a78d6", "Controlled"), (0.18, B, "#eb6834", "Best-per-res.")):
        data = [D["MAE_int"][r] for r in RES]
        bp = ax.boxplot(data, positions=pos + off, widths=0.3, patch_artist=True, showfliers=False,
                        medianprops={"color": "black", "lw": 0.8})
        for b in bp["boxes"]:
            b.set(facecolor=col, alpha=0.55, lw=0.6)
        for i, d in enumerate(data):
            ax.scatter(np.full(len(d), pos[i] + off), d, s=4, color=col, alpha=0.8, lw=0, zorder=3)
        ax.plot([], [], "s", color=col, alpha=0.6, label=lab)
    ax.set_xticks(pos, [f"{r} min" for r in RES], fontsize=7)
    ax.set_ylabel("MAE (veh/min)", fontsize=7)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=6, frameon=False, loc="upper left")
    ax.grid(axis="y", lw=0.3, alpha=0.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig_cpt_v3.pdf")
    print("OK:", ", ".join(str(p) for p in OUT.iterdir()))
    for k, v in M.items():
        print(f"  {k} = {v}")


if __name__ == "__main__":
    main()
