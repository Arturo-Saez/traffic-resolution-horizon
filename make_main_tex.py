"""make_main_tex.py — Genera las Tablas 5–11, la Figura 1 y las macros numéricas del
barrido principal directamente desde los resultados de run_main_v4.py.

Entradas (app/): main_v4_{sweep,ablation,iso,baselines}_results.json, main_v4_best_params.json,
                 summary_main_v4.json, main_v4_preds/sweep_full_*.npz
Salidas (app/main_tex/): tab_hp.tex, tab_res1.tex, tab_crossres.tex, tab_baselines.tex,
                 tab_ablation.tex, tab_ttest.tex, tab_iso.tex, fig_predictions.pdf, main_numbers.tex
USO:  python make_main_tex.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

RES = [1, 5, 15, 30, 60]
LANES = ["lane1", "lane2"]
SEEDS = [42, 123, 2024, 7, 99]
OUT = Path("main_tex")
PIPE = "main_v4_raw24h"


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def ms(x, d=3, pct=False):
    x = np.asarray(x, float) * (100 if pct else 1)
    return f"{x.mean():.{d}f}\\,$\\pm$\\,{x.std(ddof=1):.{d}f}"


def pf(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def day_metrics(f):
    z = np.load(f)
    h = z["times"].astype("datetime64[s]").astype("datetime64[h]").astype(np.int64) % 24
    m = (h >= 6) & (h < 21)
    yt, yp = z["y_true"][m, 0, 0].astype(float), z["y_pred"][m, 0, 0].astype(float)
    e = yp - yt
    return {"mae": np.abs(e).mean(), "nmae": np.abs(e).mean() / (yt.max() - yt.min()),
            "r2": 1 - (e ** 2).sum() / ((yt - yt.mean()) ** 2).sum()}


def main():
    OUT.mkdir(exist_ok=True)
    sw, ab, iso = (load(f"main_v4_{m}_results.json") for m in ("sweep", "ablation", "iso"))
    base, params, summ = load("main_v4_baselines_results.json"), load("main_v4_best_params.json"), load("summary_main_v4.json")
    for rows, n in ((sw, 50), (ab, 100), (iso, 50)):
        assert len(rows) == n and {r["pipeline"] for r in rows} == {PIPE} and not any(r["smoke"] for r in rows)
    g = lambda rows, res=None, lane=None, var=None: [r for r in rows if (res is None or r["resolution_min"] == res)
                                                     and (lane is None or r["lane"] == lane) and (var is None or r["variant"] == var)]
    M = {}

    # ── Tabla 5 ──
    L = [r"\begin{table}[htbp]",
         r"\caption{Selected hyperparameters per (resolution, lane). $H$: hidden size; $n_\ell$: layers; $p$: dropout; "
         r"lr: learning rate ($\times10^{-4}$); $B$: batch size; trials: completed/pruned out of 20. "
         r"Bidirectional encoding is fixed (evaluated in the ablation).}\label{tab:hp}",
         r"\centering{\footnotesize", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}lrrrrrc@{}}", r"\toprule",
         r"Config & $H$ & $n_\ell$ & $p$ & lr & $B$ & trials \\", r"\midrule"]
    for res in RES:
        for lane in LANES:
            p = params[f"{res}min_{lane}"]
            L.append(f"{res} min/L{lane[-1]} & {p['hidden']} & {p['n_layers']} & {p['dropout']:.2f} & {p['lr'] * 1e4:.1f} & "
                     f"{p['batch_size']} & {p['_n_complete']}/{p['_n_pruned']} \\\\")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    (OUT / "tab_hp.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    M["mainMinComplete"] = min(p["_n_complete"] for p in params.values())
    M["mainMaxComplete"] = max(p["_n_complete"] for p in params.values())

    # ── Tabla 6 (seed 42) ──
    L = [r"\begin{table}[htbp]",
         r"\caption{Performance per configuration (h=1, seed 42, test set). NMAE and NRMSE in \%; int: intensity; "
         r"spd: speed (minutes without vehicles excluded). $^{\dagger}$MAE\textsubscript{int} in veh/min.}\label{tab:res1}",
         r"\centering{\footnotesize", r"\setlength{\tabcolsep}{2.6pt}", r"\begin{tabular}{@{}lccccccc@{}}", r"\toprule",
         r" & \multicolumn{2}{c}{NMAE} & \multicolumn{2}{c}{NRMSE} & \multicolumn{2}{c}{$R^2$} & MAE$^{\dagger}$ \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(l){8-8}",
         r"Config & int & spd & int & spd & int & spd & int \\", r"\midrule"]
    for res in RES:
        for lane in LANES:
            r = next(x for x in g(sw, res, lane) if x["seed"] == 42)["metrics"][0]
            L.append(f"{res} min/L{lane[-1]} & {100 * r['nmae_int']:.2f} & {100 * r['nmae_spd']:.2f} & {100 * r['nrmse_int']:.2f} & "
                     f"{100 * r['nrmse_spd']:.2f} & {r['r2_int']:.3f} & {r['r2_spd']:.3f} & {r['mae_int']:.3f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    (OUT / "tab_res1.tex").write_text("\n".join(L) + "\n", encoding="utf-8")

    # ── Tabla 7 (todas las horas + diurno) ──
    T7 = {}
    for res in RES:
        rr = g(sw, res)
        col = lambda k: [x["metrics"][0][k] for x in rr]
        day = [day_metrics(f) for f in sorted(Path("main_v4_preds").glob(f"sweep_full_{res}min_*_s*.npz"))]
        assert len(day) == 10, f"faltan predicciones de {res} min"
        T7[res] = {k: np.array(col(k)) for k in ("mae_int", "rmse_int", "nmae_int", "nrmse_int", "r2_int")}
        T7[res].update({f"day_{k}": np.array([d[k] for d in day]) for k in ("mae", "nmae", "r2")})
    best = {k: (min if k != "r2_int" and k != "day_r2" else max)(RES, key=lambda r: T7[r][k].mean())
            for k in ("mae_int", "rmse_int", "nmae_int", "nrmse_int", "r2_int", "day_mae", "day_nmae", "day_r2")}
    cell = lambda r, k, d=3, pct=False: (f"\\textbf{{{ms(T7[r][k], d, pct)}}}" if best[k] == r else ms(T7[r][k], d, pct))
    L = [r"\begin{table*}[t]",
         r"\caption{Cross-resolution performance (h=1), mean\,$\pm$\,SD over five training seeds, aggregated across "
         r"the two lanes (the lanes are descriptive replicates, not independent samples). Left: all test origins "
         r"(24~h); right: daytime origins only (06:00--20:59), which excludes the easily predicted night. "
         r"MAE and RMSE in veh/min; NMAE and NRMSE in \%. Bold: best per column.}\label{tab:crossres}",
         r"\centering{\footnotesize", r"\setlength{\tabcolsep}{2pt}", r"\begin{tabular}{@{}lccccc|ccc@{}}", r"\toprule",
         r" & \multicolumn{5}{c|}{All origins} & \multicolumn{3}{c}{Daytime origins} \\",
         r"Res. & MAE & RMSE & NMAE & NRMSE & $R^2$ & MAE & NMAE & $R^2$ \\", r"\midrule"]
    for r in RES:
        L.append(f"{r} min & {cell(r, 'mae_int')} & {cell(r, 'rmse_int')} & {cell(r, 'nmae_int', 2, True)} & "
                 f"{cell(r, 'nrmse_int', 2, True)} & {cell(r, 'r2_int')} & {cell(r, 'day_mae')} & "
                 f"{cell(r, 'day_nmae', 2, True)} & {cell(r, 'day_r2')} \\\\")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    (OUT / "tab_crossres.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    M.update({"mainBestNMAERes": best["nmae_int"], "mainBestMAERes": best["mae_int"], "mainBestRtwoRes": best["r2_int"],
              "mainBestDayMAERes": best["day_mae"], "mainBestDayNMAERes": best["day_nmae"],
              "mainBestNMAE": f"{100 * T7[best['nmae_int']]['nmae_int'].mean():.2f}",
              "mainBestMAE": f"{T7[best['mae_int']]['mae_int'].mean():.3f}",
              "mainBestRtwo": f"{T7[best['r2_int']]['r2_int'].mean():.3f}",
              "mainOneMAE": f"{T7[1]['mae_int'].mean():.2f}", "mainOneRtwo": f"{T7[1]['r2_int'].mean():.3f}",
              "mainOneDayRtwo": f"{T7[1]['day_r2'].mean():.2f}",
              "mainDayRtwoMin": f"{min(T7[r]['day_r2'].mean() for r in RES):.2f}",
              "mainDayRtwoMax": f"{max(T7[r]['day_r2'].mean() for r in RES):.2f}",
              "mainAllRtwoMin": f"{min(T7[r]['r2_int'].mean() for r in RES):.2f}",
              "mainAllRtwoMax": f"{max(T7[r]['r2_int'].mean() for r in RES):.2f}"})

    # ── Tabla 8 (media de carriles, mismo subconjunto de test) ──
    t8 = summ["table8"]
    L = [r"\begin{table}[htbp]",
         r"\caption{BiLSTM-Att vs.\ classical baselines, NMAE\textsubscript{int} (\%), mean of the two lanes, evaluated "
         r"on the same test origins (those with a seasonal-na\"ive forecast available). BiLSTM: mean of five seeds. "
         r"Persist.: last observed interval; Sn.N.: same time 24~h earlier; H.Avg: train mean of the same weekday and "
         r"time-of-day interval at the model's resolution.}\label{tab:baselines}",
         r"\centering{\footnotesize", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
         r"Res. & $h$ & BiLSTM & Persist. & Sn.N. & H.Avg \\", r"\midrule"]
    gain = {}
    for res in RES:
        for h in (1, 3, 6):
            rows = [x for x in t8 if x["res"] == res and x["h"] == h]
            assert len(rows) == 2
            v = {k: np.mean([x[k] if k != "model" else x["model"][0] for x in rows])
                 for k in ("model", "persistence", "seasonal_naive", "historical_average")}
            gain[(res, h)] = v
            L.append(f"{res} min & {h} & \\textbf{{{v['model']:.2f}}} & {v['persistence']:.2f} & {v['seasonal_naive']:.2f} & "
                     f"{v['historical_average']:.2f} \\\\")
        if res != RES[-1]:
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    (OUT / "tab_baselines.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    bestbase = lambda v: min(v["persistence"], v["seasonal_naive"], v["historical_average"])
    gp = {k: 100 * (1 - v["model"] / v["persistence"]) for k, v in gain.items()}
    gb = {k: 100 * (1 - v["model"] / bestbase(v)) for k, v in gain.items()}
    M.update({"mainGainPersHoneMin": f"{min(gp[(r, 1)] for r in RES):.0f}", "mainGainPersHoneMax": f"{max(gp[(r, 1)] for r in RES):.0f}",
              "mainGainPersHsixMin": f"{min(gp[(r, 6)] for r in RES):.0f}", "mainGainPersHsixMax": f"{max(gp[(r, 6)] for r in RES):.0f}",
              "mainGainBestMin": f"{min(gb.values()):.0f}", "mainGainBestMax": f"{max(gb.values()):.0f}",
              "mainPersSixtyHsix": f"{gain[(60, 6)]['persistence']:.1f}", "mainModelSixtyHsix": f"{gain[(60, 6)]['model']:.1f}"})
    # orígenes comunes de la Tabla 8: comunes dentro de cada configuración, distintos entre resoluciones
    nb = {r: np.mean([x["n"] for x in t8 if x["res"] == r and x["h"] == 1]) for r in RES}
    ntest = {r: np.mean([b["n_test"] for b in base if b["kind"] == "step" and b["baseline"] == "seasonal_naive"
                         and b["resolution_min"] == r]) for r in RES}
    share = [100 * nb[r] / ntest[r] for r in RES]
    M.update({"mainBaseNone": f"{nb[1]:,.0f}".replace(",", "\\,"), "mainBaseNsixty": f"{nb[60]:,.0f}".replace(",", "\\,"),
              "mainBaseShareMin": f"{min(share):.0f}", "mainBaseShareMax": f"{max(share):.0f}"})
    pr2 = [b["metrics_available"][2]["r2_int"] for b in base if b["kind"] == "step" and b["baseline"] == "persistence"
           and b["resolution_min"] == 60]
    M["mainPersRtwoSixtyHsix"] = f"{np.mean(pr2):.2f}"
    mr2 = [x["metrics"][2]["r2_int"] for x in g(sw, 60)]
    M["mainModelRtwoSixtyHsix"] = f"{np.mean(mr2):.2f}"

    # ── Tablas 9–10 ──
    t10 = summ["table10"]
    L = [r"\begin{table}[htbp]",
         r"\caption{Ablation: NMAE\textsubscript{int} (\%) at h=1, mean\,$\pm$\,SD over 5 seeds. Persist.: persistence "
         r"baseline; Full: BiLSTM-Att; No-att.: without attention; Unidir.: unidirectional encoder. All variants use "
         r"the tuned hyperparameters of the full model.}\label{tab:ablation}",
         r"\centering{\footnotesize", r"\setlength{\tabcolsep}{1.8pt}", r"\begin{tabular}{@{}llcccc@{}}", r"\toprule",
         r"Res. & Lane & Persist. & Full & No-att. & Unidir. \\", r"\midrule"]
    for res in RES:
        for i, lane in enumerate(LANES):
            per = next(b["metrics_available"][0]["nmae_int"] for b in base if b["kind"] == "step"
                       and b["baseline"] == "persistence" and b["resolution_min"] == res and b["lane"] == lane)
            vals = {v: [x["metrics"][0]["nmae_int"] for x in (g(sw, res, lane) if v == "full" else g(ab, res, lane, v))]
                    for v in ("full", "no_attention", "unidirectional")}
            means = {v: np.mean(x) for v, x in vals.items()}
            bv = min(means, key=means.get)
            c = lambda v: (f"$\\mathbf{{{100 * means[v]:.2f}}}\\pm{100 * np.std(vals[v], ddof=1):.2f}$" if v == bv
                           else f"${100 * means[v]:.2f}\\pm{100 * np.std(vals[v], ddof=1):.2f}$")
            first = f"\\multirow{{2}}{{*}}{{{res} min}}" if i == 0 else ""
            L.append(f"{first} & L{lane[-1]} & {100 * per:.2f} & {c('full')} & {c('no_attention')} & {c('unidirectional')} \\\\")
        if res != RES[-1]:
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    (OUT / "tab_ablation.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    L = [r"\begin{table*}[t]",
         r"\caption{Paired $t$-tests (full BiLSTM-Att minus ablation variant), NMAE\textsubscript{int} at h=1 in "
         r"percentage points, $n=5$ seeds. $p_{\mathrm{Holm}}$: Holm correction over the 20 comparisons.}\label{tab:ttest}",
         r"\centering{\footnotesize", r"\begin{tabular}{@{}lllrcrrrr@{}}", r"\toprule",
         r"Res. & Lane & Comparison & $\Delta$NMAE & 95\,\% CI & $t(4)$ & $p$ & $p_{\mathrm{Holm}}$ & $d_z$ \\", r"\midrule"]
    for res in RES:
        for lane in LANES:
            for v, nm in (("no_attention", "No-att."), ("unidirectional", "Unidir.")):
                t = t10[f"{res}min_{lane}_{v}"]
                L.append(f"{res} min & L{lane[-1]} & {nm} & ${t['delta']:+.3f}$ & ${t['ci95'][0]:+.2f}$,\\;${t['ci95'][1]:+.2f}$ & "
                         f"${t['t']:+.2f}$ & {pf(t['p'])} & {pf(t['p_holm'])} & ${t['dz']:+.2f}$ \\\\")
        if res != RES[-1]:
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    (OUT / "tab_ttest.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    M.update({"mainAblMinPholm": pf(min(t["p_holm"] for t in t10.values())),
              "mainAblMinP": pf(min(t["p"] for t in t10.values())),
              "mainAblNomSig": sum(t["p"] < 0.05 for t in t10.values()),
              "mainUniSixtyDelta": f"{-np.mean([t10[f'60min_{l}_unidirectional']['delta'] for l in LANES]):.2f}"})

    # ── Tabla 11 iso ──
    T11 = {r: {k: np.array([x["metrics"][0][k] for x in g(iso, r)]) for k in ("mae_int", "rmse_int", "r2_int", "wape_int")} for r in RES}
    L = [r"\begin{table*}[t]",
         r"\caption{Iso-horizon experiment: physical horizon fixed at 60~min, context at 120~min, controlled "
         r"hyperparameters. Mean\,$\pm$\,SD over 5 seeds, aggregated across the two lanes. The target is the "
         r"interval that starts 60~min minus one step after the origin, so its length (and noise) still depends on "
         r"the resolution. MAE and RMSE in veh/min.}\label{tab:iso}",
         r"\centering{\small", r"\begin{tabular}{@{}lrrcccc@{}}", r"\toprule",
         r"Resolution & ctx (steps) & $h$ (steps) & MAE & RMSE & $R^2$ & WAPE (\%) \\", r"\midrule"]
    for r in RES:
        L.append(f"{r} min & {120 // r} & {60 // r} & {ms(T11[r]['mae_int'])} & {ms(T11[r]['rmse_int'])} & "
                 f"{ms(T11[r]['r2_int'])} & {ms(T11[r]['wape_int'], 2, True)} \\\\")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    (OUT / "tab_iso.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    mae11 = [T11[r]["mae_int"].mean() for r in RES]
    M.update({"isoMono": "yes" if all(a > b for a, b in zip(mae11, mae11[1:])) else "no",
              "isoMAEone": f"{mae11[0]:.2f}", "isoMAEsixty": f"{mae11[-1]:.2f}"})

    # ── Diferencias entre carriles ──
    for lane in LANES:
        M[f"laneNMAE{lane[-1].replace('1', 'A').replace('2', 'B')}"] = ", ".join(
            f"{100 * np.mean([x['metrics'][0]['nmae_int'] for x in g(sw, r, lane)]):.2f}" for r in RES)

    # ── Figura 1: misma ventana física (24 h de un día laborable del test) ──
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    zs = {r: np.load(f"main_v4_preds/sweep_full_{r}min_lane1_s42.npz") for r in (5, 15, 60)}
    t60 = zs[60]["times"].astype("datetime64[s]")
    days = np.unique(t60.astype("datetime64[D]"))
    # día laborable del test con cobertura completa en las tres resoluciones
    pick = None
    for d in days:
        if (d.astype("datetime64[D]").astype("int64") + 3) % 7 in (5, 6):   # 1970-01-01 fue jueves (lunes = 0)
            continue
        ok = all(((zs[r]["times"].astype("datetime64[s]") >= d) & (zs[r]["times"].astype("datetime64[s]") < d + np.timedelta64(1, "D"))).sum()
                 >= 0.9 * 1440 / r for r in zs)
        if ok:
            pick = d
            break
    assert pick is not None, "no hay un día laborable completo en el test"
    # Estilo y paleta comunes con make_figs_v4.py (paleta categórica validada, orden fijo).
    # Observado: gris claro (área + línea fina) para que los pronósticos queden en primer plano;
    # pronósticos con color + tipo de línea (legibles también en B/N y con daltonismo).
    from make_figs_v4 import C, GRID, INK, INK2          # aplica también los rcParams comunes
    OBS_FILL, OBS_LINE = "#e4e3df", "#9b9a95"
    fc = ((1, C["blue"], "-"), (3, C["orange"], "--"), (6, C["aqua"], (0, (1.2, 1.2))))
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.0), sharey=True)
    for ax, r in zip(axes, (5, 15, 60)):
        z = zs[r]
        t = z["times"].astype("datetime64[s]")
        m = (t >= pick) & (t < pick + np.timedelta64(1, "D"))
        hh = (t[m] - pick) / np.timedelta64(1, "h")
        yo = z["y_true"][m, 0, 0]
        ax.fill_between(hh, 0, yo, color=OBS_FILL, lw=0, zorder=1, step=None)
        ax.plot(hh, yo, color=OBS_LINE, lw=0.8, zorder=2, label="Observed")
        for k, (h, col, ls) in enumerate(fc):
            ax.plot(hh + (h - 1) * r / 60, z["y_pred"][m, k, 0], color=col, lw=1.0, ls=ls, zorder=3 + k,
                    label=f"Forecast h={h}")
        ax.set_title(f"{r} min resolution, Lane 1", color=INK)
        ax.set_xlim(0, 24)
        ax.set_ylim(bottom=0)
        ax.set_xticks([0, 6, 12, 18, 24])
        ax.set_xlabel("Hour of day")
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Intensity (veh/min)")
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout(w_pad=0.8)
    fig.savefig(OUT / "fig_predictions.png", bbox_inches="tight", pad_inches=0.02, dpi=200)
    fig.savefig(OUT / "fig_predictions.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    M["figDay"] = str(pick)

    (OUT / "main_numbers.tex").write_text(
        "% Generado por app/make_main_tex.py — NO editar a mano\n" +
        "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()) + "\n", encoding="utf-8")
    for k, v in M.items():
        print(f"{k} = {v}")


if __name__ == "__main__":
    main()
