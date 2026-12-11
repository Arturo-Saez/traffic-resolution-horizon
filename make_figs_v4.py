"""make_figs_v4.py — Figuras del artículo generadas desde los JSON de resultados (v4).

Sustituyen o complementan tablas (punto "visualización" de la v17):
  fig_designs.pdf    NUEVA. MAE frente a la resolución en los tres diseños (step-based h=1,
                     iso-horizonte 60 min, CPT controlled). Paneles separados: las tres tareas
                     no comparten escala, así que cada panel tiene su propio eje y.
  fig_cpt_equiv.pdf  Sustituye a la tabla de equivalencia CPT: forest plot de las diferencias
                     pareadas por semilla (n = 15) con IC90 (pares 1–30 min, TOST) o IC95
                     (pares con 60 min) y la banda del margen ±0.10 veh/min.
  fig_baselines.pdf  Sustituye a la tabla de baselines: NMAE frente al horizonte, un panel por
                     resolución, una línea por método.
  fig_ablation.pdf   Sustituye a la tabla de t-tests de la ablación: ΔNMAE (variante − completo)
                     con IC95 por resolución y carril.

Entradas (en app/): summary_main_v4.json, main_v4_sweep_results.json, main_v4_iso_results.json,
                    cpt_controlled_v4_results.json, stats_cpt_v4.json
Salidas: main_tex/fig_*.pdf (+ .png de vista previa) y main_tex/figs_numbers.tex

USO:  python make_figs_v4.py           (desde app/, después de summarize_main_v4.py y stats_cpt.py)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RES = [1, 5, 15, 30, 60]
LANES = ["lane1", "lane2"]
OUT = Path("main_tex")

# Paleta categórica validada (orden fijo, nunca ciclada) + codificación secundaria
# (marcador y tipo de línea) para impresión en B/N y daltonismo.
C = {"blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "yellow": "#eda100"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.4,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
})


def load(p):
    p = Path(p)
    if not p.exists():
        raise SystemExit(f"Falta {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def grid_y(ax):
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=200)
    plt.close(fig)
    print("  ->", OUT / f"{name}.pdf")


# ── Figura 1: los tres diseños ───────────────────────────────────────────────

def seed_means(rows, get, n_seeds):
    """{res: array de MAE medio de los dos carriles por semilla} — la unidad de análisis del artículo."""
    out = {}
    for r in RES:
        by = {}
        for x in rows:
            if x["resolution_min"] == r and not x.get("smoke") and x.get("variant", "full") == "full":
                by.setdefault(x["seed"], {})[x["lane"]] = get(x)
        v = [np.mean([d[l] for l in LANES]) for d in by.values() if set(d) == set(LANES)]
        if len(v) != n_seeds:
            raise SystemExit(f"{r} min: {len(v)} semillas completas (se esperaban {n_seeds})")
        out[r] = np.array(v)
    return out


def mean_ci(v):
    from scipy import stats
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return [v.mean(), h]


def fig_designs(sweep_rows, iso_rows, cpt_rows):
    step = seed_means([x for x in sweep_rows if x.get("mode", "sweep") == "sweep"], lambda x: x["metrics"][0]["mae_int"], 5)
    iso = seed_means(iso_rows, lambda x: x["metrics"][0]["mae_int"], 5)
    cpt = seed_means(cpt_rows, lambda x: x["MAE_int"], 15)
    panels = [
        ("(a) Step-based sweep, h = 1\n(lead time = 1 step)", {r: mean_ci(step[r]) for r in RES}, C["blue"], "o"),
        ("(b) Iso-horizon, 60 min ahead\n(target interval varies)", {r: mean_ci(iso[r]) for r in RES}, C["orange"], "s"),
        ("(c) Common Physical Target\n(same 60-min mean target)", {r: mean_ci(cpt[r]) for r in RES}, C["aqua"], "D"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.05))
    x = np.arange(len(RES))
    for k, (ax, (title, d, col, mk)) in enumerate(zip(axes, panels)):
        m = np.array([d[r][0] for r in RES])
        sd = np.array([d[r][1] for r in RES])
        ax.plot(x, m, color=col, lw=1.2, zorder=2)
        ax.errorbar(x, m, yerr=sd, fmt="none", ecolor=col, elinewidth=1.0, capsize=2.2, capthick=1.0, zorder=2)
        ax.plot(x, m, ls="none", marker=mk, ms=4.8, color=col, mec="white", mew=0.8, zorder=3)
        pad = (m.max() + sd.max() - (m.min() - sd.max())) * 0.12
        top = m.max() + sd.max() + pad
        if k < 2:
            b = int(np.argmin(m))
            ha, dx = ("left", 5) if b == 0 else (("right", -5) if b == len(RES) - 1 else ("center", 0))
            ax.annotate(f"{m[b]:.2f}", (x[b], m[b] + sd[b]), xytext=(dx, 3), textcoords="offset points",
                        ha=ha, va="bottom", fontsize=6.5, color=INK)
        else:
            # CPT: no se marca un "mejor" valor; las 1–30 min son equivalentes dentro del margen
            # (preprocesado principal), así que se indican como grupo (revisión 3, punto 15).
            fine = [i for i, r in enumerate(RES) if r != 60]
            yb = max(m[i] + sd[i] for i in fine) + pad * 0.6
            ax.plot([x[fine[0]], x[fine[0]], x[fine[-1]], x[fine[-1]]],
                    [yb - pad * 0.35, yb, yb, yb - pad * 0.35], color=INK2, lw=0.8)
            ax.text((x[fine[0]] + x[fine[-1]]) / 2, yb + pad * 0.15, "equivalent within $\\pm$0.10 veh/min",
                    ha="center", va="bottom", fontsize=6.2, color=INK2)
            top = max(top, yb + pad * 1.6)
        ax.set_xticks(x, [f"{r}" for r in RES])
        ax.set_xlabel("Resolution (min)")
        ax.set_title(title, loc="left", color=INK)
        grid_y(ax)
        ax.set_ylim(m.min() - sd.max() - pad, top)
    axes[0].set_ylabel("Test MAE (veh/min)")
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig_designs")
    return {"figStepBest": RES[int(np.argmin([step[r].mean() for r in RES]))],
            "figIsoBest": RES[int(np.argmin([iso[r].mean() for r in RES]))],
            "figCPTBest": RES[int(np.argmin([cpt[r].mean() for r in RES]))]}


# ── Figura 2: equivalencia CPT (forest plot) ─────────────────────────────────

def fig_cpt_equiv(st):
    eq = st["equivalence_controlled"]
    margin = eq["margin"]
    rows = []
    pf = lambda p: "<0.001" if p < 0.001 else f"{p:.3f}"
    for k, v in eq["fine_pairs"].items():
        a, b = k.split("-")
        rows.append((f"{a} vs {b}", v["mean_diff"], v["ci90"], "fine", pf(v["p_tost"]), pf(v["p_tost_holm"])))
    for k, v in eq["sixty_pairs"].items():
        a, b = k.split("-")
        rows.append((f"{a} vs {b}", v["mean_diff"], v["ci95"], "sixty", pf(v["p_tost"]), pf(v["p_t_holm"])))
    fig, ax = plt.subplots(figsize=(3.35, 2.6))
    y = np.arange(len(rows))[::-1].astype(float)
    y[len(eq["fine_pairs"]):] -= 0.6                                            # separación entre bloques
    ax.axvspan(-margin, margin, color=GRID, alpha=0.55, lw=0, zorder=0)
    ax.axvline(0, color=INK2, lw=0.6, zorder=1)
    from matplotlib.transforms import blended_transform_factory
    tr = blended_transform_factory(ax.transAxes, ax.transData)
    for yi, (lab, m, ci, kind, p1, p2) in zip(y, rows):
        col, mk = (C["blue"], "o") if kind == "fine" else (C["orange"], "s")
        ax.plot(ci, [yi, yi], color=col, lw=1.6, solid_capstyle="round", zorder=2)
        ax.plot(m, yi, marker=mk, ms=4.8, color=col, mec="white", mew=0.8, zorder=3)
        ax.text(1.04, yi, p1, transform=tr, fontsize=6.2, va="center", ha="left", color=INK, clip_on=False)
        ax.text(1.24, yi, p2, transform=tr, fontsize=6.2, va="center", ha="left", color=INK, clip_on=False)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlabel(r"$\Delta$ MAE (veh/min), first $-$ second resolution")
    ax.text(-margin + 0.004, y[0] + 0.75, f"$\\pm${margin:.2f} veh/min margin", ha="left", va="bottom",
            fontsize=6.3, color=INK2)
    nf = len(eq["fine_pairs"])
    hy = y[0] + 0.75
    ax.text(1.04, hy, r"$p_{\mathrm{TOST}}$", transform=tr, fontsize=6.2, va="bottom", ha="left", color=INK2)
    ax.text(1.24, hy, r"$p_{\mathrm{Holm}}$", transform=tr, fontsize=6.2, va="bottom", ha="left", color=INK2)
    # bloques (azul: 1–30 min con IC90 / TOST; naranja: pares con 60 min con IC95) — explicado en el pie
    ax.set_xlim(-0.16, 0.31)
    ax.set_ylim(y[-1] - 0.7, y[0] + 1.3)
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    save(fig, "fig_cpt_equiv")


# ── Figura 3: baselines por resolución ───────────────────────────────────────

def fig_baselines(summ):
    t8 = summ["table8"]
    meth = [("model", "BiLSTM-Att", C["blue"], "o", "-"),
            ("persistence", "Persistence", C["orange"], "s", "--"),
            ("seasonal_naive", "Seasonal naïve", C["aqua"], "^", ":"),
            ("historical_average", "Historical avg.", C["yellow"], "D", "-.")]
    H = [1, 3, 6]
    fig, axes = plt.subplots(1, len(RES), figsize=(7.0, 1.85), sharey=False)
    for ax, r in zip(axes, RES):
        for key, lab, col, mk, ls in meth:
            v = []
            for h in H:
                rr = [x for x in t8 if x["res"] == r and x["h"] == h]
                if len(rr) != 2:
                    raise SystemExit(f"Tabla 8 incompleta a {r} min, h={h}")
                v.append(np.mean([x[key][0] if key == "model" else x[key] for x in rr]))
            ax.plot(range(3), v, color=col, marker=mk, ms=3.8, ls=ls, lw=1.2, mec="white", mew=0.6, label=lab)
        ax.set_xticks(range(3), [f"{h}\n({h * r})" for h in H])
        ax.set_title(f"{r} min", color=INK)
        ax.set_ylim(bottom=0)
        grid_y(ax)
    axes[0].set_ylabel("NMAE (%)")
    fig.supxlabel("Horizon h (steps; lead time in min)", fontsize=7, y=0.02)
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig_baselines")


# ── Figura 4: ablación ───────────────────────────────────────────────────────

def fig_ablation(summ):
    t10 = summ["table10"]
    var = [("no_attention", "No attention", C["blue"], "o"), ("unidirectional", "Unidirectional", C["orange"], "s")]
    fig, ax = plt.subplots(figsize=(3.35, 3.0))
    labels, ys = [], []
    y = 0.0
    for r in RES:
        for lane in LANES:
            for j, (v, lab, col, mk) in enumerate(var):
                t = t10[f"{r}min_{lane}_{v}"]
                d, lo, hi = -t["delta"], -t["ci95"][1], -t["ci95"][0]          # variante − completo (pp)
                yy = y - 0.28 * j
                ax.plot([lo, hi], [yy, yy], color=col, lw=1.4, solid_capstyle="round")
                ax.plot(d, yy, marker=mk, ms=4, color=col, mec="white", mew=0.7,
                        label=lab if (r, lane) == (RES[0], LANES[0]) else None)
            labels.append(f"{r} min · L{lane[-1]}")
            ys.append(y - 0.14)
            y -= 1.0
        y -= 0.4
    ax.axvline(0, color=INK2, lw=0.6)
    ax.set_yticks(ys, labels)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(r"$\Delta$NMAE (pp), ablated variant $-$ full model (95% CI)")
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    fig.tight_layout()
    save(fig, "fig_ablation")


def main():
    summ = load("summary_main_v4.json")
    sweep = load("main_v4_sweep_results.json")
    iso = load("main_v4_iso_results.json")
    cpt = load("cpt_controlled_v4_results.json")
    st = load("stats_cpt_v4.json")
    print("Generando figuras:")
    M = fig_designs(sweep, iso, cpt)
    fig_cpt_equiv(st)
    fig_baselines(summ)
    fig_ablation(summ)
    lines = ["% Generado por app/make_figs_v4.py — NO editar a mano"]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()]
    (OUT / "figs_numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("OK")


if __name__ == "__main__":
    main()
