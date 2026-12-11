"""data_v4.py — Pipeline único sobre los datos EN CRUDO (24 h, sin umbral de flujo).

Sirve a los tres experimentos del artículo:
  target="step"  barrido principal / ablación (horizontes en pasos de la resolución)
  target="bin"   iso-horizonte (un horizonte fijo en minutos físicos → paso = H / r)
  target="cpt"   Common Physical Target (media de los 60 min siguientes, datos de 1 min)

Datos de entrada: datos/station_<id>_raw_clean.csv generado por extract_station.py
  gem_intensiteit en veh/min (0 = minuto sin vehículos, VÁLIDO; NaN = error/tfd/ausente)
  gem_snelheid en km/h (NaN cuando no hay vehículos o en error/tfd)

Reglas (todas verificadas en _self_check):
  P1  Escaladores ajustados solo con filas de contexto de train.
  P2  Imputación solo de huecos interiores ≤ IMPUTE_LIMIT bins, dentro de cada partición.
  P3  Ventanas por timestamp, contiguas, contexto físico fijo (120 min).
  P4  Velocidad de ENTRADA en bins sin vehículos: último valor válido anterior (causal).
      La velocidad TARGET en esos bins queda NaN y se enmascara en la pérdida y las métricas.
  P5  G1: el último bin de contexto debe estar observado en bruto (intensidad no NaN y
      velocidad de entrada definida sin usar datos posteriores).
  P6  G2: contexto y targets dentro de la misma partición (split por tiempo, fronteras comunes).
  P7  Target de intensidad bruto con cobertura ≥ MIN_COVERAGE de minutos observados.
  P8  Sin selección por el valor del target (no hay umbral de flujo).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

from data import FEATURE_COLS, add_features

CONTEXT_MIN = 120
IMPUTE_LIMIT = 12
MIN_COVERAGE = 0.75
TRAIN_RATIO, VAL_RATIO = 0.70, 0.15
CPT_H_MIN = 60
SPLITS = ("tr", "va", "te")


# ── carga ─────────────────────────────────────────────────────────────────────

def load_station_clean(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["start_meetperiode"],
                     dtype={"rijstrook_rijbaan": "string", "estado": "string"})
    need = {"start_meetperiode", "rijstrook_rijbaan", "gem_intensiteit", "gem_snelheid", "estado"}
    if not need <= set(df.columns):
        raise SystemExit(f"{path} no es un fichero de extract_station.py (faltan {need - set(df.columns)})")
    if (df["gem_intensiteit"] < 0).any():
        raise SystemExit("Intensidades negativas: el fichero no está limpio")
    if df.duplicated(["start_meetperiode", "rijstrook_rijbaan"]).any():
        raise SystemExit("Minutos duplicados en el fichero de datos")
    return df


def lane_1min(raw: pd.DataFrame, lane: str) -> pd.DataFrame:
    s = raw.loc[raw["rijstrook_rijbaan"] == lane].set_index("start_meetperiode")[["gem_intensiteit", "gem_snelheid"]]
    return s.sort_index()


def aggregate(s1: pd.DataFrame, res: int, grid: pd.DatetimeIndex) -> pd.DataFrame:
    """Agrega a res minutos: intensidad = media de minutos observados (ceros incluidos);
    velocidad = media ponderada por flujo (NaN si no pasó ningún vehículo); cobertura."""
    q, v = s1["gem_intensiteit"], s1["gem_snelheid"]
    qv = (q * v).where(q > 0, 0.0).where(q.notna())          # minutos sin vehículos aportan 0
    r = f"{res}min"
    out = pd.DataFrame({"q": q.resample(r).mean(), "qsum": q.resample(r).sum(min_count=1),
                        "qv": qv.resample(r).sum(min_count=1), "n": q.resample(r).count()})
    out = out.reindex(grid)
    spd = (out["qv"] / out["qsum"]).where(out["qsum"] > 0)
    return pd.DataFrame({"gem_intensiteit": out["q"], "gem_snelheid": spd,
                         "coverage": out["n"].fillna(0) / res}, index=grid)


def cpt_targets(s1: pd.DataFrame, grid1: pd.DatetimeIndex, h: int = CPT_H_MIN) -> pd.DataFrame:
    """Para cada minuto T: media de intensidad y velocidad ponderada en [T, T+h)."""
    q = s1["gem_intensiteit"].reindex(grid1)
    v = s1["gem_snelheid"].reindex(grid1)
    qv = (q * v).where(q > 0, 0.0).where(q.notna())
    fwd = lambda x, f: getattr(x[::-1].rolling(h, min_periods=1), f)()[::-1]   # ventana [T, T+h)
    n = q.notna().astype(float)[::-1].rolling(h, min_periods=1).sum()[::-1]
    qs = fwd(q, "sum")
    tq = (qs / n).where(n >= MIN_COVERAGE * h)
    tv = (fwd(qv, "sum") / qs).where((qs > 0) & (n >= MIN_COVERAGE * h))
    # la ventana debe caber entera en la rejilla
    tail = np.arange(len(grid1)) > len(grid1) - h
    tq[tail], tv[tail] = np.nan, np.nan
    return pd.DataFrame({"int": tq, "spd": tv}, index=grid1)


# ── utilidades ────────────────────────────────────────────────────────────────

def split_boundaries(raw, lane):
    t = raw.loc[raw["rijstrook_rijbaan"] == lane, "start_meetperiode"]
    t0, t1 = t.min().floor("h"), (t.max() + pd.Timedelta(minutes=1)).ceil("h")
    span = t1 - t0
    return t0, (t0 + span * TRAIN_RATIO).floor("h"), (t0 + span * (TRAIN_RATIO + VAL_RATIO)).floor("h"), t1


def _short_gaps(seg: pd.DataFrame, limit: int) -> tuple[pd.DataFrame, int]:
    na = seg.isna().any(axis=1)
    run = (na != na.shift()).cumsum()
    fill = na & (na.groupby(run).transform("size") <= limit)
    imp = seg.interpolate(method="time", limit_area="inside")
    out = seg.copy()
    out[fill] = imp[fill]
    return out, int((fill & out.notna().all(axis=1)).sum())


def _gap_runs(na: np.ndarray, limit: int) -> tuple[np.ndarray, list]:
    """Máscara de bins de huecos interiores ≤ limit (los que se interpolan) y longitudes
    de los huecos largos (> limit), contando solo huecos con datos a ambos lados."""
    fill = np.zeros(len(na), bool)
    long_runs = []
    if not na.any():
        return fill, long_runs
    d = np.diff(np.r_[0, na.astype(np.int8), 0])
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    for a, b in zip(starts, ends):
        interior = a > 0 and b < len(na)
        if not interior:
            continue
        if b - a <= limit:
            fill[a:b] = True
        else:
            long_runs.append(int(b - a))
    return fill, long_runs


@dataclass
class DS:
    lane: str
    resolution_min: int
    context_steps: int
    target: str
    horizons: list[int]                 # pasos (step/bin) o [60] minutos (cpt)
    times: pd.DatetimeIndex
    X: np.ndarray
    origins: dict
    Y: dict                             # (N, H, 2) físicos; velocidad puede ser NaN
    Y_scaled: dict
    last_obs: dict                      # (N, 2) último bin de contexto (entrada)
    feat_scaler: RobustScaler
    tgt_scaler: RobustScaler
    boundaries: dict
    raw_int: np.ndarray
    raw_spd: np.ndarray
    coverage: np.ndarray
    part: np.ndarray
    report: dict = field(default_factory=dict)

    def origin_times(self, s):
        return self.times[self.origins[s]]


# ── constructor ───────────────────────────────────────────────────────────────

ZERO_SPEED_MODES = ("ffill", "median", "ffill15")
FFILL_MAX_AGE_MIN = 15


def build(raw, lane, res, target="step", horizons=(1, 3, 6), context_min=CONTEXT_MIN, caps=None,
          hourly_origins=False, keep=None, country="NL", zero_speed="ffill") -> DS:
    """keep: {split: DatetimeIndex} para restringir los orígenes (intersección CPT).

    zero_speed: velocidad de ENTRADA en bins sin vehículos (solo para la sensibilidad
      del punto 8; el artículo usa "ffill"):
        "ffill"   último valor observado (causal) — valor por defecto, P4;
        "median"  mediana de la velocidad observada en train a esta resolución (constante);
        "ffill15" último valor si tiene ≤ 15 min de antigüedad; si no, la mediana de train.
    """
    if zero_speed not in ZERO_SPEED_MODES:
        raise ValueError(f"zero_speed debe ser uno de {ZERO_SPEED_MODES}")
    if context_min % res:
        raise ValueError("contexto no múltiplo de la resolución")
    ctx = context_min // res
    caps = caps or {}
    horizons = [CPT_H_MIN] if target == "cpt" else list(horizons)
    t0, b1, b2, t1 = split_boundaries(raw, lane)
    grid = pd.date_range(t0, t1 - pd.Timedelta(minutes=res), freq=f"{res}min")
    n = len(grid)
    s1 = lane_1min(raw, lane)
    agg = aggregate(s1, res, grid)
    raw_int = agg["gem_intensiteit"].to_numpy(float)
    raw_spd = agg["gem_snelheid"].to_numpy(float)
    cov = agg["coverage"].to_numpy(float)
    part = np.select([grid < b1, grid < b2, grid < t1], [0, 1, 2], -1).astype(np.int8)
    spd_median_tr = float(np.nanmedian(raw_spd[(part == 0) & (raw_int > 0)]))

    feat = np.full((n, len(FEATURE_COLS)), np.nan, np.float32)
    spd_in = np.full(n, np.nan)
    n_imp = n_zero_ffill = 0
    # contabilidad (solo informes; no altera ningún cálculo)
    imp_mask = np.zeros(n, bool)
    ff_mask = np.zeros(n, bool)
    ff_age = np.full(n, np.nan)                              # minutos desde la última velocidad observada
    long_runs = {}
    for p in range(3):
        m = part == p
        seg = agg.loc[m, ["gem_intensiteit", "gem_snelheid"]].copy()
        # P4: velocidad de entrada en bins sin vehículos = último valor válido (causal)
        nov = (seg["gem_intensiteit"] == 0) | (seg["gem_intensiteit"].notna() & seg["gem_snelheid"].isna())
        ff = seg["gem_snelheid"].ffill()
        last_t = pd.Series(np.where(seg["gem_snelheid"].notna(), np.arange(len(seg)), np.nan)).ffill().to_numpy()
        age_min = (np.arange(len(seg)) - last_t) * res
        if zero_speed == "ffill":
            seg.loc[nov, "gem_snelheid"] = ff[nov]
        elif zero_speed == "median":
            seg.loc[nov, "gem_snelheid"] = spd_median_tr
        else:
            recent = pd.Series(age_min <= FFILL_MAX_AGE_MIN, index=seg.index) & ff.notna()
            seg.loc[nov & recent, "gem_snelheid"] = ff[nov & recent]
            seg.loc[nov & ~recent, "gem_snelheid"] = spd_median_tr
        filled = (nov & seg["gem_snelheid"].notna()).to_numpy()
        n_zero_ffill += int(filled.sum())
        mi = np.flatnonzero(m)
        ff_mask[mi[filled]] = True
        ff_age[mi[filled]] = age_min[filled]
        spd_in[m] = seg["gem_snelheid"].to_numpy()
        fm, lr = _gap_runs(seg.isna().any(axis=1).to_numpy(), IMPUTE_LIMIT)
        long_runs[p] = lr
        seg, k = _short_gaps(seg, IMPUTE_LIMIT)               # P2
        imp_mask[mi[fm & seg.notna().all(axis=1).to_numpy()]] = True
        n_imp += k
        f = add_features(seg.dropna(), country=country)
        idx = f.index
        bad = np.zeros(len(idx), bool)
        for lag in range(1, 6):
            dk = np.asarray((idx[lag:] - idx[:-lag]) / pd.Timedelta(minutes=1), float)
            bad |= np.r_[np.full(lag, True), dk != lag * res]
        f = f.loc[~bad]
        feat[grid.get_indexer(f.index)] = f[FEATURE_COLS].to_numpy(np.float32)
    valid = ~np.isnan(feat).any(axis=1)

    # targets
    hmax_bins = (CPT_H_MIN // res) if target == "cpt" else max(horizons)
    i = np.arange(ctx, n - hmax_bins + 1)
    if target == "cpt":
        grid1 = pd.date_range(t0, t1 - pd.Timedelta(minutes=1), freq="min")
        ct = cpt_targets(s1, grid1)
        T = grid[i]
        ti = ct.reindex(T)
        Yi = np.stack([ti["int"].to_numpy(), ti["spd"].to_numpy()], -1)[:, None, :]
        tgt_ok = ~np.isnan(Yi[:, 0, 0])
    else:
        tix = i[:, None] + np.asarray(horizons)[None, :] - 1
        Yi = np.stack([raw_int[tix], raw_spd[tix]], -1)
        tgt_ok = ((cov[tix] >= MIN_COVERAGE) & ~np.isnan(raw_int[tix])).all(axis=1)   # P7 (vel. puede ser NaN)

    cs = np.r_[0, np.cumsum(valid)]
    ctx_ok = (cs[i] - cs[i - ctx]) == ctx                                   # P3
    g1 = ~np.isnan(raw_int[i - 1]) & ~np.isnan(spd_in[i - 1])             # P5
    g2 = (part[i - ctx] == part[i + hmax_bins - 1]) & (part[i - ctx] >= 0)  # P6
    hourly = (grid[i].minute == 0) if hourly_origins else np.ones(len(i), bool)
    ok = ctx_ok & g1 & g2 & tgt_ok & np.asarray(hourly)

    rep = {"zero_speed": zero_speed, "spd_median_train": spd_median_tr, "grid_bins": n, "raw_nan_bins": int(np.isnan(raw_int).sum()),
           "zero_flow_bins": int((raw_int == 0).sum()), "zero_flow_speed_ffilled": n_zero_ffill,
           "imputed_bins": n_imp, "candidates": int(len(i)),
           "drop_context": int((~ctx_ok).sum()), "drop_G1": int((ctx_ok & ~g1).sum()),
           "drop_G2": int((ctx_ok & g1 & ~g2).sum()), "drop_target": int((ctx_ok & g1 & g2 & ~tgt_ok).sum())}

    assert int(imp_mask.sum()) == n_imp, "contabilidad de interpolación inconsistente"
    # Contabilidad por partición (revisión del director, punto 8)
    imp_cs = np.r_[0, np.cumsum(imp_mask)]
    ctx_imp = imp_cs[i] - imp_cs[i - ctx]                               # bins interpolados en el contexto
    ff_cs = np.r_[0, np.cumsum(ff_mask)]
    ctx_ff = ff_cs[i] - ff_cs[i - ctx]
    bp = {}
    for s, p in zip(SPLITS, range(3)):
        m = part == p
        mi = part[i] == p
        lr = np.asarray(long_runs[p], int)
        ages = ff_age[m & ff_mask]
        kept = ok & mi
        bp[s] = {"bins": int(m.sum()), "observed_int": int((m & ~np.isnan(raw_int)).sum()),
                 "zero_flow": int((m & (raw_int == 0)).sum()), "missing_int": int((m & np.isnan(raw_int)).sum()),
                 "imputed": int((m & imp_mask).sum()),
                 "long_gaps_n": int(len(lr)), "long_gaps_bins": int(lr.sum()) if len(lr) else 0,
                 "long_gaps_max_bins": int(lr.max()) if len(lr) else 0,
                 "long_gaps_bins_excl_max": int(lr.sum() - lr.max()) if len(lr) else 0,
                 "spd_input_ffilled": int((m & ff_mask).sum()),
                 "spd_input_ffill_age_min": ({"p50": float(np.median(ages)), "p95": float(np.percentile(ages, 95)),
                                              "max": float(ages.max())} if len(ages) else None),
                 "candidates": int(mi.sum()),
                 "drop_context": int((mi & ~ctx_ok).sum()), "drop_G1": int((mi & ctx_ok & ~g1).sum()),
                 "drop_G2": int((mi & ctx_ok & g1 & ~g2).sum()),
                 "drop_target": int((mi & ctx_ok & g1 & g2 & ~tgt_ok).sum()),
                 "drop_not_hourly": int((mi & ctx_ok & g1 & g2 & tgt_ok & ~np.asarray(hourly)).sum()),
                 "eligible": int(kept.sum()),
                 "eligible_ctx_with_imputed": int((kept & (ctx_imp > 0)).sum()),
                 "eligible_ctx_imputed_share": float(ctx_imp[kept].sum() / (kept.sum() * ctx)) if kept.any() else 0.0,
                 "eligible_ctx_with_ffill": int((kept & (ctx_ff > 0)).sum()),
                 "eligible_spd_target_masked": int(np.isnan(Yi[kept][..., 1]).any(axis=1).sum()) if kept.any() else 0}
    if target == "cpt":
        q1 = s1["gem_intensiteit"].reindex(grid1)
        nobs = q1.notna().astype(float)[::-1].rolling(CPT_H_MIN, min_periods=1).sum()[::-1].reindex(grid[i]).to_numpy()
        for s, p in zip(SPLITS, range(3)):
            hh = (part[i] == p) & (grid[i].minute == 0) & g2
            any_obs = hh & (nobs > 0)
            bp[s]["cpt_hourly_slots"] = int(hh.sum())
            bp[s]["cpt_slots_with_any_obs"] = int(any_obs.sum())
            bp[s]["cpt_target_cov_ok"] = int((hh & (nobs >= MIN_COVERAGE * CPT_H_MIN)).sum())
            bp[s]["cpt_target_full_60"] = int((hh & (nobs >= CPT_H_MIN)).sum())
    origins, Y, last = {}, {}, {}
    for s, p in zip(SPLITS, range(3)):
        mm = ok & (part[i] == p)
        sel, ysel = i[mm], Yi[mm]
        if keep is not None:
            kk = np.isin(grid[sel], keep[s])
            sel, ysel = sel[kk], ysel[kk]
        rep[f"n_{s}_all"] = int(len(sel))
        bp[s]["final_before_caps"] = int(len(sel))
        cap = caps.get(s)
        if cap and len(sel) > cap:
            j = np.linspace(0, len(sel) - 1, cap).round().astype(int)
            sel, ysel = sel[j], ysel[j]
        rep[f"n_{s}"] = int(len(sel))
        origins[s], Y[s] = sel, ysel.astype(np.float32)
        last[s] = np.stack([raw_int[sel - 1], spd_in[sel - 1]], -1).astype(np.float32)

    rep["by_part"] = bp
    d = np.zeros(n + 1, np.int64)
    np.add.at(d, origins["tr"] - ctx, 1)
    np.add.at(d, origins["tr"], -1)
    tr_rows = np.cumsum(d[:-1]) > 0
    assert (part[tr_rows] == 0).all()
    fs = RobustScaler().fit(feat[tr_rows])
    ytr = Y["tr"].reshape(-1, 2)
    ts = RobustScaler().fit(ytr)                     # RobustScaler ignora NaN al ajustar
    X = np.full_like(feat, np.nan)
    X[valid] = fs.transform(feat[valid]).astype(np.float32)
    Ys = {s: ts.transform(Y[s].reshape(-1, 2)).reshape(Y[s].shape).astype(np.float32) for s in SPLITS}

    ds = DS(lane, res, ctx, target, horizons, grid, X, origins, Y, Ys, last, fs, ts,
            {"start": str(t0), "val_start": str(b1), "test_start": str(b2), "end": str(t1)},
            raw_int, raw_spd, cov, part, rep)
    _self_check(ds, spd_in, hmax_bins)
    return ds


def _self_check(ds: DS, spd_in, hmax_bins):
    ctx, res = ds.context_steps, ds.resolution_min
    b = [pd.Timestamp(ds.boundaries[k]) for k in ("start", "val_start", "test_start", "end")]
    for k, s in enumerate(SPLITS):
        o = ds.origins[s]
        if not len(o):
            raise ValueError(f"{ds.lane}/{res}min/{ds.target}: partición {s} vacía")
        T = ds.times[o]
        assert (T - pd.Timedelta(minutes=ctx * res) >= b[k]).all()
        assert (T + pd.Timedelta(minutes=hmax_bins * res) <= b[k + 1]).all()
        sub = o[np.linspace(0, len(o) - 1, min(len(o), 20000)).round().astype(int)]
        assert not np.isnan(ds.X[sub[:, None] + np.arange(-ctx, 0)[None, :]]).any()
        assert not np.isnan(ds.raw_int[o - 1]).any() and not np.isnan(spd_in[o - 1]).any()
        assert not np.isnan(ds.Y[s][..., 0]).any()          # intensidad siempre definida
        assert (ds.Y[s][..., 0] >= 0).all()


def build_cpt_set(raw, lane, resolutions, caps=None):
    """CPT: orígenes horarios IDÉNTICOS en las 5 resoluciones (train, val y test)."""
    first = {r: build(raw, lane, r, target="cpt", hourly_origins=True) for r in resolutions}
    keep = {}
    for s in SPLITS:
        inter = None
        for ds in first.values():
            t = ds.origin_times(s)
            inter = t if inter is None else inter.intersection(t)
        keep[s] = inter
    out = {r: build(raw, lane, r, target="cpt", hourly_origins=True, keep=keep, caps=caps) for r in resolutions}
    ref = out[min(out)]
    rep = {"lane": lane, "n": {s: int(len(ref.origins[s])) for s in SPLITS}, "pass": True}
    for r, ds in out.items():
        for s in SPLITS:
            same = ds.origin_times(s).equals(ref.origin_times(s))
            key = f"{r}_{s}"
            if not same:
                rep["pass"] = False
                for k in ("max_abs_target_diff", "max_abs_diff_int", "max_abs_diff_spd"):
                    rep.setdefault(k, {})[key] = float("nan")
                rep.setdefault("spd_nan_mask_equal", {})[key] = False
                continue
            yi, ri = ds.Y[s][..., 0], ref.Y[s][..., 0]          # intensidad, veh/min
            ys, rs = ds.Y[s][..., 1], ref.Y[s][..., 1]          # velocidad, km/h (NaN sin vehículos)
            mask_eq = bool(np.array_equal(np.isnan(ys), np.isnan(rs)))
            both = ~np.isnan(ys) & ~np.isnan(rs)
            d_int = float(np.max(np.abs(yi - ri))) if yi.size else 0.0
            d_spd = float(np.max(np.abs(ys[both] - rs[both]))) if both.any() else 0.0
            ok = (not np.isnan(yi).any()) and d_int <= 1e-6 and mask_eq and d_spd <= 1e-4
            if not ok:
                rep["pass"] = False
            rep.setdefault("max_abs_diff_int", {})[key] = d_int          # veh/min
            rep.setdefault("max_abs_diff_spd", {})[key] = d_spd          # km/h, sobre targets con velocidad definida
            rep.setdefault("spd_nan_mask_equal", {})[key] = mask_eq
            rep.setdefault("spd_target_defined_frac", {})[key] = float(both.mean()) if both.size else float("nan")
            # clave antigua (mezclaba unidades); se mantiene solo por compatibilidad = intensidad
            rep.setdefault("max_abs_target_diff", {})[key] = d_int
        rep.setdefault("drops_first_pass", {})[r] = first[r].report
    if not rep["pass"]:
        raise AssertionError(f"CPT {lane}: orígenes o targets no idénticos entre resoluciones")
    return out, rep
