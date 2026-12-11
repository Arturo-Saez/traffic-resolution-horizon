"""extract_station.py — Extrae UNA estación de los zips anuales de NDW, sin filtrar por flujo.

Lee intensiteit-snelheid-export.csv dentro de cada zip (en streaming, sin descomprimir a
disco), se queda con la estación indicada, comprueba qué año contiene realmente cada zip
(los nombres de fichero pueden no coincidir), elimina duplicados y escribe un CSV limpio.

Reglas de limpieza (documentar en el artículo)
  - Unidades: gem_intensiteit de NDW está en veh/h por minuto → se divide entre 60 (veh/min).
  - Error de medida (data_error_intensiteit = 1 o intensidad < 0)       → intensidad y velocidad NaN.
  - Exclusión NDW por desviación de flujo (traffic_flow_deviation = tfd) → intensidad y velocidad NaN.
  - Flujo cero (sin vehículos): la intensidad 0 es una observación VÁLIDA; la velocidad
    no está definida → NaN.
  - NO se aplica ningún umbral de flujo (el filtro antiguo de ≥ 540 veh/h se elimina).
  - Se conservan todos los minutos (también los NaN) y una columna 'estado'
    ∈ {ok, cero, error, tfd} para la contabilidad de datos.

USO (desde app/):
    python extract_station.py --zips datos/2021.zip datos/2022.zip datos/2023.zip datos/2024.zip datos/2025.zip
SALIDA:
    datos/station_<id>_raw_clean.csv     (+ datos/station_<id>_extract_report.json)
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

STATION = "RWS01_MONIBAS_0011hrl0464ra"
MEMBER = "intensiteit-snelheid-export.csv"
USECOLS = ["id_meetlocatie", "start_meetperiode", "rijstrook_rijbaan", "voertuigcategorie",
           "gem_intensiteit", "gem_snelheid", "data_error_intensiteit", "data_error_snelheid",
           "traffic_flow_deviation_exclusions"]


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_station(zpath: Path, station: str) -> pd.DataFrame:
    parts = []
    with zipfile.ZipFile(zpath) as z, z.open(MEMBER) as fh:
        txt = io.TextIOWrapper(fh, encoding="utf-8")
        for ch in pd.read_csv(txt, usecols=USECOLS, chunksize=2_000_000, low_memory=False,
                              dtype={"traffic_flow_deviation_exclusions": "string"}):
            parts.append(ch[ch["id_meetlocatie"] == station])
    df = pd.concat(parts, ignore_index=True)
    df["start_meetperiode"] = pd.to_datetime(df["start_meetperiode"])
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zips", nargs="+", required=True)
    ap.add_argument("--station", default=STATION)
    ap.add_argument("--out-dir", default="datos")
    a = ap.parse_args()

    rep: dict = {"station": a.station, "zips": {}}
    seen_hash: dict[str, str] = {}
    frames = []
    for zp in map(Path, a.zips):
        h = md5(zp)
        info = {"md5": h}
        if h in seen_hash:
            info["duplicate_of"] = seen_hash[h]
            print(f"[AVISO] {zp.name} es idéntico a {seen_hash[h]} → se ignora")
            rep["zips"][zp.name] = info
            continue
        seen_hash[h] = zp.name
        df = read_station(zp, a.station)
        years = sorted(df["start_meetperiode"].dt.year.unique().tolist())
        info.update(rows=len(df), years_in_data=years,
                    first=str(df["start_meetperiode"].min()), last=str(df["start_meetperiode"].max()))
        if str(years[0]) not in zp.stem:
            print(f"[AVISO] {zp.name} contiene datos de {years}, no del año de su nombre")
        rep["zips"][zp.name] = info
        print(f"{zp.name}: {len(df)} filas, años {years}")
        frames.append(df)

    d = pd.concat(frames, ignore_index=True)
    vc = set(d["voertuigcategorie"].unique())
    if vc != {"anyVehicle"}:
        raise SystemExit(f"Categorías de vehículo inesperadas: {vc}")
    n0 = len(d)
    d = d.drop_duplicates(["start_meetperiode", "rijstrook_rijbaan"], keep="first")
    rep["duplicates_removed"] = n0 - len(d)

    err = (d["data_error_intensiteit"] == 1) | (d["gem_intensiteit"] < 0)
    tfd = d["traffic_flow_deviation_exclusions"].notna()
    zero = (d["gem_intensiteit"] == 0) & ~err & ~tfd
    estado = np.select([tfd, err, zero], ["tfd", "error", "cero"], default="ok")
    q = (d["gem_intensiteit"] / 60.0).where(~err & ~tfd)
    v = d["gem_snelheid"].where(~err & ~tfd & (d["gem_intensiteit"] > 0) & (d["gem_snelheid"] > 0))
    out = pd.DataFrame({"id_meetlocatie": d["id_meetlocatie"], "start_meetperiode": d["start_meetperiode"],
                        "rijstrook_rijbaan": d["rijstrook_rijbaan"], "gem_intensiteit": q,
                        "gem_snelheid": v, "estado": estado}).sort_values(["rijstrook_rijbaan", "start_meetperiode"])

    years = sorted(out["start_meetperiode"].dt.year.unique().tolist())
    rep["years"] = years
    rep["missing_years"] = [y for y in range(years[0], years[-1] + 1) if y not in years]
    rep["estado_counts"] = out["estado"].value_counts().to_dict()
    rep["rows"] = len(out)
    rep["timestamps"] = ("hora local (Europe/Amsterdam): falta la hora 02:00–02:59 del último domingo de "
                         "marzo; el día del cambio de octubre tiene 1440 minutos (la hora repetida no aparece duplicada)")
    od = Path(a.out_dir)
    f_csv = od / f"station_{a.station.split('_')[-1]}_raw_clean.csv"
    out.to_csv(f_csv, index=False)
    (od / f"station_{a.station.split('_')[-1]}_extract_report.json").write_text(
        json.dumps(rep, indent=2, default=str), encoding="utf-8")
    print(json.dumps(rep, indent=2, default=str))
    if rep["missing_years"]:
        print(f"[AVISO] faltan años completos: {rep['missing_years']}")
    print(f"→ {f_csv}")


if __name__ == "__main__":
    main()
