# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "rasterio", "geopandas", "shapely"]
# ///
"""Build the browser data for Radius Atlas.

Outputs (web/data):
  pop.f32.gz      population per 5-arc-minute cell, row-major from 90N/180W, float32
  zone.u16.gz     country index per cell (0 = none), uint16
  countries.json  per-country attributes, index-aligned with zone values
  cities.json     populated places [name, lon, lat, pop]
  meta.json       grid shape, sources, vintages

Run:  uv run pipeline/aggregate_pop.py && uv run pipeline/build.py
"""
from __future__ import annotations

import csv
import os
import gzip
import html
import json
import re
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio import features
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "raw"
OUT = ROOT / "web" / "data"
OUT.mkdir(parents=True, exist_ok=True)

W, H = 4320, 2160  # 5 arc-minutes
CELL = 360 / W
TRANSFORM = from_origin(-180, 90, CELL, CELL)

sys.path.insert(0, str(Path(__file__).parent))
from factbook import load_factbook  # noqa: E402


def build_population() -> np.ndarray:
    """Read the 5-arc-minute population grid written by aggregate_pop.py."""
    with rasterio.open(RAW / "ghspop" / "pop_5min.tif") as src:
        assert src.shape == (H, W), src.shape
        return src.read(1).astype(np.float64)


def build_gdp(pop: np.ndarray) -> tuple[np.ndarray, int]:
    """GDP (PPP) per cell = Kummu et al. admin-2 GDP per capita x our population. 0 where no estimate."""
    path = RAW / "kummu" / "gdp_pc_adm2.tif"
    if os.environ.get("SKIP_GDP") or not path.exists():
        return None, None
    pc = np.zeros((H, W), dtype=np.float64)
    with rasterio.open(path) as src:
        band = src.count  # last band = latest year
        year = 1990 + band - 1
        print("gdp source", src.shape, src.crs, "bands", src.count, "-> year", year)
        reproject(
            source=rasterio.band(src, band), destination=pc, dst_transform=TRANSFORM, dst_crs="EPSG:4326",
            dst_nodata=0, resampling=Resampling.nearest,
        )
    pc[~np.isfinite(pc) | (pc < 0)] = 0
    gdp = pc * pop
    print(f"gdp covers {pop[pc > 0].sum() / pop.sum():.1%} of people; world mean ${gdp.sum() / pop[pc > 0].sum():,.0f}")
    return gdp, year


def build_zones(countries: gpd.GeoDataFrame) -> np.ndarray:
    # Burn large countries first so small ones are not painted over.
    order = countries.assign(_a=countries.geometry.area).sort_values("_a", ascending=False)
    shapes = [(geom, int(idx)) for geom, idx in zip(order.geometry, order["idx"])]
    centers = features.rasterize(shapes, out_shape=(H, W), transform=TRANSFORM, fill=0, dtype="uint16")
    touched = features.rasterize(
        shapes, out_shape=(H, W), transform=TRANSFORM, fill=0, dtype="uint16", all_touched=True
    )
    # Prefer the country under the cell centre; fall back to any country touching the cell.
    return np.where(centers > 0, centers, touched).astype("uint16")


def fill_unzoned(pop: np.ndarray, zone: np.ndarray) -> np.ndarray:
    """Populated cells with no country (coast, small islands): take the nearest zoned neighbour within 3 cells."""
    zone = zone.copy()
    for _ in range(3):
        miss = (pop > 0) & (zone == 0)
        if not miss.any():
            break
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            shifted = np.roll(np.roll(zone, dy, axis=0), dx, axis=1)
            take = miss & (zone == 0) & (shifted > 0)
            zone[take] = shifted[take]
    return zone


def load_undp() -> dict[str, dict]:
    path = next((RAW / "undp").glob("HDR25*.csv"))
    out = {}
    with open(path, encoding="latin-1") as f:
        for row in csv.DictReader(f):
            def num(key):
                for year in (2023, 2022, 2021):
                    v = row.get(f"{key}_{year}", "")
                    try:
                        return float(v)
                    except ValueError:
                        continue
                return None
            out[row["iso3"]] = {
                "hdi": num("hdi"), "gni": num("gnipc"), "le": num("le"),
                "mys": num("mys"), "eys": num("eys"), "gii": num("gii"), "ihdi": num("ihdi"),
            }
    return out


def norm(name: str) -> str:
    name = name.lower()
    name = re.sub(r"\(.*?\)", "", name)
    name = re.sub(r"\b(the|of|and|republic|democratic|federal|state|states|islands|island)\b", " ", name)
    return re.sub(r"[^a-z]", "", name)


FACTBOOK_ALIAS = {  # Natural Earth ADM0_A3 -> Factbook short name
    "USA": "United States", "COD": "Congo, Democratic Republic of the", "COG": "Congo, Republic of the",
    "PRK": "Korea, North", "KOR": "Korea, South", "MMR": "Burma", "CZE": "Czechia", "CIV": "Cote d'Ivoire",
    "BHS": "Bahamas, The", "GMB": "Gambia, The", "FSM": "Micronesia, Federated States of",
    "PSX": "West Bank", "SDS": "South Sudan", "TLS": "Timor-Leste", "SWZ": "Eswatini",
    "MKD": "North Macedonia", "CPV": "Cabo Verde", "VAT": "Holy See (Vatican City)", "TUR": "Turkey (Turkiye)",
    "SOL": "Somalia", "CYN": "Cyprus", "SAH": "Western Sahara", "KOS": "Kosovo", "FLK": "Falkland Islands (Islas Malvinas)",
    "STP": "Sao Tome and Principe", "MAC": "Macau", "HKG": "Hong Kong", "PN1": "Papua New Guinea",
    "KAS": "India", "ALD": "Finland", "GAZ": "Gaza Strip", "SRB": "Serbia", "BRN": "Brunei",
}
UNDP_ALIAS = {"PSX": "PSE", "GAZ": "PSE", "SDS": "SSD", "SOL": "SOM", "CYN": "CYP", "KAS": "IND", "ALD": "FIN", "PN1": "PNG"}


def main() -> None:
    ne = gpd.read_file(RAW / "ne" / "ne_10m_admin_0_countries.shp")
    ne = ne.sort_values("ADM0_A3").reset_index(drop=True)
    ne["idx"] = np.arange(1, len(ne) + 1)

    pop = build_population()
    zone = fill_unzoned(pop, build_zones(ne))
    total = pop.sum()
    gdp, gdp_year = build_gdp(pop)
    unzoned = pop[zone == 0].sum()
    print(f"world population {total/1e9:.3f} B; unzoned {unzoned/1e6:.2f} M")

    fb_by_name, fb_meta = load_factbook(RAW / "factbook")
    fb_norm = {norm(k): v for k, v in fb_by_name.items()}
    undp = load_undp()

    zone_pop = np.bincount(zone.ravel(), weights=pop.ravel(), minlength=len(ne) + 1)
    countries: list[dict | None] = [None]
    missing_fb, missing_undp = [], []
    for _, r in ne.iterrows():
        a3 = r["ADM0_A3"]
        fb = None
        if a3 in FACTBOOK_ALIAS:
            fb = fb_by_name.get(FACTBOOK_ALIAS[a3])
        if fb is None:
            for field in ("NAME_EN", "NAME", "ADMIN", "NAME_LONG", "BRK_NAME", "FORMAL_EN"):
                v = r.get(field)
                if isinstance(v, str) and norm(v) in fb_norm:
                    fb = fb_norm[norm(v)]
                    break
        iso = r["ISO_A3_EH"] if r["ISO_A3_EH"] != "-99" else a3
        u = undp.get(UNDP_ALIAS.get(a3, iso))
        p = float(zone_pop[r["idx"]])
        if fb is None and p > 1000:
            missing_fb.append((a3, r["NAME_EN"], round(p)))
        if u is None and p > 100000:
            missing_undp.append((a3, r["NAME_EN"], round(p)))
        c = {"a3": a3, "name": r["NAME"] or r["NAME_EN"], "pop": round(p)}
        c.update(u or {})
        c.update(fb or {})
        countries.append(c)

    print("no factbook match:", missing_fb)
    print("no UNDP match:", missing_undp)

    places = gpd.read_file(RAW / "ne" / "ne_10m_populated_places_simple.shp")
    places = places[places["pop_max"] >= 100000].sort_values("pop_max", ascending=False)
    cities = [[r["name"], round(r.geometry.x, 3), round(r.geometry.y, 3), int(r["pop_max"])] for _, r in places.iterrows()]

    (OUT / "pop.f32.gz").write_bytes(gzip.compress(pop.astype("<f4").tobytes(), 6))
    if gdp is not None:
        (OUT / "gdp.f32.gz").write_bytes(gzip.compress(gdp.astype("<f4").tobytes(), 6))
    (OUT / "zone.u16.gz").write_bytes(gzip.compress(zone.astype("<u2").tobytes(), 6))
    (OUT / "countries.json").write_text(json.dumps(countries, ensure_ascii=False, separators=(",", ":")))
    (OUT / "cities.json").write_text(json.dumps(cities, ensure_ascii=False, separators=(",", ":")))
    (OUT / "meta.json").write_text(json.dumps({
        "width": W, "height": H, "cell_deg": CELL, "world_pop": round(total),
        "sources": {
            "population": "GHSL GHS-POP R2023A, epoch 2025, 30 arc-second, summed to 5 arc-minute",
            "boundaries": "Natural Earth 10m admin 0",
            "income": f"Kummu, Kosonen & Masoumzadeh Sayyar, gridded GDP per capita (PPP) v4, {gdp_year} values, admin-2 level, CC BY 4.0",
            "hdi": "UNDP Human Development Report 2025 (2023 values)",
            "culture": f"CIA World Factbook, archive of {fb_meta['commit_date']}",
            "cities": "Natural Earth 10m populated places",
            "urban": "GHSL GHS-SMOD R2023A, epoch 2025, degree of urbanisation, 1 km",
        },
    }, indent=1))
    for f in sorted(OUT.iterdir()):
        print(f"{f.name:18s} {f.stat().st_size/1e6:7.2f} MB")


if __name__ == "__main__":
    main()
