# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "rasterio"]
# ///
"""Extra 5-arc-minute grids: local income (GNI), income inequality (Gini), climate class.

  gni.f32.gz    GNI (PPP) per cell = admin-1 GNI per capita x population   (Chrisendo, Kummu et al., Zenodo 16410778, CC BY 4.0)
  gini.u8.gz    admin-1 Gini of disposable income x 200, 0 = none          (same record)
  koppen.u8.gz  Koppen-Geiger class 1-30, 1991-2020, 0 = none             (Beck et al. 2023, CC BY 4.0)
"""
import gzip
import json
from pathlib import Path
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject

ROOT = Path(__file__).resolve().parent.parent
RAW, OUT = ROOT / "raw", ROOT / "web" / "data"
W, H = 4320, 2160
T = from_origin(-180, 90, 1 / 12, 1 / 12)


def to_grid(path: Path, band: int | None = None, dtype="float64") -> tuple[np.ndarray, int]:
    with rasterio.open(path) as src:
        b = band or src.count
        dst = np.zeros((H, W), dtype=dtype)
        reproject(rasterio.band(src, b), dst, dst_transform=T, dst_crs="EPSG:4326", dst_nodata=0, resampling=Resampling.nearest)
        print(path.name, src.shape, "bands", src.count, "used", b, src.descriptions[b - 1])
        return dst, b


with rasterio.open(RAW / "ghspop" / "pop_5min.tif") as src:
    pop = src.read(1).astype("float64")
sources = {}

p = RAW / "gini" / "gni_adm1.tif"
if p.exists():
    pc, b = to_grid(p)
    pc[~np.isfinite(pc) | (pc < 0)] = 0
    gni = pc * pop
    print(f"  gni covers {pop[pc > 0].sum() / pop.sum():.1%}; world mean ${gni.sum() / pop[pc > 0].sum():,.0f}")
    (OUT / "gni.f32.gz").write_bytes(gzip.compress(gni.astype("<f4").tobytes(), 6))
    sources["gni"] = f"Chrisendo, Kummu et al., subnational GNI per capita (PPP), {1990 + b - 1} values, admin-1 level, CC BY 4.0"

p = RAW / "gini" / "gini_adm1_disp.tif"
if p.exists():
    g, b = to_grid(p)
    g[~np.isfinite(g) | (g < 0)] = 0
    if g.max() > 1.5:
        g = g / 100
    print(f"  gini covers {pop[g > 0].sum() / pop.sum():.1%}; pop-weighted mean {(g * pop).sum() / pop[g > 0].sum():.3f}; range {g[g > 0].min():.2f}-{g.max():.2f}")
    (OUT / "gini.u8.gz").write_bytes(gzip.compress(np.clip(np.round(g * 200), 0, 255).astype("uint8").tobytes(), 6))
    sources["gini"] = f"Chrisendo, Kummu et al., subnational Gini of disposable income, {1990 + b - 1} values, admin-1 level, CC BY 4.0"

cands = sorted((RAW / "koppen").rglob("1991_2020/koppen_geiger_0p00833333.tif"))
if cands:
    k, _ = to_grid(cands[0], band=1, dtype="uint8")
    k[k > 30] = 0
    print(f"  koppen covers {pop[k > 0].sum() / pop.sum():.1%}")
    (OUT / "koppen.u8.gz").write_bytes(gzip.compress(k.tobytes(), 6))
    sources["climate"] = "Beck et al. 2023, Koppen-Geiger climate classes 1991-2020, 1 km, CC BY 4.0"

(OUT / "grids_meta.json").write_text(json.dumps(sources, indent=1))
for f in ("gni.f32.gz", "gini.u8.gz", "koppen.u8.gz"):
    if (OUT / f).exists():
        print(f"{f:14s} {(OUT / f).stat().st_size / 1e6:6.2f} MB")
