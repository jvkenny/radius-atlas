# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "rasterio"]
# ///
"""Share of each 5-arc-minute cell's people living in cities, towns/suburbs and rural areas.

GHS-SMOD (degree of urbanisation, 1 km Mollweide) is first warped to a 30-arc-second WGS84 grid:
  gdalwarp -ovr NONE -t_srs EPSG:4326 -te -180 -90 180 90 -ts 43200 21600 -r near -ot Byte -dstnodata 0 \
      raw/smod/GHS_SMOD_*.tif raw/smod/smod_30ss.tif
Classes: 30 urban centre (city); 21-23 towns and suburbs; 10-13 rural.
Output urban.u8.gz: two uint8 planes (city share, town share) x255, each 4320x2160; rural is the rest.
"""
import gzip
from pathlib import Path
import numpy as np
import rasterio
from rasterio.windows import Window

ROOT = Path(__file__).resolve().parent.parent
W, H, K = 4320, 2160, 10
city = np.zeros((H, W)); town = np.zeros((H, W)); total = np.zeros((H, W))
with rasterio.open(next((ROOT / "raw/ghspop").glob("GHS_POP_*.tif"))) as pop, rasterio.open(ROOT / "raw/smod/smod_30ss.tif") as smod:
    col0, row0, out_row0 = 1, 2, 11          # same alignment as aggregate_pop.py
    nblocks = (pop.height - row0) // K
    for b in range(0, nblocks, 50):
        n = min(50, nblocks - b)
        p = pop.read(1, window=Window(col0, row0 + b * K, W * K, n * K))
        p[~np.isfinite(p) | (p < 0)] = 0
        s = smod.read(1, window=Window(0, (out_row0 + b) * K, W * K, n * K))
        red = lambda a: a.reshape(n, K, W, K).sum(axis=(1, 3))
        rows = slice(out_row0 + b, out_row0 + b + n)
        total[rows] = red(p); city[rows] = red(p * (s == 30)); town[rows] = red(p * ((s >= 21) & (s <= 23)))
print(f"world: city {city.sum()/total.sum():.1%}, towns/suburbs {town.sum()/total.sum():.1%}, rural {1-(city.sum()+town.sum())/total.sum():.1%}")
with np.errstate(divide="ignore", invalid="ignore"):
    fc = np.where(total > 0, city / total, 0); ft = np.where(total > 0, town / total, 0)
out = np.stack([np.round(fc * 255), np.round(ft * 255)]).astype("uint8")
(ROOT / "web/data/urban.u8.gz").write_bytes(gzip.compress(out.tobytes(), 6))
print("urban.u8.gz", round((ROOT / "web/data/urban.u8.gz").stat().st_size / 1e6, 2), "MB")
