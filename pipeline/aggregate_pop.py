# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "rasterio"]
# ///
"""Sum GHS-POP 30-arc-second cells into the 5-arc-minute grid (10x10 blocks).

The source grid starts 0.95 pixel west of 180W and 1.95 pixels north of 89 5'N, so dropping
the first column and first two rows aligns it to the 5-arc-minute lines to within 0.05 pixel (~45 m).
"""
from pathlib import Path
import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.windows import Window

RAW = Path(__file__).resolve().parent.parent / "raw" / "ghspop"
src_path = next(RAW.glob("GHS_POP_*.tif"))
W, H, K = 4320, 2160, 10
out = np.zeros((H, W), dtype=np.float64)
with rasterio.open(src_path) as src:
    col0 = round((-180 - src.transform.c) / src.transform.a)          # 1
    top = 90 - 12 ** -1 * np.ceil((90 - src.transform.f) * 12)         # first 5' line at or below the top edge
    row0 = round((src.transform.f - top) / -src.transform.e)           # 2
    out_row0 = round((90 - top) * 12)                                  # 11
    nblocks = (src.height - row0) // K
    print("offsets", col0, row0, out_row0, "blocks", nblocks)
    STRIP = 50  # output rows per read
    for b in range(0, nblocks, STRIP):
        n = min(STRIP, nblocks - b)
        a = src.read(1, window=Window(col0, row0 + b * K, W * K, n * K))
        a[~np.isfinite(a) | (a < 0)] = 0
        out[out_row0 + b: out_row0 + b + n] = a.reshape(n, K, W, K).sum(axis=(1, 3))
print(f"world population {out.sum() / 1e9:.4f} B, max cell {out.max():,.0f}, populated cells {(out > 0).sum():,}")
with rasterio.open(RAW / "pop_5min.tif", "w", driver="GTiff", width=W, height=H, count=1, dtype="float32",
                   crs="EPSG:4326", transform=from_origin(-180, 90, 1 / 12, 1 / 12), compress="deflate") as dst:
    dst.write(out.astype("float32"), 1)
