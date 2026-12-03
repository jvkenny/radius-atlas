# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "rasterio", "geopandas", "shapely"]
# ///
"""Subnational ethnicity zones for Radius Atlas, from the EPR Dataset Family 2021 (ETH Zurich).

Method: national control totals (EPR Core group sizes) are spread over GeoEPR settlement
polygons by iterative proportional fitting. Polygons say where a group lives, not what share
of the people there belong to it, so every populated cell gets a "membership pattern" (the set
of groups whose polygon covers it) and the fit finds, per pattern, the composition that
reproduces both the pattern's population and every group's national total.

Inputs (raw/):
  epr/EPR-2021.csv, epr/GeoEPR-2021.geojson   https://icr.ethz.ch/data/epr/  (CC BY-NC-SA 4.0)
  ghspop/pop_5min.tif, ne/ne_10m_admin_0_countries.shp   (as in build.py)

Outputs (web/data):
  eth_zone.u16.gz   ethnic-zone index per cell (0 = no EPR data), uint16 LE, 4320x2160
  eth_zones.json    [null, {"c": country idx, "items": [[group, share], ...], "local": bool}, ...]
  eth_meta.json     source line, counts, coverage

Run:  uv run pipeline/build_ethnicity.py
"""
from __future__ import annotations

import csv
import gzip
import json
import re
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

import geopandas as gpd
import numpy as np
from rasterio import features
from rasterio.transform import from_origin
from shapely import make_valid

sys.path.insert(0, str(Path(__file__).parent))
from build import CELL, H, OUT, RAW, W, build_population, build_zones, fill_unzoned  # noqa: E402

EPR = RAW / "epr"
BASE = "https://icr.ethz.ch/data/epr/"
FILES = {"EPR-2021.csv": "core/EPR-2021.csv", "GeoEPR-2021.geojson": "geoepr/GeoEPR-2021.geojson"}
YEAR = 2021          # use the rows valid through this year
EPS = 0.02           # seed weight for a group outside its polygon
GAP_FILL = 3         # cells (~28 km): populated cells under no polygon borrow the nearest pattern
MAX_NAMED = 8
OTHER = "Other / not listed"
MAX_ZONES = 65535
SOURCE = (
    "Ethnic Power Relations (EPR) Dataset Family 2021, EPR Core and GeoEPR, ETH Zurich "
    "(Vogt et al. 2015, Journal of Conflict Resolution 59(7): 1327-42; Wucherpfennig et al. 2011, "
    "Conflict Management and Peace Science 28(5): 423-37), CC BY-NC-SA 4.0; national group sizes "
    "distributed over settlement polygons by iterative proportional fitting on GHS-POP"
)

# EPR state name -> Natural Earth ADM0_A3, where the names do not match after normalising.
ALIAS = {
    "Belarus (Byelorussia)": "BLR", "Bosnia-Herzegovina": "BIH", "Cape Verde": "CPV", "Congo": "COG",
    "Congo, Democratic Republic of (Zaire)": "COD", "Cote D'Ivoire": "CIV", "Czech Republic": "CZE",
    "East Timor": "TLS", "German Federal Republic": "DEU", "Italy/Sardinia": "ITA",
    "Korea, People's Republic of": "PRK", "Korea, Republic of": "KOR", "Kyrgyz Republic": "KGZ",
    "Macedonia (FYROM/North Macedonia)": "MKD", "Rumania": "ROU", "South Sudan": "SDS", "Surinam": "SUR",
    "Swaziland (Eswatini)": "SWZ", "Vietnam, Democratic Republic of": "VNM", "Yemen (Arab Republic of Yemen)": "YEM",
    "Papua New Guinea": "PNG", "Kosovo": "KOS", "Serbia": "SRB", "Somalia": "SOM", "Bahamas": "BHS",
}
# Natural Earth units that EPR counts inside another state (its group sizes and polygons include them).
EXTRA = {
    "ISR": ["PSX"],         # "Palestinian Arabs" (0.31) are the West Bank and Gaza
    "MAR": ["SAH"],         # Sahrawis
    "CYP": ["CYN", "CNM"],  # Turkish Cypriots
    "FIN": ["ALD"], "IND": ["KAS"], "KAZ": ["KAB"],
}

SPOTS = [
    ("Kano", 8.52, 12.00), ("Lagos", 3.38, 6.52), ("Enugu", 7.50, 6.45),
    ("Lhasa", 91.12, 29.65), ("Shanghai", 121.47, 31.23), ("Urumqi", 87.62, 43.82),
    ("Erbil", 44.01, 36.19), ("Basra", 47.80, 30.50),
    ("Kabul", 69.17, 34.53), ("Kandahar", 65.71, 31.61),
    ("Colombo", 79.86, 6.93), ("Jaffna", 80.02, 9.66),
    ("Nairobi", 36.82, -1.29), ("Kisumu", 34.77, -0.10),
    ("Barcelona", 2.17, 41.39), ("Madrid", -3.70, 40.42),
    ("Quebec City", -71.21, 46.81), ("Toronto", -79.38, 43.65),
]


def fetch() -> None:
    EPR.mkdir(parents=True, exist_ok=True)
    for name, rel in FILES.items():
        if not (EPR / name).exists():
            print("downloading", BASE + rel)
            urllib.request.urlretrieve(BASE + rel, EPR / name)


def nm(s: str) -> str:
    return re.sub(r"[^a-z]", "", re.sub(r"\(.*?\)", "", s.lower()))


def load_core() -> dict[int, dict]:
    """Latest-period EPR Core rows per state: {gwid: {name, groups: [(gwgroupid, group, size, status)]}}."""
    out: dict[int, dict] = {}
    with open(EPR / "EPR-2021.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r["to"]) != YEAR:
                continue
            c = out.setdefault(int(r["gwid"]), {"name": r["statename"], "groups": []})
            c["groups"].append((int(r["gwgroupid"]), r["group"], float(r["size"]), r["status"]))
    return out


def ipf(seed: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> tuple[np.ndarray, float]:
    """Rake seed so row sums = rows and column sums = cols. Returns (fit, worst relative column error)."""
    m = seed * (rows / seed.sum(1))[:, None]
    err = 1.0
    for _ in range(20000):
        cs = m.sum(0)
        err = float(np.abs(cs / cols - 1).max())
        if err < 1e-10:
            break
        m *= cols / cs
        m *= (rows / m.sum(1))[:, None]
    return m, err


def main() -> None:
    fetch()
    ne = gpd.read_file(RAW / "ne" / "ne_10m_admin_0_countries.shp")
    ne = ne.sort_values("ADM0_A3").reset_index(drop=True)
    ne["idx"] = np.arange(1, len(ne) + 1)
    a3_idx = dict(zip(ne["ADM0_A3"], ne["idx"]))
    idx_name = dict(zip(ne["idx"], ne["NAME"]))
    by_name: dict[str, str] = {}
    for field in ("NAME", "NAME_EN", "NAME_LONG", "ADMIN"):
        for a3, v in zip(ne["ADM0_A3"], ne[field]):
            if isinstance(v, str):
                by_name.setdefault(nm(v), a3)

    pop = build_population()
    zone = fill_unzoned(pop, build_zones(ne))
    world = pop.sum()
    cpop = np.bincount(zone.ravel(), weights=pop.ravel(), minlength=len(ne) + 1)

    core = load_core()
    geo = gpd.read_file(EPR / "GeoEPR-2021.geojson")
    geo = geo[geo["to"] == YEAR]
    geom_of, type_of = {}, {}
    for gid, typ, g in zip(geo["gwgroupid"], geo["type"], geo.geometry):
        type_of[int(gid)] = typ
        # A "Statewide" polygon is the country outline: treat as present everywhere.
        if g is not None and not g.is_empty and typ != "Statewide":
            geom_of[int(gid)] = make_valid(g)
    print("GeoEPR settlement types (latest period):", dict(geo["type"].value_counts()))

    eth = np.zeros((H, W), dtype=np.int64)
    zones: list[dict | None] = [None]
    zone_pop: list[float] = [0.0]
    checks, unmatched, irrelevant, reason, gaps = [], [], [], {}, []
    n_countries = 0

    for gwid in sorted(core):
        c = core[gwid]
        a3 = ALIAS.get(c["name"]) or by_name.get(nm(c["name"]))
        if a3 not in a3_idx:
            unmatched.append((gwid, c["name"]))
            continue
        if all(g[3] == "IRRELEVANT" for g in c["groups"]):
            irrelevant.append(c["name"])
            reason[a3_idx[a3]] = "EPR: ethnicity not politically relevant"
            continue
        idxs = [a3_idx[a3]] + [a3_idx[x] for x in EXTRA.get(a3, []) if x in a3_idx]
        mask = np.isin(zone, idxs) & (pop > 0)
        if not mask.any():
            reason[a3_idx[a3]] = "no populated cells"
            continue
        r0, r1 = np.where(mask.any(1))[0][[0, -1]]
        c0, c1 = np.where(mask.any(0))[0][[0, -1]]
        win = (slice(r0, r1 + 1), slice(c0, c1 + 1))
        shape = (r1 - r0 + 1, c1 - c0 + 1)
        tr = from_origin(-180 + c0 * CELL, 90 - r0 * CELL, CELL, CELL)
        wmask, wpop = mask[win], pop[win]

        names = [g[1] for g in c["groups"]]
        sizes = np.array([g[2] for g in c["groups"]], dtype=np.float64)
        total = sizes.sum()
        if total > 1:
            sizes /= total
        elif total < 1 - 1e-9:
            names.append(OTHER)
            sizes = np.append(sizes, 1 - total)
        G = len(names)
        assert G <= 63, (c["name"], G)

        # Membership pattern per cell: bit j set where group j's polygon covers the cell.
        bits = np.zeros(shape, dtype=np.uint64)     # polygon contains the cell centre
        loose = np.zeros(shape, dtype=np.uint64)    # polygon touches the cell
        has_poly = np.zeros(G, dtype=bool)
        for j, g in enumerate(c["groups"]):
            geom = geom_of.get(g[0])
            if geom is None:
                continue
            bit = np.uint64(1) << np.uint64(j)
            for arr, touch in ((bits, False), (loose, True)):
                cover = features.rasterize([(geom, 1)], out_shape=shape, transform=tr, fill=0, dtype="uint8", all_touched=touch)
                arr[cover.astype(bool) & wmask] |= bit
            if not (bits & bit).any():  # tiny polygon with no cell centre inside
                bits |= loose & bit
            if not (loose & bit).any():
                print(f"  {c['name']}: polygon of '{g[1]}' covers no populated cell; spread by epsilon")
            has_poly[j] = True
        if has_poly.any():
            # GeoEPR polygons stop short of coasts, lake shores and each other. A populated cell under
            # no polygon takes the polygons touching it. Where no sizeable group is present everywhere
            # (statewide or without geometry), such a cell would be left to "Other", so it borrows the
            # pattern of the nearest covered cell within GAP_FILL cells; beyond that it stays empty.
            borrow = not any(not has_poly[j] and sizes[j] >= 0.1 and names[j] != OTHER for j in range(G))
            empty0 = float(wpop[wmask & (bits == 0)].sum())
            miss = wmask & (bits == 0)
            bits[miss] = loose[miss]
            for _ in range(GAP_FILL if borrow else 0):
                miss = wmask & (bits == 0)
                if not miss.any():
                    break
                pad = np.pad(bits, 1)
                for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                    nb = pad[1 + dy:1 + dy + shape[0], 1 + dx:1 + dx + shape[1]]
                    take = miss & (bits == 0) & (nb != 0)
                    bits[take] = nb[take]
            empty1 = float(wpop[wmask & (bits == 0)].sum())
            gaps.append((c["name"], empty0, empty1, float(wpop[wmask].sum())))

        cell_bits = bits[wmask]
        cell_pop = wpop[wmask]
        pats, inv = np.unique(cell_bits, return_inverse=True)
        ppop = np.bincount(inv, weights=cell_pop, minlength=len(pats))
        P = float(ppop.sum())
        seed = np.ones((len(pats), G))
        for j in range(G):
            if has_poly[j]:
                inside = (pats >> np.uint64(j)) & np.uint64(1)
                seed[:, j] = np.where(inside == 1, 1.0, EPS)
        fit, err = ipf(seed, ppop, sizes * P)
        if err > 1e-6:
            print(f"  {c['name']}: IPF stopped at column error {err:.2e}")
        comp = fit / fit.sum(1)[:, None]
        local = len(pats) > 1

        # Zones are (Natural Earth country, pattern); composition depends on the pattern only.
        cell_c = zone[win][wmask].astype(np.int64)
        key = cell_c * len(pats) + inv
        ukey, kinv = np.unique(key, return_inverse=True)
        kpop = np.bincount(kinv, weights=cell_pop, minlength=len(ukey))
        base = len(zones)
        for k, kp in zip(ukey, kpop):
            ci, pi = divmod(int(k), len(pats))
            zones.append({"c": ci, "comp": comp[pi], "names": names, "local": local, "gw": gwid})
            zone_pop.append(float(kp))
        sub = eth[win]
        sub[wmask] = base + kinv
        n_countries += 1
        checks.append({"name": c["name"], "gw": gwid, "pop": P, "names": names, "sizes": sizes, "patterns": len(pats)})

    # uint16 limit: fold the smallest-population zones of each country into a national-average zone.
    if len(zones) - 1 > MAX_ZONES:
        zp = np.array(zone_pop)
        order = np.argsort(zp[1:]) + 1
        drop = set(order[: len(zones) - 1 - MAX_ZONES + len({z["c"] for z in zones[1:]})].tolist())
        avg: dict[int, int] = {}
        remap = np.arange(len(zones))
        for z in sorted(drop):
            ci = zones[z]["c"]
            if ci not in avg:
                avg[ci] = z
                zones[z]["acc"] = zones[z]["comp"] * zp[z]
            else:
                zones[avg[ci]]["acc"] += zones[z]["comp"] * zp[z]
                zp[avg[ci]] += zp[z]
                remap[z] = avg[ci]
        for z in avg.values():
            zones[z]["comp"] = zones[z]["acc"] / zones[z]["acc"].sum()
        keep = sorted(set(remap.tolist()))
        new = np.zeros(len(zones), dtype=np.int64)
        new[keep] = np.arange(len(keep))
        eth = new[remap][eth]
        zones = [zones[k] for k in keep]
        zone_pop = [float(zp[k]) for k in keep]
        print(f"merged small zones to fit uint16: {len(zones) - 1} zones")

    # Serialise: at most MAX_NAMED named groups, the rest folded into "Other / not listed".
    out: list[dict | None] = [None]
    for z in zones[1:]:
        named = sorted(((n, float(s)) for n, s in zip(z["names"], z["comp"]) if n != OTHER), key=lambda t: -t[1])
        other = 1.0 - sum(s for _, s in named[:MAX_NAMED])
        items = [[n, round(s, 4)] for n, s in named[:MAX_NAMED] if round(s, 4) > 0]
        if round(other, 4) > 0:
            items.append([OTHER, round(other, 4)])
        items.sort(key=lambda t: -t[1])
        out.append({"c": z["c"], "items": items, "local": bool(z["local"])})

    covered = float(pop[eth > 0].sum() / world)
    (OUT / "eth_zone.u16.gz").write_bytes(gzip.compress(eth.astype("<u2").tobytes(), 6))
    (OUT / "eth_zones.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    (OUT / "eth_meta.json").write_text(json.dumps({
        "source": SOURCE, "zones": len(out) - 1, "countries": n_countries,
        "share_of_world_pop_covered": round(covered, 4),
    }, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- checks -------------------------------------------------------------------------
    print("\nEPR states with no Natural Earth match:", unmatched or "none")
    print(f"EPR states where every group is IRRELEVANT (no zones, {len(irrelevant)}):", ", ".join(irrelevant))
    print(f"\nzones {len(out) - 1}; EPR states used {n_countries}; world population covered {covered:.2%}")

    e0, e1 = sum(g[1] for g in gaps), sum(g[2] for g in gaps)
    print(f"people in cells under no regional polygon (states with polygons): {e0/1e6:.1f} M by cell centre, {e1/1e6:.1f} M after gap fill")
    print("  largest remaining:", "; ".join(f"{n} {b/1e6:.1f} M ({b/t:.0%})" for n, a, b, t in sorted(gaps, key=lambda g: -g[2])[:12]))
    zp = np.bincount(eth.ravel(), weights=pop.ravel(), minlength=len(out))
    by_gw = defaultdict(list)
    for i, z in enumerate(zones[1:], start=1):
        by_gw[z["gw"]].append(i)
    print("\nReproduction of EPR national sizes, 15 most populous covered states (percentage points)")
    print(f"{'state':34s} {'pop M':>8s} {'groups':>6s} {'patterns':>8s} {'max err fit':>12s} {'max err json':>13s}  worst group in json")
    for ch in sorted(checks, key=lambda d: -d["pop"])[:15]:
        ids = by_gw[ch["gw"]]
        w = zp[ids] / zp[ids].sum()
        fit = (np.array([zones[i]["comp"] for i in ids]) * w[:, None]).sum(0)
        e_fit = np.abs(fit - ch["sizes"]).max() * 100
        agg = defaultdict(float)
        for i, wi in zip(ids, w):
            for n, s in out[i]["items"]:
                agg[n] += s * wi
        worst, e_json = "", 0.0
        for n, s in zip(ch["names"], ch["sizes"]):
            if n == OTHER:
                continue
            d = abs(agg.get(n, 0.0) - s) * 100
            if d > e_json:
                worst, e_json = n, d
        print(f"{ch['name'][:34]:34s} {ch['pop']/1e6:8.1f} {len(ch['names']):6d} {ch['patterns']:8d} {e_fit:12.4f} {e_json:13.4f}  {worst}")

    print("\nSpot checks (top 4 groups of the zone under each point)")
    for name, lon, lat in SPOTS:
        r, cc = int((90 - lat) / CELL), int((lon + 180) / CELL)
        z = int(eth[r, cc])
        if z == 0:
            print(f"{name:12s} no EPR zone (country {idx_name.get(int(zone[r, cc]))})")
            continue
        top = "; ".join(f"{n} {s:.1%}" for n, s in out[z]["items"][:4])
        print(f"{name:12s} [{idx_name[out[z]['c']]}, zone {z}, local={out[z]['local']}] {top}")

    covered_idx = {z["c"] for z in out[1:]}
    print("\n15 most populous countries with NO coverage")
    for i in [i for i in np.argsort(-cpop) if i > 0 and i not in covered_idx][:15]:
        print(f"  {idx_name[i]:28s} {cpop[i]/1e6:8.1f} M  {reason.get(i, 'not in EPR 2021')}")

    print()
    for f in ("eth_zone.u16.gz", "eth_zones.json", "eth_meta.json"):
        print(f"{f:18s} {(OUT / f).stat().st_size/1e3:9.1f} kB")


if __name__ == "__main__":
    main()
