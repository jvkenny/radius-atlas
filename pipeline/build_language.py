# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "rasterio", "geopandas", "shapely"]
# ///
"""Subnational language zones for Radius Atlas.

National language shares come from the CIA World Factbook (control totals). Where each language is
spoken comes from Glottography `asher2007world`, contemporary speaker areas digitised from Asher &
Moseley (2007), CC BY 4.0. Polygons say where, not how many, and they overlap, so per country:

  1. Each Factbook label is matched by name to the atlas polygons that intersect the country
     (Glottolog names from languages.csv, the atlas's own names from features.geojson, and ALIAS).
  2. Every populated cell gets a pattern: the set of matched languages whose polygons cover it.
     Small uncovered gaps take the pattern of their neighbourhood (fill_holes).
  3. Iterative proportional fitting on the patterns: row totals = people in the pattern, column
     totals = national speakers. Seed 1 inside a language's area, EPS outside, 1 everywhere for a
     language with no polygon and for "Other / unspecified".
  4. Cells where only unlisted languages are mapped lean to "Other"; cells with no polygon at all
     keep the national mix.
  5. Each zone keeps its eight largest named languages and the fit is repeated on that support, so
     the published compositions still add up to the Factbook's national shares.

Countries whose Factbook entry has no percentages (`approx`) or no language record stay one national
zone with local = false. Nothing is invented for them.

Outputs (web/data):
  lang_zone.u16.gz  language-zone index per cell (0 = none), uint16, same grid as zone.u16.gz
  lang_zones.json   [null, {"c": country idx, "items": [[label, share]], "local": bool, "approx": bool}, ...]
  lang_meta.json    source line and coverage figures

Fetch the polygons first (data only; nothing in that repository is executed):
  git clone --depth 1 https://github.com/Glottography/asher2007world raw/glottography/asher2007world
Run:    uv run pipeline/build_language.py
Debug:  uv run pipeline/build_language.py CAN ETH   (prints those countries' polygons and patterns)
"""
from __future__ import annotations

import csv
import gzip
import json
import re
import sys
import unicodedata
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
from rasterio import features
from rasterio.transform import from_origin

sys.path.insert(0, str(Path(__file__).parent))
from build import (  # noqa: E402
    CELL, FACTBOOK_ALIAS, H, OUT, RAW, W, build_population, build_zones, fill_unzoned, norm,
)
from factbook import load_factbook  # noqa: E402

GLOTTO = RAW / "glottography" / "asher2007world" / "cldf" / "contemporary"
SOURCE = (
    "Language areas: Glottography Consortium, asher2007world (contemporary speaker areas), "
    "doi:10.5281/zenodo.15287257, CC BY 4.0, derived from Asher & Moseley (eds.) 2007, "
    "Atlas of the World's Languages, 2nd edn, Routledge; national shares: CIA World Factbook; "
    "combined by iterative proportional fitting"
)
OTHER = "Other / unspecified"
EPS = 0.02       # seed weight for a language outside its mapped area
MAX_NAMED = 8
MAX_ZONES = 65535
LOCAL_MIN = 0.01  # a zone counts as "local" when some share differs from the national one by >= 1 point
HOLE_RADIUS = 3  # cells (~28 km at the equator)
DEBUG = set(sys.argv[1:])  # e.g. `uv run pipeline/build_language.py CAN ETH` prints those countries' patterns

# Factbook label (normalised) -> regexes matched against the whole normalised Glottolog name,
# or "family:<Glottography family>". Only polygons that intersect the country are candidates,
# so a broad pattern such as ".*arabic.*" picks up whichever Arabic varieties are mapped there.
ALIAS: dict[str, list[str]] = {
    "arabic": [r".*arabic.*"],
    "mandarin chinese": [r"mandarin chinese", r".*mandarin.*"],
    "chinese": [r".*chinese.*"],
    "cantonese": [r"yue chinese"],
    "persian": [r".*farsi.*", r"dari", r".*persian.*"],
    "persian farsi": [r".*farsi.*", r".*persian.*"],
    "afghan persian": [r"dari", r".*farsi.*", r"hazaragi", r"aimaq"],
    "dari": [r"dari", r".*farsi.*", r"hazaragi", r"aimaq"],
    "tajik": [r"tajik", r"tajiki.*"],
    "tagalog filipino": [r"tagalog", r"filipino"],
    "tagalog": [r"tagalog", r"filipino"],
    "filipino": [r"tagalog", r"filipino"],
    "bisaya": [r"cebuano"],          # census "Bisaya/Binisaya" is overwhelmingly Cebuano
    "binisaya": [r"cebuano"],
    "ilocano": [r"iloko", r"ilocano"],
    "bikol": [r".*bikol.*", r".*bicolano.*"],
    "kapampangan": [r"pampanga.*", r"kapampangan"],
    "bengali": [r"bengali", r"bangla"],
    "punjabi": [r".*panjabi.*", r".*punjabi.*"],
    "panjabi": [r".*panjabi.*", r".*punjabi.*"],
    "saraiki": [r"saraiki", r"seraiki"],
    "hindko": [r".*hindko.*"],
    "odia": [r"odia", r"oriya"],
    "oriya": [r"odia", r"oriya"],
    "maithali": [r"maithili"],
    "avadhi": [r"awadhi"],
    "nepalbhasha": [r"newar.*", r".*newari.*"],
    "magar dhut": [r".*magar.*"],
    "yakthung": [r"limbu"],
    "doteli": [r"dotyali", r"doteli"],
    "tharu": [r".*tharu.*"],
    "namwanga": [r".*mwanga.*"],
    "tamang": [r".*tamang.*"],
    "gurung": [r".*gurung.*"],
    # Census of India counts these mother tongues under "Hindi".
    "hindi": [r"hindi", r"bhojpuri", r"magahi", r"awadhi", r"chhattisgarhi", r"haryanvi", r"bundeli", r"bagheli",
              r"kanauji", r"braj.*", r"marwari.*", r"mewari", r"mewati", r"dhundari", r"harauti|hadothi", r"shekhawati",
              r"bagri", r"malvi", r"nimadi", r"garhwali", r"kumaoni", r"kangri", r"mandeali", r".*pahari.*", r"sadri",
              r"surgujia", r"lambadi", r"wagdi", r"godwari", r"merwari", r"khortha", r"panchpargania", r"angika",
              r"bajjika", r"rajasthani", r"dhatki", r"gade lohar", r"ahirani", r"bhattiyali", r"bilaspuri", r"chambeali",
              r"churahi", r"gaddi|bharmauri", r"jaunsari", r"kullu pahari|kullui", r"sirmauri", r"mahasu pahari",
              r"pangwali", r"bhadrawahi", r"western hindi", r"eastern hindi"],
    "swahili": [r".*swahili.*"],
    "kiswahili": [r".*swahili.*"],
    "malay": [r".*malay", r"malay .*"],
    "indonesian": [r"indonesian"],
    "tigrigna": [r"tigrinya"],
    "tigrinya": [r"tigrinya"],
    "oromo": [r".*oromo.*"],
    "gurage": [r".*gurage.*", r"kistane", r"silt e", r"inor", r"mesqan", r"mesmes", r"zay", r"wolane"],
    "kafa": [r"kafa", r"kaficho"],
    "sidamo": [r"sidamo", r"sidaama"],
    "afar": [r"afar"],
    "pashto": [r".*pashto.*"],
    "uzbeki": [r".*uzbek.*"],
    "turkmani": [r"turkmen"],
    "pashaie": [r".*pashai.*", r".*pashayi.*"],
    "nuristani": [r"kati", r"kamviri", r"ashkun", r"waigali", r"prasuni", r"tregami", r"kamkata viri", r"kamkata.*"],
    "balochi": [r".*balochi.*"],
    "kurdish": [r".*kurdish.*"],
    "azeri": [r".*azerbaijani.*"],
    "azerbaijani": [r".*azerbaijani.*"],
    "quechua": ["family:Quechuan", r".*quechua.*", r".*(kechua|ketchua|quichua|kichwa|kichua).*"],
    "aymara": [r".*aymara.*", r"aimara"],
    "ashaninka": [r"ash[ae]ninka.*"],
    "maya": ["family:Mayan"],
    "mayan": ["family:Mayan"],
    "guarani": [r".*guarani.*"],
    "kikongo": [r"koongo", r".*kongo.*", r"kituba.*"],
    "kimbundu": [r"kimbundu", r"mbundu"],
    "umbundu": [r"umbundu"],
    "chokwe": [r"chokwe"],
    "nhaneca": [r"nyaneka"],
    "nganguela": [r"nganguela|ngangela", r"nyemba", r"mbwela", r"luchazi", r"luimbi", r"nkangala"],
    "kwanhama": [r"kuanyama|kwanyama"],
    "fiote": [r"vili", r"yombe", r"kakongo|kikoongo.*"],
    "makhuwa": [r"makhuwa.*"],
    "tsonga": [r"tsonga", r"changana|shangaan"],
    "tswa": [r"tshwa|tswa"],
    "sena": [r"sena", r".*sena"],
    "asante": [r"akan"], "fante": [r"akan"], "akyem": [r"akan"], "akuapem": [r"akan"], "boron": [r"abron|brong|bono"],
    "dagomba": [r"dagbani"], "dagarte": [r".*dagaare.*", r".*dagara.*"], "kokomba": [r"konkomba"],
    "dangme": [r"adangme|dangme"],
    "mossi": [r"moore|mossi"], "gourmantche": [r"gourmanchema"], "dyula": [r"jula|dyula"],
    "fula": [r".*fulfulde.*", r"pular|pulaar", r".*fula.*", r"(.* )?ful( ani)?", r"fulbe"],
    "fulani": [r".*fulfulde.*", r"pular|pulaar", r".*fula.*", r"(.* )?ful( ani)?", r"fulbe"],
    "peuhl": [r".*fulfulde.*", r"pular|pulaar", r".*fula.*", r"(.* )?ful( ani)?", r"fulbe"],
    "bissa": [r"bissa|bisa"], "gurunsi": [r"kasem", r".*nuni.*", r"lyele", r"sissala|.*sisaala.*", r"winye"],
    "dagara": [r".*dagara.*", r".*dagaare.*"], "bwamu": [r".*bwamu.*", r"buamu", r".*bomu.*"],
    "senufo": ["family:Senufo", r".*senoufo.*", r".*senufo.*"], "senoufo": ["family:Senufo", r".*senoufo.*", r".*senufo.*"],
    "minianka": [r"mamara senoufo", r"minyanka"],
    "dogon": ["family:Dogon", r".*dogon.*"],
    "soninke": [r"soninke"], "maraka": [r"soninke", r"marka"],
    "malinke": [r".*maninka.*", r".*malinke.*", r".*maninkakan.*"],
    "sonrhai": [r".*songhay.*", r".*songhai.*", r"koyraboro senni", r"koyra .*", r"humburi senni.*"],
    "djerma": [r"zarma.*", r"kaado"],
    "tamacheq": [r".*tamasheq.*", r".*tamajaq.*", r".*tamajeq.*", r".*tamahaq.*", r"touareg|tuareg", r"tadaksahak"],
    "berber": [r".*tamazight.*", r"tachelhit", r"tarifit", r"kabyle", r".*tamasheq.*", r".*berber.*", r"tachawit"],
    "tamazight": [r".*tamazight.*", r"tachelhit", r"tarifit", r"kabyle", r"tachawit"],
    "nyanja": [r"nyanja", r"chichewa"], "chewa": [r"nyanja", r"chichewa"], "chichewa": [r"nyanja", r"chichewa"],
    "sotho": [r"southern sotho"], "sesotho": [r"southern sotho"],
    "pedi": [r"northern sotho", r"pedi"], "sepedi": [r"northern sotho", r"pedi"],
    "ndebele": [r".*ndebele.*"], "isindebele": [r".*ndebele.*"],
    "swati": [r"swati|swazi"], "siswati": [r"swati|swazi"],
    "romani": [r"(.* )?romani( .*)?"],
    "german": [r"german", r"standard german", r"swiss german", r"bavarian", r"alemannic", r".*german"],
    "swiss german": [r"swiss german", r"alemannic", r"german"],
    "romansh": [r"romansh", r"romansch"],
    "albanian": [r".*albanian.*"],
    "serbian": [r"serbian", r"serbian croatian bosnian", r"south slavic.*", r"serbo croatian"],
    "croatian": [r"croatian", r"serbian croatian bosnian", r"serbo croatian"],
    "bosnian": [r"bosnian", r"serbian croatian bosnian", r"serbo croatian"],
    "montenegrin": [r"montenegrin", r"serbian croatian bosnian", r"serbo croatian"],
    "norwegian": [r"norwegian.*"],
    "sami": [r".*saami.*", r".*sami.*"],
    "greek": [r"modern greek", r"greek"],
    "hebrew": [r"modern hebrew", r"hebrew"],
    "armenian": [r".*armenian.*"],
    "mongolian": [r".*mongolian.*", r"halh mongolian"],
    "khalkha mongol": [r".*mongolian.*"],
    "lao": [r"lao"],
    # The Thai census counts the regional Tai varieties as Thai.
    "thai": [r"thai", r"southern thai", r"pak tay", r"northern thai", r"yuan", r"northeastern thai", r"lao",
             r"phu thai", r"phutai", r"korat", r"yoy", r"phuan"],
    "somali": [r"somali", r"darood digil", r"garre", r"garreh"],
    "bajjika": [r"bajjika", r"bhajjika"],
    "muhumbi": [r".*humbi", r".*humbe", r"nkumbi"],
    "chuwabo": [r"chuwabo", r"chuwabu", r"chuabo", r"cuabo", r"chwabo"],
    "silesian": [r".*silesian.*"],
    "khmer": [r".*khmer.*"],
    "sinhala": [r"sinhala", r"sinhalese"],
    "dzongkha": [r"dzongkha"],
    "sharchopkha": [r"tshangla"],
    "lhotshamkha": [r"nepali"],
    "kyrgyz": [r"kirghiz|kyrgyz"],
    "moldovan": [r"romanian", r"moldavian"],
    "romanian": [r"romanian", r"moldavian"],
    "gagauz": [r"gagauz"],
    "luxembourgish": [r"luxembourgish|moselle franconian"],
    "dutch": [r"dutch", r"flemish|vlaams"],
    "frisian": [r".*frisian.*"],
    "irish": [r"irish"],
    "luba kasai": [r"luba lulua|luba kasai"],
    "setswana": [r"tswana"], "tswana": [r"tswana"],
    "shona": [r"shona", r"manyika", r"ndau", r"kalanga"],
    "oshiwambo": [r"ndonga", r"kuanyama|kwanyama", r"kwambi", r"ngandjera"],
    "kavango": [r"kwangali", r"diriku|gciriku", r"mbukushu"],
    "nama": [r"nama.*"], "herero": [r"herero"],
    "wolof": [r"wolof"], "mandinka": [r"mandinka"], "jola": [r".*jola.*"],
    "krio": [r"krio"], "temne": [r"t[ei]mne"], "mende": [r"mende.*"],
    "sango": [r"sango"],
    "kinyarwanda": [r"kinyarwanda|rwanda"], "kirundi": [r"rundi"],
    "luganda": [r"ganda"], "ganda": [r"ganda"],
    "tok pisin": [r"tok pisin"],
    "bislama": [r"bislama"],
    "tetun": [r"tetun.*", r"tetum.*"], "tetum": [r"tetun.*", r"tetum.*"],
    "tetun prasa": [r"tetun.*"], "tetun terik": [r"tetun.*"],
    "mambai": [r"mambae|mambai"], "makasai": [r"makasae|makasai"],
    "karakalpak": [r"kara kalpak|karakalpak"],
    "mari": [r".*mari.*"],
    "bashkir": [r"bashkir|bashkort"],
    "chuvash": [r"chuvash"],
}

# Bantu and similar class prefixes the Factbook sometimes keeps ("isiZulu", "Setswana", "Kiswahili").
PREFIX = re.compile(r"^(isi|ici|chi|shi|tshi|oshi|otji|ki|se|si|xi|lu|ru|ci)(?=[a-z]{4,})")


def nrm(s: str) -> str:
    s = re.sub(r"\(.*?\)", " ", s)
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch)).lower()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", s)).strip()


def atlas_names(name: str) -> tuple[str, ...]:
    """'Punjabi (Panjabi)' -> ('punjabi', 'panjabi'); '[...]' notes are dropped."""
    name = re.sub(r"\[.*?\]", " ", name or "")
    out = [nrm(name)]
    for alt in re.findall(r"\((.*?)\)", name):
        out += [nrm(a) for a in alt.split(",")]
    return tuple(dict.fromkeys(n for n in out if n))


def label_parts(label: str) -> list[str]:
    """'IsiZulu or Zulu' -> ['isizulu or zulu', 'isizulu', 'zulu', ...]."""
    whole = nrm(label)
    parts = [whole]
    for p in re.split(r"\s+or\s+|/", label):
        p = nrm(p)
        if p and p not in parts:
            parts.append(p)
        stripped = PREFIX.sub("", p)
        if stripped != p and stripped not in parts:
            parts.append(stripped)
    return parts


def match_label(label: str, cand: list[tuple[int, tuple[str, ...], str]]) -> list[int]:
    """Polygon ids among `cand` [(id, normalised names, family)] that the Factbook label refers to."""
    if label == OTHER:
        return []
    hits: set[int] = set()
    parts = label_parts(label)
    for p in parts:
        for pat in ALIAS.get(p, []):
            if pat.startswith("family:"):
                hits.update(i for i, _, fam in cand if fam == pat[7:])
            else:
                rx = re.compile(pat)
                hits.update(i for i, ns, _ in cand if any(rx.fullmatch(n) for n in ns))
    if hits:
        return sorted(hits)
    for p in parts:  # exact name
        hits.update(i for i, ns, _ in cand if p in ns)
    if hits:
        return sorted(hits)
    for p in parts:  # "Uzbek" -> "Northern Uzbek"; too loose for very short labels
        if len(p) >= 5 and p not in ("english", "french", "spanish", "portuguese", "indigenous", "foreign"):
            rx = re.compile(rf"\b{re.escape(p)}\b")
            hits.update(i for i, ns, _ in cand if any(rx.search(n) for n in ns))
    return sorted(hits)


def ipf(seed: np.ndarray, rows: np.ndarray, cols: np.ndarray, iters: int = 5000) -> np.ndarray:
    x = seed * (rows / seed.sum(1))[:, None]
    for _ in range(iters):
        cs = x.sum(0)
        x *= np.divide(cols, cs, out=np.zeros_like(cols), where=cs > 0)
        x *= (rows / x.sum(1))[:, None]
        if np.abs(x.sum(0) - cols).max() <= 1e-10 * rows.sum():
            break
    return x


def pack(labels: list[str], shares: np.ndarray) -> list[list]:
    """Top MAX_NAMED named languages, remainder folded into Other, rounded, sorted descending."""
    named = [(l, float(s)) for l, s in zip(labels, shares) if l != OTHER and s >= 5e-5]
    named.sort(key=lambda t: -t[1])
    keep = [[l, round(s, 4)] for l, s in named[:MAX_NAMED]]
    rest = round(max(0.0, 1.0 - sum(s for _, s in keep)), 4)
    if rest >= 1e-4:
        keep.append([OTHER, rest])
    return sorted(keep, key=lambda t: -t[1])


def rasterise_polygons(geoms: list) -> list[np.ndarray]:
    """Flat cell indices covered by each polygon (cell centre inside; any touch if that is empty)."""
    out = []
    for geom in geoms:
        if geom is None or geom.is_empty:
            out.append(np.empty(0, dtype=np.int64))
            continue
        minx, miny, maxx, maxy = geom.bounds
        c0 = max(0, int(np.floor((minx + 180) / CELL)))
        c1 = min(W, int(np.ceil((maxx + 180) / CELL)) + 1)
        r0 = max(0, int(np.floor((90 - maxy) / CELL)))
        r1 = min(H, int(np.ceil((90 - miny) / CELL)) + 1)
        if c1 <= c0 or r1 <= r0:
            out.append(np.empty(0, dtype=np.int64))
            continue
        tr = from_origin(-180 + c0 * CELL, 90 - r0 * CELL, CELL, CELL)
        m = features.rasterize([(geom, 1)], out_shape=(r1 - r0, c1 - c0), transform=tr, fill=0, dtype="uint8")
        if not m.any():
            m = features.rasterize([(geom, 1)], out_shape=(r1 - r0, c1 - c0), transform=tr, fill=0, dtype="uint8",
                                   all_touched=True)
        rr, cc = np.nonzero(m)
        out.append((rr + r0).astype(np.int64) * W + (cc + c0))
    return out


def fill_holes(cc: np.ndarray, pop: np.ndarray, member: np.ndarray, radius: int = HOLE_RADIUS) -> np.ndarray:
    """Populated cells that none of the country's matched polygons covers but that lie within `radius` cells
    of ones that are covered take the pattern holding most people in that neighbourhood. This closes coast
    slivers, lake shores and gaps between digitised polygons, and also the cities the atlas hands to a small
    local language only (Vancouver, Manila). Larger unmapped areas stay as they are."""
    empty = ~member.any(1)
    if not empty.any() or empty.all():
        return member
    pats, pid = np.unique(member, axis=0, return_inverse=True)
    pid = pid.ravel()
    blank = int(np.nonzero(~pats.any(1))[0][0])
    rows, cols = cc // W, cc % W
    r0, c0 = rows.min() - radius, cols.min() - radius
    shape = (rows.max() - r0 + radius + 1, cols.max() - c0 + radius + 1)
    grid_pid = np.full(shape, blank, dtype=np.int64)
    grid_pop = np.zeros(shape)
    rr, kk = rows - r0, cols - c0
    grid_pid[rr, kk] = pid
    grid_pop[rr, kk] = pop
    er, ek = rr[empty], kk[empty]
    score = np.zeros((er.size, len(pats)))
    here = np.arange(er.size)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            np.add.at(score, (here, grid_pid[er + dy, ek + dx]), grid_pop[er + dy, ek + dx])
    score[:, blank] = 0.0
    best = score.argmax(1)
    ok = score[here, best] > 0
    member = member.copy()
    rows_empty = np.nonzero(empty)[0]
    member[rows_empty[ok]] = pats[best[ok]]
    return member


def match_factbook(ne: gpd.GeoDataFrame) -> dict[int, dict | None]:
    """Same country -> Factbook record matching as build.py."""
    fb_by_name, _ = load_factbook(RAW / "factbook")
    fb_norm = {norm(k): v for k, v in fb_by_name.items()}
    out = {}
    for _, r in ne.iterrows():
        a3, fb = r["ADM0_A3"], None
        if a3 in FACTBOOK_ALIAS:
            fb = fb_by_name.get(FACTBOOK_ALIAS[a3])
        if fb is None:
            for field in ("NAME_EN", "NAME", "ADMIN", "NAME_LONG", "BRK_NAME", "FORMAL_EN"):
                v = r.get(field)
                if isinstance(v, str) and norm(v) in fb_norm:
                    fb = fb_norm[norm(v)]
                    break
        out[int(r["idx"])] = (fb or {}).get("lang")
    return out


def main() -> None:
    warnings.filterwarnings("ignore", message="Geometry is in a geographic CRS")
    ne = gpd.read_file(RAW / "ne" / "ne_10m_admin_0_countries.shp")
    ne = ne.sort_values("ADM0_A3").reset_index(drop=True)
    ne["idx"] = np.arange(1, len(ne) + 1)
    a3 = {int(i): a for i, a in zip(ne["idx"], ne["ADM0_A3"])}
    cname = {int(i): n for i, n in zip(ne["idx"], ne["NAME"])}

    pop = build_population()
    zone = fill_unzoned(pop, build_zones(ne))
    popf, zonef = pop.ravel(), zone.ravel()
    world = float(popf.sum())
    lang_rec = match_factbook(ne)

    # --- Glottography polygons -------------------------------------------------------------
    # languages.geojson: one area per Glottolog language (dialects merged in), named from languages.csv.
    # features.geojson: the atlas's own polygons under the atlas's names. These are added because areas the
    # atlas drew for a whole subgroup ("Pashto", "Punjabi (Panjabi)", "Kurdish", "Malagasy", "Albanian") carry a
    # subfamily Glottocode and therefore do not appear in languages.geojson at all.
    names = {}
    with open(GLOTTO / "languages.csv", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            names[row["ID"]] = row["Name"]
    gl = gpd.read_file(GLOTTO / "languages.geojson")
    ft = gpd.read_file(GLOTTO / "features.geojson")
    geoms = list(gl.geometry) + list(ft.geometry)
    disp = [names.get(c) or t for c, t in zip(gl["cldf:languageReference"], gl["title"])] + list(ft["name"])
    nnames = [tuple(dict.fromkeys(n for n in (nrm(d), nrm(t)) if n))
              for d, t in zip(disp[:len(gl)], gl["title"])] + [atlas_names(n) for n in ft["name"]]
    fam = list(gl["family"].fillna("")) + [""] * len(ft)
    print(f"glottography: {len(gl)} language areas + {len(ft)} atlas features")
    cells = rasterise_polygons(geoms)
    any_poly = np.zeros(H * W, dtype=bool)
    by_country: dict[int, list[int]] = {}
    for pid, idxs in enumerate(cells):
        any_poly[idxs] = True
        live = idxs[popf[idxs] > 0]
        for c in np.unique(zonef[live]):
            if c:
                by_country.setdefault(int(c), []).append(pid)

    # --- per country -----------------------------------------------------------------------
    order = np.argsort(zonef, kind="stable")
    zs = zonef[order]
    starts = np.searchsorted(zs, np.arange(1, len(ne) + 2))
    cover = np.zeros(H * W, dtype=bool)

    groups = []     # dicts: c, cells (flat idx), items, local, approx, pop
    unmatched = []  # (country, label, share, speakers)
    match_log = []
    national_fit = {}  # idx -> (labels, target shares)
    for c in range(1, len(ne) + 1):
        cc = order[starts[c - 1]:starts[c]]
        cc = cc[popf[cc] > 0]
        if cc.size == 0:
            continue
        p = popf[cc]
        ptot = float(p.sum())
        rec = lang_rec.get(c)
        if not rec or not rec.get("items"):
            groups.append({"c": c, "cells": cc, "items": [], "local": False, "approx": False, "pop": ptot})
            continue
        labels = [l for l, _ in rec["items"]]
        shares = np.array([s for _, s in rec["items"]], dtype=float)
        shares = shares / shares.sum()
        national = {"c": c, "cells": cc, "items": pack(labels, shares), "local": False,
                    "approx": bool(rec.get("approx")), "pop": ptot}
        if rec.get("approx"):
            groups.append(national)
            continue
        cand = [(i, nnames[i], fam[i]) for i in by_country.get(c, [])]
        if a3[c] in DEBUG:
            print(f"\n[{a3[c]}] atlas polygons here: " + "; ".join(sorted({disp[i] for i, _, _ in cand})))
        member = np.zeros((cc.size, len(labels)), dtype=bool)
        has_poly = np.zeros(len(labels), dtype=bool)
        for j, lab in enumerate(labels):
            ids = match_label(lab, cand)
            if not ids:
                if lab != OTHER:
                    unmatched.append((a3[c], lab, shares[j], shares[j] * ptot))
                continue
            for i in ids:
                cover[cells[i]] = True
            member[:, j] = cover[cc]
            for i in ids:
                cover[cells[i]] = False
            has_poly[j] = member[:, j].any()
            match_log.append((a3[c], lab, shares[j], float(p[member[:, j]].sum() / ptot),
                              sorted({disp[i] for i in ids})))
        national_fit[c] = (labels, shares)
        if has_poly.any():
            member = fill_holes(cc, p, member)
            if a3[c] in DEBUG:
                empty = ~member.any(1)
                print(f"\n[{a3[c]}] {p[empty].sum() / ptot:.1%} of people in cells with no matched polygon; "
                      f"unmatched polygons covering most of them:")
                tally = []
                for i in by_country.get(c, []):
                    cover[cells[i]] = True
                    tally.append((float(p[empty & cover[cc]].sum()), disp[i]))
                    cover[cells[i]] = False
                print("   " + "; ".join(f"{n} {v / ptot:.1%}" for v, n in sorted(tally, reverse=True)[:25]))
                top = np.argsort(-(p * empty))[:8]
                print("   largest such cells (lat, lon, pop): " + "; ".join(
                    f"{90 - (cc[t] // W + .5) * CELL:.2f},{(cc[t] % W + .5) * CELL - 180:.2f} {p[t]:,.0f}" for t in top))
        if not has_poly.any():
            groups.append(national)
            continue
        # Cells with no evidence at all keep the national mix and are taken out of the fit: cells no atlas
        # polygon covers, and cells covered only by unlisted languages when the Factbook list has no "Other".
        empty = ~member.any(1)
        plain = empty & (~any_poly[cc] if OTHER in labels else True)
        if plain.all() or not member[~plain].any(0).any():
            groups.append(national)
            continue
        if plain.any():
            groups.append(dict(national, cells=cc[plain], pop=float(p[plain].sum())))
            cc, p, member = cc[~plain], p[~plain], member[~plain]
            ptot = float(p.sum())
        pats, inv = np.unique(member, axis=0, return_inverse=True)
        inv = inv.ravel()
        if len(pats) == 1:
            groups.append(dict(national, cells=cc, pop=ptot))
            continue
        gpop = np.bincount(inv, weights=p, minlength=len(pats))
        if OTHER not in labels:  # a column to hold whatever a zone's eight named entries leave out
            labels = labels + [OTHER]
            shares = np.append(shares, 0.0)
            pats = np.c_[pats, np.zeros(len(pats), dtype=bool)]
            has_poly = np.append(has_poly, False)
        other = labels.index(OTHER)
        # Seed: 1 inside a language's mapped area, EPS outside it, 1 everywhere for a language with no polygon.
        # Exception: where none of the country's listed languages is mapped, only "Other" keeps weight 1, so
        # that unmapped named languages (Spanish in the USA, say) do not pile up in those cells.
        seed = np.where(pats, 1.0, EPS)
        seed[:, ~has_poly] = 1.0
        nowhere = ~pats.any(1)
        seed[nowhere] = EPS
        seed[:, other] = 1.0
        target = shares * ptot
        fit = ipf(seed, gpop, target)
        # Keep each zone's eight largest named languages and refit on that support, so the published
        # (truncated) compositions still add up to the national totals.
        named = fit.copy()
        named[:, other] = -1.0
        keep = np.zeros_like(pats)
        np.put_along_axis(keep, np.argsort(-named, axis=1)[:, :MAX_NAMED], True, axis=1)
        keep[:, other] = True
        lost = ~keep.any(0)
        if lost.any():  # a language that is in no zone's top eight goes to Other nationally
            target = target.copy()
            target[other] += target[lost].sum()
            target[lost] = 0.0
        floor = np.maximum(fit, 1e-12 * gpop[:, None])
        fit0 = fit
        for _ in range(60):
            fit = ipf(np.where(keep, floor, 0.0), gpop, target, iters=500)
            short = (target - fit.sum(0)) / ptot
            short[other] = 0.0
            j = int(np.argmax(short))
            if short[j] < 5e-4:
                break
            # Language j cannot reach its national total on the zones that list it: list it in the zone
            # where it has most speakers and is not yet listed, in place of that zone's smallest entry.
            mass = np.where(keep[:, j], -1.0, fit0[:, j])
            g = int(np.argmax(mass))
            if mass[g] <= 0:
                break
            kept = np.where(keep[g], fit0[g], np.inf)
            kept[other] = np.inf
            keep[g, int(np.argmin(kept))] = False
            keep[g, j] = True
        comp = fit / gpop[:, None]
        if a3[c] in DEBUG:
            print(f"\n[{a3[c]}] patterns (population share of country, languages mapped there -> fitted mix)")
            for g in np.argsort(-gpop)[:25]:
                inside = [l for l, m in zip(labels, pats[g]) if m]
                mix = ", ".join(f"{l} {v:.0%}" for l, v in sorted(zip(labels, comp[g]), key=lambda t: -t[1])[:4])
                print(f"  {gpop[g] / ptot:6.1%}  {inside} -> {mix}")
        nat = shares / shares.sum()
        for g in np.argsort(-gpop):
            shaped = bool(np.abs(comp[g] - nat).max() >= LOCAL_MIN)
            groups.append({"c": c, "cells": cc[inv == g], "items": pack(labels, comp[g]), "local": shaped,
                           "approx": False, "pop": float(gpop[g]), "national": national})

    # --- fit into uint16 -------------------------------------------------------------------
    if len(groups) > MAX_ZONES:
        local = sorted((g for g in groups if "national" in g), key=lambda g: g["pop"])
        merged: dict[int, dict] = {}
        drop = set()
        for g in local:
            if len(groups) - len(drop) + len(merged) <= MAX_ZONES:
                break
            drop.add(id(g))
            nat = merged.setdefault(g["c"], dict(g["national"], cells=[], pop=0.0))
            nat["cells"].append(g["cells"])
            nat["pop"] += g["pop"]
        for nat in merged.values():
            nat["cells"] = np.concatenate(nat["cells"])
        print(f"merged {len(drop)} small patterns into {len(merged)} national-average zones")
        groups = [g for g in groups if id(g) not in drop] + list(merged.values())
    groups.sort(key=lambda g: (g["c"], not g["local"], -g["pop"]))
    assert len(groups) <= MAX_ZONES

    lz = np.zeros(H * W, dtype="<u2")
    zones: list[dict | None] = [None]
    for k, g in enumerate(groups, start=1):
        lz[g["cells"]] = k
        zones.append({"c": g["c"], "items": g["items"], "local": g["local"], "approx": g["approx"]})
    need = (popf > 0) & (zonef > 0)
    assert (lz[need] > 0).all(), "populated country cell without a language zone"
    assert not (lz[~need] > 0).any()

    local_pop = sum(g["pop"] for g in groups if g["local"])
    local_countries = len({g["c"] for g in groups if g["local"]})
    meta = {"source": SOURCE, "zones": len(zones) - 1, "countries_with_local": local_countries,
            "share_of_world_pop_with_local": round(local_pop / world, 4)}

    (OUT / "lang_zone.u16.gz").write_bytes(gzip.compress(lz.tobytes(), 6))
    (OUT / "lang_zones.json").write_text(json.dumps(zones, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    (OUT / "lang_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")

    # --- report ----------------------------------------------------------------------------
    print(json.dumps(meta, ensure_ascii=False, indent=1))
    print(f"\nmatched labels (country, label, national share, share of country pop inside polygon, polygons):")
    for a, lab, s, cov, gn in match_log:
        print(f"  {a} {lab:28s} {s:7.2%} {cov:7.2%}  {', '.join(gn[:6])}{' …' if len(gn) > 6 else ''}")
    unmatched.sort(key=lambda t: -t[3])
    print(f"\nFactbook labels with no polygon in their country: {len(unmatched)} (top 80 by speakers)")
    for a, lab, s, n in unmatched[:80]:
        print(f"  {a} {lab:34s} {s:7.2%} {n / 1e6:8.2f} M")

    # National shares recovered from the files as written.
    zpop = np.bincount(lz, weights=popf, minlength=len(zones))
    agg: dict[int, dict[str, float]] = {}
    for k in range(1, len(zones)):
        d = agg.setdefault(zones[k]["c"], {})
        for lab, s in zones[k]["items"]:
            d[lab] = d.get(lab, 0.0) + s * zpop[k]
    cpop = np.bincount(zonef, weights=popf, minlength=len(ne) + 1)
    big = sorted(national_fit, key=lambda c: -cpop[c])[:15]
    print("\nnational shares rebuilt from lang_zone x lang_zones.json vs Factbook (15 most populous with percentages)")
    print(f"  {'country':22s} {'pop M':>7s} {'zones':>5s} {'local':>5s}  max diff (pp)  worst label")
    for c in big:
        labels, shares = national_fit[c]
        got = {l: v / cpop[c] for l, v in agg[c].items()}
        diffs = [(abs(got.get(l, 0.0) - s) * 100, l) for l, s in zip(labels, shares) if l != OTHER]
        worst = max(diffs) if diffs else (0.0, "-")
        nz = sum(1 for z in zones[1:] if z["c"] == c)
        loc = any(z["local"] for z in zones[1:] if z["c"] == c)
        print(f"  {cname[c]:22s} {cpop[c] / 1e6:7.1f} {nz:5d} {str(loc):>5s}  {worst[0]:8.3f}       {worst[1]}")

    print("\n40 most populous countries: how language is resolved")
    for c in sorted(range(1, len(ne) + 1), key=lambda c: -cpop[c])[:40]:
        zs_ = [z for z in zones[1:] if z["c"] == c]
        rec = lang_rec.get(c)
        loc_pop = sum(zpop[k] for k in range(1, len(zones)) if zones[k]["c"] == c and zones[k]["local"])
        if not rec or not rec.get("items"):
            why = "national: no Factbook language record"
        elif rec.get("approx"):
            why = f"national: Factbook gives no percentages (first listed: {rec['items'][0][0]})"
        elif loc_pop == 0:
            why = "national: percentages, but polygons change no zone by 1 point or more"
        else:
            why = f"local: {len(zs_)} zones, {loc_pop / cpop[c]:.0%} of people in a zone that differs from the national mix"
        print(f"  {cname[c]:26s} {cpop[c] / 1e6:7.1f} M  {why}")

    print("\nspot checks")
    for name, lat, lon in [
        ("Delhi", 28.6, 77.2), ("Chennai", 13.08, 80.27), ("Kolkata", 22.57, 88.36), ("Mumbai", 19.08, 72.88),
        ("Peshawar", 34.0, 71.5), ("Lahore", 31.55, 74.34), ("Karachi", 24.86, 67.01),
        ("Amritsar", 31.63, 74.87), ("Srinagar", 34.08, 74.80), ("Hyderabad (IND)", 17.38, 78.48),
        ("Kabul", 34.53, 69.17), ("Kandahar", 31.61, 65.71), ("Colombo", 6.93, 79.86), ("Jaffna", 9.66, 80.02), ("Barcelona", 41.39, 2.17),
        ("Madrid", 40.42, -3.70), ("Bilbao", 43.26, -2.93), ("Zurich", 47.37, 8.54), ("Geneva", 46.20, 6.14),
        ("Lugano", 46.00, 8.95), ("Montreal", 45.50, -73.57), ("Toronto", 43.65, -79.38),
        ("Quebec City", 46.81, -71.21), ("Vancouver", 49.28, -123.12), ("Honolulu", 21.31, -157.86),
        ("Tuba City (Navajo Nation)", 36.13, -111.24), ("Melilla", 35.29, -2.94), ("Vigo (Galicia)", 42.24, -8.72),
        ("Luanda", -8.84, 13.23), ("Bamako", 12.64, -8.0),
        ("Addis Ababa", 9.03, 38.74), ("Jijiga (Somali region, ETH)", 9.35, 42.80), ("Gode (Somali region, ETH)", 5.95, 43.55),
        ("Mekelle (Tigray)", 13.49, 39.47), ("Mogadishu", 2.05, 45.32), ("Kyiv", 50.45, 30.52), ("Donetsk", 48.0, 37.8),
        ("Kazan", 55.79, 49.12), ("Cusco", -13.53, -71.97), ("Durban", -29.86, 31.02), ("Cape Town", -33.92, 18.42),
        ("Cebu", 10.32, 123.89), ("Manila", 14.60, 120.98), ("Brussels", 50.85, 4.35), ("Antwerp", 51.22, 4.40),
        ("Beijing", 39.9, 116.4), ("Lagos", 6.45, 3.39),
    ]:
        r, col = int((90 - lat) / CELL), int((lon + 180) / CELL)
        k = int(lz[r * W + col])
        z = zones[k]
        if not z:
            print(f"  {name:30s} no zone")
            continue
        top = ", ".join(f"{l} {s:.1%}" for l, s in z["items"][:4])
        print(f"  {name:30s} {a3[z['c']]} zone {k:5d} local={str(z['local']):5s} approx={str(z['approx']):5s} {top}")

    print()
    for f in ("lang_zone.u16.gz", "lang_zones.json", "lang_meta.json"):
        print(f"{f:18s} {(OUT / f).stat().st_size / 1e6:7.3f} MB")


if __name__ == "__main__":
    main()
