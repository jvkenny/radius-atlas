"""Parse the CIA World Factbook JSON archive into per-country composition shares.

The Factbook publishes languages, religions and ethnic groups as prose
("Hindi 43.6%, Bengali 8%, ... (2011 est.)"). This turns that prose into
[[label, share], ...] lists, with flags where the source gives no percentages.
"""
from __future__ import annotations

import html
import json
import re
import subprocess
from pathlib import Path

TAG = re.compile(r"<[^>]+>")
PAREN = re.compile(r"\([^()]*\)")
ITEM = re.compile(
    r"^(?:and\s+)?(?P<name>.*?[A-Za-z\)])\s*"
    r"(?:less than|more than|approximately|about|around|over|under|nearly|almost|roughly|at least|up to|<|>|~)?\s*"
    r"(?P<pct>\d+(?:\.\d+)?)(?:\s*-\s*(?P<hi>\d+(?:\.\d+)?))?\s*%"
)
YEAR = re.compile(r"\((?:[^()]*?)((?:19|20)\d{2})[^()]*\)")

RELIGION_FAMILIES = [
    ("Muslim", r"muslim|islam|sunni|shia|shi'a|ibadhi|ahmadi|alawite|druze"),
    ("Christian", r"christ|catholic|protestant|orthodox|evangel|anglican|lutheran|baptist|methodist|pentecost|"
                  r"adventist|presbyter|reformed|calvin|mormon|latter|jehovah|apostolic|church|congregation|"
                  r"coptic|assembl|kimbanguist|zion|charismatic|moravian|maronite|uniat|armenian|ekalesia|"
                  r"tewahedo|salvation army|brethren|nazarene|new apostolic|born again|iglesia|aglipayan|rastafar"),
    ("Hindu", r"hindu"),
    ("Buddhist", r"buddh|lamais"),
    ("Jewish", r"jew|juda"),
    ("Sikh", r"sikh"),
    ("Folk / traditional", r"folk|tradition|animis|indigenous|ethnic relig|voodoo|vodou|vodoun|shaman|spirit|"
                           r"shinto|tao|confuc|ancestor|tribal|kebatinan|cao dai|hoa hao|badimo|modekngei|santeria|candombl|umbanda"),
    ("Unaffiliated", r"\bnone\b|no relig|unaffiliat|atheis|agnost|non-?relig|nonbeliev|non-?believ|secular|irreligi|not relig|nothing"),
    ("Other / unspecified", r"other|unspecif|unknown|not stated|undeclared|refused|no answer|undetermined|no response|did not"),
]
LANGUAGE_ALIAS = {
    "english only": "English", "standard chinese or mandarin": "Mandarin Chinese", "mandarin": "Mandarin Chinese",
    "standard chinese": "Mandarin Chinese", "putonghua": "Mandarin Chinese", "castilian spanish": "Spanish",
    "castilian": "Spanish", "farsi": "Persian", "persian or farsi": "Persian", "standard arabic": "Arabic",
    "modern standard arabic": "Arabic", "brazilian portuguese": "Portuguese", "bangla": "Bengali",
    "filipino": "Tagalog / Filipino", "tagalog": "Tagalog / Filipino", "bahasa indonesia": "Indonesian",
    "bahasa malaysia": "Malay", "bahasa melayu": "Malay", "kiswahili": "Swahili", "swahili or kiswahili": "Swahili",
    "turkish": "Turkish", "burmese": "Burmese", "khmer": "Khmer", "lao": "Lao", "german or standard german": "German",
    "swiss german": "German", "french only": "French", "other languages": "Other / unspecified",
}
OTHER = re.compile(r"^(other|unspecified|unknown|none|not stated|undeclared|various|not declared|no answer|refused)\b", re.I)


def clean(text: str) -> str:
    text = html.unescape(TAG.sub(" ", text or "")).replace("\xa0", " ")
    return re.sub(r"\s+", " ", text).strip()


def strip_parens(text: str) -> str:
    prev = None
    while prev != text:
        prev = text
        text = PAREN.sub(" ", text)
    return re.sub(r"\s+", " ", text)


def parse_shares(raw: str) -> dict | None:
    """Return {"items": [[label, share]], "year": int|None, "approx": bool, "multi": bool} or None."""
    text = clean(raw)
    if not text:
        return None
    year_m = YEAR.findall(text)
    year = int(year_m[-1]) if year_m else None
    body = re.split(r"\bnote\b\s*\d*\s*[:-]", text, flags=re.I)[0]
    body = strip_parens(body)

    items: list[list] = []
    for token in re.split(r"[,;]", body):
        token = token.strip(" .")
        if not token:
            continue
        m = ITEM.match(token)
        if not m:
            continue
        name = m["name"].strip(" :-")
        name = re.sub(r"^(and|or|includes?|including|mainly|predominantly|mostly)\s+", "", name, flags=re.I).strip()
        if not name or len(name) > 60:
            continue
        if name[0].isdigit():  # "13 minority languages 7%"
            name = "Other / unspecified"
        pct = float(m["pct"])
        if m["hi"]:
            pct = (pct + float(m["hi"])) / 2
        if pct <= 0 or pct > 100:
            continue
        items.append([name, pct])

    if not items:
        # No percentages published: the Factbook lists the principal group first.
        tokens = [re.sub(r"\s+", " ", t).strip(" .") for t in re.split(r"[,;]", body)]
        tokens = [t for t in tokens if t and not t[0].isdigit()]  # skip counts such as "55 languages"
        first = tokens[0] if tokens else ""
        if not first or len(first) > 60 or first.lower() in ("na", "none", "n/a"):
            return None
        return {"items": [[first, 1.0]], "year": year, "approx": True, "multi": False}

    total = sum(p for _, p in items)
    multi = total > 112  # multiple responses allowed; shares are normalised
    if total < 99:
        items.append(["Other / unspecified", 100 - total])
        total = 100
    merged: dict[str, float] = {}
    for name, pct in items:
        merged[name] = merged.get(name, 0) + pct / total
    out = sorted(([k, round(v, 4)] for k, v in merged.items()), key=lambda kv: -kv[1])
    return {"items": out, "year": year, "approx": False, "multi": multi}


def tidy_label(name: str) -> str:
    name = re.sub(r"\s+", " ", name).strip()
    if OTHER.match(name):
        return "Other / unspecified"
    return name[0].upper() + name[1:] if name else name


def religion_family(label: str) -> str:
    low = label.lower()
    for family, pattern in RELIGION_FAMILIES[:-1]:
        if re.search(pattern, low):
            return family
    return "Other / unspecified"


def languages(parsed: dict | None) -> dict | None:
    if not parsed:
        return None
    merged: dict[str, float] = {}
    for name, share in parsed["items"]:
        key = re.sub(r"\s+(only|language|languages)$", "", name.strip(), flags=re.I)
        label = LANGUAGE_ALIAS.get(key.lower(), tidy_label(key))
        merged[label] = merged.get(label, 0) + share
    parsed["items"] = sorted(([k, round(v, 4)] for k, v in merged.items()), key=lambda kv: -kv[1])
    return parsed


def religions(parsed: dict | None) -> dict | None:
    if not parsed:
        return None
    fam: dict[str, float] = {}
    for name, share in parsed["items"]:
        f = religion_family(name)
        fam[f] = fam.get(f, 0) + share
    parsed["detail"] = [[tidy_label(n), s] for n, s in parsed["items"]][:8]
    parsed["items"] = sorted(([k, round(v, 4)] for k, v in fam.items()), key=lambda kv: -kv[1])
    return parsed


def ethnic(parsed: dict | None) -> dict | None:
    if not parsed:
        return None
    merged: dict[str, float] = {}
    for n, s in parsed["items"]:
        merged[tidy_label(n)] = merged.get(tidy_label(n), 0) + s
    parsed["items"] = sorted(([k, round(v, 4)] for k, v in merged.items()), key=lambda kv: -kv[1])
    return parsed


def first_number(text: str | None) -> float | None:
    m = re.search(r"-?\d+(?:\.\d+)?", clean(text or "").replace(",", ""))
    return float(m.group()) if m else None


def dig(d: dict, *keys) -> str | None:
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d.get("text") if isinstance(d, dict) else d


def load_factbook(root: Path) -> tuple[dict[str, dict], dict]:
    by_name: dict[str, dict] = {}
    for path in sorted(root.glob("*/*.json")):
        if path.parent.name in ("meta", "oceans", "world"):
            continue
        d = json.loads(path.read_text())
        ps = d.get("People and Society") or {}
        if not ps:
            continue
        gov = d.get("Government", {}).get("Country name", {})
        names = {clean(dig(gov, k) or "") for k in ("conventional short form", "conventional long form")}
        names = {n for n in names if n and n.lower() != "none"}
        lang_raw = dig(ps, "Languages", "Languages") or dig(ps, "Languages")
        rec = {
            "lang": languages(parse_shares(lang_raw or "")),
            "rel": religions(parse_shares(dig(ps, "Religions") or "")),
            "eth": ethnic(parse_shares(dig(ps, "Ethnic groups") or "")),
            "age": first_number(dig(ps, "Median age", "total")),
            "urban": first_number(dig(ps, "Urbanization", "urban population")),
            "lit": first_number(dig(ps, "Literacy", "total population")),
            "tfr": first_number(dig(ps, "Total fertility rate")),
            "imr": first_number(dig(ps, "Infant mortality rate", "total")),
            "young": first_number(dig(ps, "Age structure", "0-14 years")),
            "old": first_number(dig(ps, "Age structure", "65 years and over")),
            "sexr": first_number(dig(ps, "Sex ratio", "total population")),
            "water": first_number((dig(ps, "Drinking water source", "improved: total") or "").replace("total:", "")),
            "elec": first_number(dig(d.get("Energy") or {}, "Electricity access", "electrification - total population")),
            "net": first_number(dig(d.get("Communications") or {}, "Internet users", "percent of population")),
            "fb": path.stem,
        }
        for n in names:
            by_name[n] = rec
        by_name["@" + path.stem] = rec
    try:
        date = subprocess.run(["git", "-C", str(root), "log", "-1", "--format=%cs"], capture_output=True, text=True).stdout.strip()
    except OSError:
        date = "unknown"
    return by_name, {"commit_date": date}


if __name__ == "__main__":
    import sys
    by_name, _ = load_factbook(Path(sys.argv[1]))
    for name in sys.argv[2:]:
        print(name, json.dumps(by_name.get(name), ensure_ascii=False, indent=1))
