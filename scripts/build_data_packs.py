"""Build knowledge packs from two structured open sources whose facts overlap with Wikipedia but often differ
(other years, other counting): good for testing what LSLM does when packs disagree.

    uv run python scripts/build_data_packs.py factbook data_raw/factbook     # -> packs/factbook
    uv run python scripts/build_data_packs.py geonames data_raw/geonames     # -> packs/geonames

factbook  CIA World Factbook country profiles, public domain, from github.com/factbook/factbook.json
          (the CIA closed the Factbook in February 2026; this is its last edition, figures mostly 2024-2025).
geonames  GeoNames cities with 15,000+ people (cities15000.txt, countryInfo.txt, admin1CodesASCII.txt from
          download.geonames.org/export/dump), CC BY 4.0.
"""
import argparse
import csv
import datetime
import glob
import json
import html
import os
import re
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from app.packs import PackWriter  # noqa: E402

TODAY = datetime.date.today().isoformat()


# ---------------------------------------------------------------- Factbook
FB_SECTIONS = ["Introduction", "Geography", "People and Society", "Government", "Economy"]
FB_SKIP = {"Map references", "Geographic coordinates", "Diplomatic representation in the US",
           "Diplomatic representation from the US", "International organization participation",
           "International law organization participation", "Flag", "National symbol(s)", "National color(s)",
           "Household income or consumption by percentage share", "Dependency ratios", "Age structure"}


def clean(s):
    s = html.unescape(re.sub(r"<br\s*/?>|</p>\s*<p>", " ", str(s)))
    s = re.sub(r"<[^>]+>", "", s)
    return re.sub(r"\s+", " ", s).strip()


def flatten(v):
    """A Factbook field: {'text': ...}, a string, or named parts; of yearly series only the newest is kept."""
    if isinstance(v, str):
        return clean(v)
    if "text" in v and len(v) <= 2:
        return clean(v["text"]) + (f" ({clean(v['note'])})" if v.get("note") else "")
    parts, years_seen = [], False
    for k, sub in v.items():
        if k == "note":
            continue
        if re.search(r" (19|20)\d\d$", k):
            if years_seen:
                continue
            years_seen = True
        text = flatten(sub)
        if text:
            parts.append(f"{k.strip()}: {text}")
    return "; ".join(parts)


def field(d, *path):
    for p in path:
        if not isinstance(d, dict):
            return ""
        d = d.get(p) or d.get(p + " ") or {}
    return flatten(d) if d else ""


def factbook(src, out):
    w = PackWriter(os.path.join(out, "factbook"), {
        "id": "factbook", "name": "CIA World Factbook", "description":
        "Country profiles from the last edition of the CIA World Factbook (closed in February 2026); "
        "figures mostly 2024-2025 estimates",
        "license": "Public domain", "source": "https://github.com/factbook/factbook.json", "created": TODAY}, bulk=True)
    aliases, n = [], 0
    for path in sorted(glob.glob(os.path.join(src, "*", "*.json"))):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        names = d.get("Government", {}).get("Country name", {})
        title = ""
        for k in ("conventional short form", "conventional long form"):
            t = clean((names.get(k) or {}).get("text", ""))
            if t and t.lower() != "none":
                title = t
                break
        title = title or os.path.splitext(os.path.basename(path))[0]
        title = re.sub(r"\s*\(.*\)$", "", title)
        long = clean((names.get("conventional long form") or {}).get("text", ""))
        if long and long.lower() != "none" and long != title:
            aliases.append((long, title))
        facts = [("capital", re.sub(r";.*", "", field(d, "Government", "Capital", "name"))),
                 ("population estimate", field(d, "People and Society", "Population", "total")
                  or field(d, "People and Society", "Population")),
                 ("area total", field(d, "Geography", "Area", "total")),
                 ("government type", field(d, "Government", "Government type")),
                 ("independence", field(d, "Government", "Independence")),
                 ("languages", field(d, "People and Society", "Languages", "Languages")[:300]),
                 ("GDP per capita (PPP)", field(d, "Economy", "Real GDP per capita")),
                 ("life expectancy at birth", field(d, "People and Society", "Life expectancy at birth", "total population")),
                 ("highest point", field(d, "Geography", "Elevation", "highest point"))]
        chunks = [("Facts", "; ".join(f"{k}: {v}" for k, v in facts if v and v.lower() != "none")[:1500])]
        for sec in FB_SECTIONS:
            buf = ""
            for name, v in (d.get(sec) or {}).items():
                if name in FB_SKIP:
                    continue
                text = flatten(v)
                if not text or text.lower() == "none":
                    continue
                entry = f"{name}: {text}" if sec != "Introduction" else text
                entry = entry[:1800]
                if buf and len(buf) + len(entry) > 1200:
                    chunks.append((sec, buf))
                    buf = ""
                buf = (buf + "\n" + entry).strip()
            if buf:
                chunks.append((sec, buf))
        rel = os.path.relpath(path, src).replace(os.sep, "/")
        w.add(title, [c for c in chunks if c[1]], url=f"https://github.com/factbook/factbook.json/blob/master/{rel}")
        n += 1
    w.add_aliases(aliases)
    docs, chunks = w.close()
    print(f"factbook: {docs} profiles, {chunks} passages")


# ---------------------------------------------------------------- GeoNames
THE = {"Netherlands", "Philippines", "Bahamas", "Maldives", "Gambia", "Comoros", "Seychelles", "Vatican",
       "Holy See", "Ivory Coast", "Congo", "Sudan", "Isle of Man", "Gaza Strip", "West Bank"}


def the(country):
    """'the United States', 'the Netherlands', but 'France'."""
    if country in THE or country.startswith(("United ", "Republic", "Dominican Republic", "Central African",
                                              "Czech", "Democratic")) or country.endswith(" Islands"):
        return "the " + country
    return country


def geonames(src, out):
    countries = {}
    with open(os.path.join(src, "countryInfo.txt"), encoding="utf-8") as f:
        for line in f:
            if not line.startswith("#") and line.strip():
                c = line.rstrip("\n").split("\t")
                countries[c[0]] = c[4]
    admin1 = {}
    with open(os.path.join(src, "admin1CodesASCII.txt"), encoding="utf-8") as f:
        for line in f:
            c = line.rstrip("\n").split("\t")
            admin1[c[0]] = c[1]
    rows = []
    with open(os.path.join(src, "cities15000.txt"), encoding="utf-8") as f:
        for r in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            pop = int(r[14] or 0)
            if pop <= 0:
                continue
            rows.append({"id": r[0], "name": r[1], "lat": float(r[4]), "lon": float(r[5]), "code": r[7],
                         "country": countries.get(r[8], r[8]), "region": admin1.get(f"{r[8]}.{r[10]}", ""),
                         "pop": pop, "elev": r[15], "dem": r[16], "tz": r[17], "updated": r[18]})
    rows.sort(key=lambda x: -x["pop"])
    seen = set()
    w = PackWriter(os.path.join(out, "geonames"), {
        "id": "geonames", "name": "GeoNames cities", "description":
        "Cities and towns with 15,000 or more people: population, region, elevation, time zone (GeoNames, "
        f"downloaded {TODAY})", "license": "CC BY 4.0", "source": "https://www.geonames.org", "created": TODAY}, bulk=True)
    for x in rows:
        place = ", ".join(p for p in (x["region"], x["country"]) if p)
        # the biggest place of a name gets the plain title; the others say where they are
        title = x["name"] if x["name"].lower() not in seen else f"{x['name']} ({place})"
        seen.add(x["name"].lower())
        country = the(x["country"])
        if x["code"] == "PPLC":
            what = f"the capital of {country}"
        elif x["code"] == "PPLA" and x["region"]:
            what = f"a city in {country} and the administrative centre of {x['region']}"
        else:
            what = f"a city in {x['region'] + ', ' if x['region'] else ''}{country}"
        elev = f"{int(x['elev'])} metres" if x["elev"] else (f"about {int(x['dem'])} metres (terrain model)"
                                                             if x["dem"] not in ("", "-9999") else "")
        intro = (f"{x['name']} is {what}. It has a population of {x['pop']:,} (GeoNames, record updated "
                 f"{x['updated']}).") + (f" It lies {elev} above sea level." if elev else "") + \
            (f" Time zone: {x['tz']}." if x["tz"] else "")
        facts = [("country", x["country"]), ("region", x["region"]), ("population total", f"{x['pop']:,}"),
                 ("population as of", x["updated"]), ("elevation m", x["elev"] or ""),
                 ("time zone", x["tz"]), ("coordinates", f"{x['lat']:.4f}, {x['lon']:.4f}")]
        w.add(title, [("Introduction", intro), ("Facts", "; ".join(f"{k}: {v}" for k, v in facts if v))],
              url=f"https://www.geonames.org/{x['id']}")
    docs, chunks = w.close()
    print(f"geonames: {docs} places, {chunks} passages")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["factbook", "geonames"])
    ap.add_argument("src")
    ap.add_argument("--out", default=os.path.join(ROOT, "packs"))
    args = ap.parse_args()
    (factbook if args.kind == "factbook" else geonames)(args.src, args.out)


if __name__ == "__main__":
    main()
