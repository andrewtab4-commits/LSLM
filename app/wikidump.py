"""Wikipedia XML dump -> knowledge pack. Streams the dump: any size works without loading it into RAM.

Dumps: https://dumps.wikimedia.org/<wiki>/latest/<wiki>-latest-pages-articles-multistream.xml.bz2
Text is CC BY-SA 4.0: answers show the article link, which is the attribution the licence asks for.
"""
import bz2
import os
import re
import urllib.parse
import xml.etree.ElementTree as ET
from multiprocessing import Pool

from app.packs import PackWriter

SKIP_SECTIONS = {"references", "other websites", "related pages", "sources", "notes", "further reading",
                 "external links", "see also", "gallery", "footnotes", "bibliography", "citations",
                 "other pages", "links", "reference", "note"}
CHUNK_WORDS = 160
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]


def date_template(t):
    """{{birth date|1879|3|14}} -> '14 March 1879'; {{start date|2001}} -> '2001'. None if not a date."""
    name = str(t.name).strip().lower()
    if not ("date" in name or name in ("dob", "dts", "circa", "c.")):
        return None
    pos = [p.value.strip_code().strip() for p in t.params if not p.showkey]
    nums = []
    for v in pos:
        if re.fullmatch(r"\d{1,4}", v):
            nums.append(int(v))
        elif nums:
            break
    if name in ("circa", "c.") and pos:
        return "c. " + pos[0]
    if len(nums) >= 3 and 1 <= nums[1] <= 12 and 1 <= nums[2] <= 31:
        return f"{nums[2]} {MONTHS[nums[1] - 1]} {nums[0]}"
    if len(nums) == 2 and 1 <= nums[1] <= 12:
        return f"{MONTHS[nums[1] - 1]} {nums[0]}"
    if len(nums) == 1:
        return str(nums[0])
    if pos and re.search(r"\d{3,4}", pos[0]):  # {{birth date|March 14, 1879}}
        return pos[0]
    return None


def clean_inline(code):
    """Wikitext node list -> plain text (links keep their visible text)."""
    import mwparserfromhell as mw
    for t in code.filter_templates(recursive=False):
        name = str(t.name).strip().lower()
        try:
            if name in ("convert", "cvt") and len(t.params) >= 2:
                code.replace(t, f"{t.params[0].value.strip_code().strip()} {t.params[1].value.strip_code().strip()}")
            elif name in ("lang", "lang-en", "nowrap", "nobr", "small", "big") and t.params:
                code.replace(t, t.params[-1].value.strip_code())
            elif (d := date_template(t)) is not None:
                code.replace(t, d)
            else:
                code.remove(t)
        except ValueError:
            pass
    for tag in code.filter_tags(recursive=False):
        if str(tag.tag).lower() in ("ref", "gallery", "math", "table", "references", "div", "imagemap", "timeline"):
            try:
                code.remove(tag)
            except ValueError:
                pass
    for link in code.filter_wikilinks(recursive=False):
        target = str(link.title).strip().lower()
        if target.startswith(("file:", "image:", "category:", "media:")) or re.match(r"^[a-z\-]{2,12}:", target):
            try:
                code.remove(link)
            except ValueError:
                pass
    text = code.strip_code(normalize=True, collapse=True)
    text = re.sub(r"\{\|.*?\|\}", " ", text, flags=re.S)  # leftover tables
    text = re.sub(r"\(\s*(?:(?:or|and)\b|[,;:\s])*\)", "", text)  # brackets emptied by removed templates
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" ([,.;:])", r"\1", text)
    return text


def infobox_facts(wikicode):
    """'Infobox ...' templates -> 'key: value' lines (they hold dates, numbers, places)."""
    lines = []
    for t in wikicode.filter_templates(recursive=False):
        if not str(t.name).strip().lower().startswith(("infobox", "taxobox", "speciesbox", "automatic taxobox")):
            continue
        import mwparserfromhell as mw
        for p in t.params:
            key = str(p.name).strip().replace("_", " ")
            if not key or key.isdigit() or re.search(r"image|caption|alt|map|logo|signature|footnote|width|size|"
                                                     r"coordinates|blank|website|url", key, re.I):
                continue
            val = clean_inline(mw.parse(str(p.value)))
            val = " ".join(val.split())
            if val and len(val) < 200:
                lines.append(f"{key}: {val}")
    return lines


def chunk_section(paragraphs):
    out, cur = [], []
    for p in paragraphs:
        words = p.split()
        if cur and len(cur) + len(words) > CHUNK_WORDS:
            out.append(" ".join(cur))
            cur = []
        while len(words) > CHUNK_WORDS * 1.5:  # very long paragraph: cut at a sentence end
            cut = " ".join(words[:CHUNK_WORDS])
            k = cut.rfind(". ")
            k = k + 1 if k > 200 else len(cut)
            out.append(cut[:k].strip())
            words = (cut[k:] + " " + " ".join(words[CHUNK_WORDS:])).split()
        cur += words
    if cur:
        out.append(" ".join(cur))
    return out


def parse_article(item):
    """(title, wikitext) -> (title, [(section, text)]) or None."""
    import mwparserfromhell as mw
    title, raw = item
    try:
        code = mw.parse(raw)
    except Exception:
        return None
    facts = infobox_facts(code)
    sections = code.get_sections(levels=[2], include_lead=True, include_headings=True)
    chunks = []
    for i, sec in enumerate(sections):
        heads = sec.filter_headings(recursive=False)
        name = "Introduction" if i == 0 and not (heads and str(sec).lstrip().startswith("==")) else (
            heads[0].title.strip_code().strip() if heads else "Introduction")
        if name.lower() in SKIP_SECTIONS:
            continue
        for h in sec.filter_headings(recursive=False):
            try:
                sec.replace(h, f"\n\n{h.title.strip_code().strip()}.\n\n")
            except ValueError:
                pass
        text = clean_inline(sec)
        paras = [" ".join(p.split()) for p in re.split(r"\n\s*\n", text)]
        paras = [p for p in paras if len(p) > 30 and not p.startswith(("*", "#", "|", "!"))]
        for c in chunk_section(paras):
            chunks.append((name, c))
    if facts:
        chunks.insert(1 if chunks else 0, ("Facts", "; ".join(facts)))
    if not chunks or sum(len(c) for _, c in chunks) < 120:
        return None
    return title, chunks



class _Counted:
    """File wrapper that remembers how many bytes were read (for a progress bar)."""

    def __init__(self, f):
        self.f, self.n = f, 0

    def read(self, size=-1):
        b = self.f.read(size)
        self.n += len(b)
        return b


def iter_pages_counted(path, counter):
    raw = open(path, "rb")
    counter.f = raw
    f = bz2.open(counter, "rb") if path.endswith(".bz2") else counter
    title = ns = redirect = text = None
    for event, el in ET.iterparse(f, events=("end",)):
        tag = el.tag.rsplit("}", 1)[-1]
        if tag == "title":
            title = el.text
        elif tag == "ns":
            ns = el.text
        elif tag == "redirect":
            redirect = el.get("title")
        elif tag == "text":
            text = el.text or ""
        elif tag == "page":
            yield title, ns, redirect, text
            title = ns = redirect = text = None
            el.clear()


def guess_site(path):
    """'simplewiki-2026...' -> https://simple.wikipedia.org"""
    m = re.match(r"([a-z_\-]+?)wiki", os.path.basename(path))
    lang = (m.group(1) if m else "en").replace("_", "-")
    return f"https://{lang}.wikipedia.org"


def build_from_dump(path, folder, meta, site=None, limit=0, workers=None, progress=None):
    """progress(fraction, message) is called now and then."""
    site = site or guess_site(path)
    total = os.path.getsize(path)
    counter = _Counted(None)
    writer = PackWriter(folder, dict(meta, license="CC BY-SA 4.0", source=site,
                                     dump=os.path.basename(path)), bulk=True)
    redirects = []

    def articles():
        n = 0
        for title, ns, redirect, text in iter_pages_counted(path, counter):
            if ns != "0" or not title:
                continue
            if redirect:
                redirects.append((title, redirect))
                continue
            if re.match(r"#redirect", text or "", re.I):
                continue
            yield title, text
            n += 1
            if limit and n >= limit:
                return

    n_docs = 0
    with Pool(workers or max(1, (os.cpu_count() or 2) - 1)) as pool:
        for res in pool.imap(parse_article, articles(), chunksize=64):
            if not res:
                continue
            title, chunks = res
            writer.add(title, chunks, url=f"{site}/wiki/{urllib.parse.quote(title.replace(' ', '_'))}")
            n_docs += 1
            if progress and n_docs % 2000 == 0:
                progress(min(0.95, counter.n / total), f"{n_docs:,} articles")
    if progress:
        progress(0.96, "building the search index")
    writer.add_aliases(redirects)
    return writer.close()
