"""Turning files into knowledge: documents, Wikipedia dumps and ready-made packs.

Supported: .txt .md .html .pdf .docx .csv .json .jsonl -> added to a pack as documents
           .xml / .xml.bz2 (Wikipedia dump)            -> a whole new pack
           .zip containing pack.json + pack.sqlite      -> a ready pack, installed as is
Imports run as background jobs; the web page polls their progress.
"""
import csv
import datetime
import html.parser
from html import unescape
import io
import json
import os
import re
import sqlite3
import threading
import time
import traceback
import uuid
import zipfile

from app.packs import PackWriter

DOC_EXT = {".txt", ".md", ".markdown", ".html", ".htm", ".pdf", ".docx", ".csv", ".json", ".jsonl"}
CHUNK_WORDS = 160


def kind_of(filename):
    name = filename.lower()
    if name.endswith((".xml.bz2", ".xml")):
        return "wikidump"
    if name.endswith(".zip"):
        return "pack"
    if os.path.splitext(name)[1] in DOC_EXT:
        return "document"
    return None


# ------------------------------------------------------------------ text extraction

def chunk_words(text, size=CHUNK_WORDS):
    """Paragraph-aware chunks of about `size` words."""
    out, cur = [], []
    for para in re.split(r"\n\s*\n", text):
        words = para.split()
        if not words:
            continue
        if cur and len(cur) + len(words) > size:
            out.append(" ".join(cur))
            cur = []
        while len(words) > size * 1.5:
            out.append(" ".join(words[:size]))
            words = words[size:]
        cur += words
    if cur:
        out.append(" ".join(cur))
    return out


def sections_to_chunks(sections):
    """[(section, text)] -> [(section, chunk)]"""
    return [(name, c) for name, text in sections for c in chunk_words(text)]


def split_markdown(text):
    sections, name, buf = [], "Introduction", []
    for line in text.splitlines():
        m = re.match(r"^\s{0,3}#{1,4}\s+(.+?)\s*#*\s*$", line)
        if m:
            if "".join(buf).strip():
                sections.append((name, "\n".join(buf)))
            name, buf = m.group(1).strip(), []
        else:
            buf.append(line)
    if "".join(buf).strip():
        sections.append((name, "\n".join(buf)))
    return sections


class _HTML(html.parser.HTMLParser):
    SKIP = {"script", "style", "nav", "footer", "header", "noscript", "svg"}
    BLOCK = {"p", "div", "li", "br", "tr", "section", "article", "table", "ul", "ol", "blockquote", "pre"}

    def __init__(self):
        super().__init__()
        self.sections, self.name, self.buf, self.skip, self.head, self.title = [], "Introduction", [], 0, None, ""

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skip += 1
        elif tag in ("h1", "h2", "h3"):
            self.head = []
        elif tag in self.BLOCK:
            self.buf.append("\n\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP:
            self.skip = max(0, self.skip - 1)
        elif tag in ("h1", "h2", "h3") and self.head is not None:
            heading = " ".join("".join(self.head).split())
            if "".join(self.buf).strip():
                self.sections.append((self.name, "".join(self.buf)))
            self.name, self.buf, self.head = heading or self.name, [], None
            if tag == "h1" and not self.title:
                self.title = heading

    def handle_data(self, data):
        if self.skip:
            return
        if self.head is not None:
            self.head.append(data)
        else:
            self.buf.append(data)


def extract(path, filename):
    """-> (title, [(section, text)])"""
    ext = os.path.splitext(filename.lower())[1]
    title = os.path.splitext(os.path.basename(filename))[0].replace("_", " ").strip()
    if ext in (".txt",):
        with open(path, encoding="utf-8", errors="replace") as f:
            return title, [("Text", f.read())]
    if ext in (".md", ".markdown"):
        with open(path, encoding="utf-8", errors="replace") as f:
            return title, split_markdown(f.read())
    if ext in (".html", ".htm"):
        p = _HTML()
        with open(path, encoding="utf-8", errors="replace") as f:
            p.feed(f.read())
        if "".join(p.buf).strip():
            p.sections.append((p.name, "".join(p.buf)))
        return p.title or title, p.sections
    if ext == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(path)
        meta_title = (reader.metadata.title if reader.metadata else None) or title
        return meta_title, [(f"Page {i}", page.extract_text() or "") for i, page in enumerate(reader.pages, 1)]
    if ext == ".docx":
        with zipfile.ZipFile(path) as z:
            xml = z.read("word/document.xml").decode("utf-8", "replace")
        sections, name, buf = [], "Introduction", []
        for para in re.findall(r"<w:p[ >].*?</w:p>", xml, flags=re.S):
            text = "".join(re.findall(r"<w:t[^>]*>([^<]*)</w:t>", para))
            text = unescape(text)
            if re.search(r'<w:pStyle w:val="(Heading|Title)', para):
                if buf:
                    sections.append((name, "\n\n".join(buf)))
                name, buf = text.strip() or name, []
            elif text.strip():
                buf.append(text)
        if buf:
            sections.append((name, "\n\n".join(buf)))
        return title, sections
    if ext == ".csv":
        with open(path, encoding="utf-8", errors="replace", newline="") as f:
            rows = list(csv.reader(f))
        if not rows:
            return title, []
        head, lines = rows[0], []
        for r in rows[1:]:
            lines.append("; ".join(f"{h}: {v}" for h, v in zip(head, r) if v.strip()))
        return title, [("Rows", "\n\n".join(lines))]
    if ext in (".json", ".jsonl"):
        with open(path, encoding="utf-8", errors="replace") as f:
            raw = f.read()
        items = [json.loads(line) for line in raw.splitlines() if line.strip()] if ext == ".jsonl" else json.loads(raw)
        if isinstance(items, dict):
            items = [items]
        parts = []
        for it in items:
            if isinstance(it, dict):
                t = it.get("title") or it.get("name") or it.get("question")
                body = it.get("text") or it.get("content") or it.get("body") or it.get("answer")
                parts.append((str(t), str(body)) if t and body else
                             ("Item", "; ".join(f"{k}: {v}" for k, v in it.items())))
            else:
                parts.append(("Item", str(it)))
        return title, [(s, b) for s, b in parts]
    raise ValueError(f"unsupported file type: {filename}")


# ------------------------------------------------------------------ ready-made packs

def install_pack_zip(path, packs_root, new_id):
    """Copy pack.json + pack.sqlite out of a zip (nothing else is extracted)."""
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        meta_name = next((n for n in names if n.endswith("pack.json")), None)
        db_name = next((n for n in names if n.endswith("pack.sqlite")), None)
        if not meta_name or not db_name:
            raise ValueError("this zip is not a knowledge pack (needs pack.json and pack.sqlite)")
        meta = json.loads(z.read(meta_name))
        folder = os.path.join(packs_root, new_id(meta.get("name") or meta.get("id") or "pack"))
        os.makedirs(folder)
        db_path = os.path.join(folder, "pack.sqlite")
        with z.open(db_name) as src, open(db_path, "wb") as dst:
            while chunk := src.read(1 << 20):
                dst.write(chunk)
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master")}
        if not {"docs", "chunks", "chunks_fts"} <= tables:
            raise ValueError("pack.sqlite does not have the expected tables")
    finally:
        db.close()
    meta["id"] = os.path.basename(folder)
    with open(os.path.join(folder, "pack.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1, ensure_ascii=False)
    return meta["id"]


def export_pack_zip(folder, out_stream):
    with zipfile.ZipFile(out_stream, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(os.path.join(folder, "pack.json"), "pack.json")
        z.write(os.path.join(folder, "pack.sqlite"), "pack.sqlite")


# ------------------------------------------------------------------ background jobs

class Jobs:
    def __init__(self, packs):
        self.packs, self.jobs, self.lock = packs, {}, threading.Lock()

    def list(self):
        with self.lock:
            return sorted(self.jobs.values(), key=lambda j: j["started"], reverse=True)[:20]

    def _update(self, jid, **kw):
        with self.lock:
            self.jobs[jid].update(kw)

    def start(self, upload_path, filename, pack_id=None, pack_name=None):
        kind = kind_of(filename)
        if not kind:
            raise ValueError(f"unsupported file type: {filename}")
        jid = uuid.uuid4().hex[:10]
        with self.lock:
            self.jobs[jid] = {"id": jid, "file": filename, "kind": kind, "state": "running", "progress": 0.0,
                              "message": "starting", "pack": pack_id, "started": time.time()}
        threading.Thread(target=self._run, args=(jid, upload_path, filename, kind, pack_id, pack_name),
                         daemon=True).start()
        return jid

    def _run(self, jid, path, filename, kind, pack_id, pack_name):
        pm = self.packs
        try:
            today = datetime.date.today().isoformat()
            if kind == "pack":
                self._update(jid, message="installing pack")
                pid = install_pack_zip(path, pm.root, pm.new_id)
                msg = "pack installed"
            elif kind == "wikidump":
                name = pack_name or os.path.basename(filename).split("-")[0] + " Wikipedia"
                pid = pm.new_id(name)
                from app.wikidump import build_from_dump
                self._update(jid, pack=pid, message="reading the dump")
                docs, _ = build_from_dump(path, os.path.join(pm.root, pid),
                                          {"id": pid, "name": name, "created": today,
                                           "description": f"Built from {filename}"},
                                          progress=lambda f, m: self._update(jid, progress=f, message=m))
                msg = f"{docs:,} articles"
            else:
                pid = pack_id or pm.new_id(pack_name or "My documents")
                folder = os.path.join(pm.root, pid)
                meta = {} if os.path.exists(os.path.join(folder, "pack.json")) else {
                    "id": pid, "name": pack_name or "My documents", "created": today,
                    "description": "Documents added in the app", "license": "your own files", "source": "uploads"}
                self._update(jid, pack=pid, message="reading the file")
                title, sections = extract(path, filename)
                chunks = sections_to_chunks(sections)
                if not chunks:
                    raise ValueError("no text found in this file")
                w = PackWriter(folder, meta)
                base, n = title, 2
                while w.has_doc(title):
                    title, n = f"{base} ({n})", n + 1
                w.add(title, chunks)
                w.close()
                msg = f"added \"{title}\" ({len(chunks)} passages)"
            pm.refresh(pid)
            self._update(jid, state="done", progress=1.0, message=msg, pack=pid)
        except Exception as e:
            traceback.print_exc()
            self._update(jid, state="error", message=str(e))
        finally:
            try:
                os.remove(path)  # uploads are temporary
            except OSError:
                pass
