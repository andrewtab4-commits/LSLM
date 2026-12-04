"""Knowledge packs: self-contained folders the assistant searches instead of remembering facts.

A pack is a folder in packs/:
    packs/<id>/pack.json     name, description, license, source, counts
    packs/<id>/pack.sqlite   docs, chunks, aliases + an FTS5 full-text index

Packs are opened read-only and searched on disk (SQLite pages are read on demand),
so a pack of any size costs almost no RAM. Several packs can be enabled at once.
"""
import json
import os
import re
import sqlite3
import time

SCHEMA = """
CREATE TABLE docs(id INTEGER PRIMARY KEY, title TEXT NOT NULL, url TEXT);
CREATE TABLE chunks(id INTEGER PRIMARY KEY, doc_id INTEGER NOT NULL, title TEXT NOT NULL,
                    section TEXT NOT NULL, text TEXT NOT NULL);
CREATE TABLE aliases(alias TEXT NOT NULL, doc_id INTEGER NOT NULL);
CREATE VIRTUAL TABLE chunks_fts USING fts5(title, section, text, content='chunks', content_rowid='id',
                                           tokenize='porter unicode61 remove_diacritics 2');
"""
INDEXES = """
CREATE INDEX docs_title ON docs(title COLLATE NOCASE);
CREATE INDEX aliases_alias ON aliases(alias COLLATE NOCASE);
CREATE INDEX chunks_doc ON chunks(doc_id);
INSERT INTO chunks_fts(chunks_fts) VALUES('optimize');
"""

STOP = set("""a an the of in on at to for from by with about as into over under and or but not no is are was were be been
being do does did done have has had having what which who whom whose when where why how that this these those it its
there their they them he she his her we our you your i me my can could should would will shall may might must than then
so such very just also any some all each many much more most other tell explain describe give show please know find
whats who's what's let us info information""".split())


def fts_query(text, mode="OR"):
    words = [w for w in re.findall(r"[\w]+", text.lower()) if w not in STOP and len(w) > 1]
    words = list(dict.fromkeys(words))[:12]
    return f" {mode} ".join(f'"{w}"' for w in words)


class Pack:
    def __init__(self, folder):
        self.folder = folder
        self.id = os.path.basename(folder.rstrip("/\\"))
        with open(os.path.join(folder, "pack.json"), encoding="utf-8") as f:
            self.meta = json.load(f)
        path = os.path.join(folder, "pack.sqlite")
        self.db = sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)
        self.db.execute("PRAGMA cache_size=-8192")  # 8 MB page cache: the pack stays on disk

    @property
    def name(self):
        return self.meta.get("name", self.id)

    def _by_title(self, query, limit):
        """Chunks of the article whose title (or redirect alias) is exactly the query."""
        q = query.strip().strip("?.!").strip()
        q = re.sub(r"^(who|what|where|when)\s+(is|was|are|were)\s+(the\s+|a\s+|an\s+)?", "", q, flags=re.I)
        row = self.db.execute("SELECT id FROM docs WHERE title = ? COLLATE NOCASE", (q,)).fetchone()
        if not row:
            row = self.db.execute("SELECT doc_id FROM aliases WHERE alias = ? COLLATE NOCASE", (q,)).fetchone()
        if not row:
            return []
        return self.db.execute("SELECT id, title, section, text FROM chunks WHERE doc_id = ? ORDER BY id LIMIT ?",
                               (row[0], limit)).fetchall()

    def _doc_id(self, name):
        row = self.db.execute("SELECT id FROM docs WHERE title = ? COLLATE NOCASE", (name,)).fetchone()
        if not row:
            row = self.db.execute("SELECT doc_id FROM aliases WHERE alias = ? COLLATE NOCASE", (name,)).fetchone()
        return row[0] if row else None

    def _named_docs(self, query, max_docs=2):
        """Articles whose title appears inside the query ('capital of Australia' -> Australia).
        Longer names win; a single word counts only if written with a capital letter."""
        words = re.findall(r"[\w’'\-.]+", query)
        found, covered = [], set()
        for n in range(min(5, len(words)), 0, -1):
            for i in range(len(words) - n + 1):
                span = set(range(i, i + n))
                if span & covered:
                    continue
                phrase = " ".join(words[i:i + n]).strip(".")
                if n == 1 and (len(phrase) < 3 or phrase.lower() in STOP or not phrase[0].isupper()):
                    continue
                if n > 1 and (words[i].lower() in STOP or words[i + n - 1].lower() in STOP):
                    continue
                doc = self._doc_id(phrase)
                if doc and doc not in found:
                    found.append(doc)
                    covered |= span
                    if len(found) >= max_docs:
                        return found
        return found

    def search(self, query, k=5):
        """Returns [(score, chunk_id, title, section, text)], best first. Lower score is better (bm25)."""
        hits = [(-100.0 + i, *r) for i, r in enumerate(self._by_title(query, 2))]
        seen = {h[1] for h in hits}
        q_any = fts_query(query, "OR")
        for d, doc in enumerate(self._named_docs(query)):
            rows = self.db.execute(
                "SELECT bm25(chunks_fts, 8.0, 3.0, 1.0) AS s, c.id, c.title, c.section, c.text "
                "FROM chunks_fts JOIN chunks c ON c.id = chunks_fts.rowid "
                "WHERE chunks_fts MATCH ? AND c.doc_id = ? ORDER BY s LIMIT 2", (q_any, doc)).fetchall() if q_any else []
            rows = rows or self.db.execute("SELECT 0, id, title, section, text FROM chunks WHERE doc_id = ? "
                                           "ORDER BY id LIMIT 1", (doc,)).fetchall()
            for j, r in enumerate(rows):
                if r[1] not in seen:
                    hits.append((-50.0 + d * 2 + j, *r[1:]))
                    seen.add(r[1])
        for mode in ("AND", "OR"):  # all words first; if that finds too little, any word
            q = fts_query(query, mode)
            if not q:
                break
            rows = self.db.execute(
                "SELECT bm25(chunks_fts, 8.0, 3.0, 1.0) AS s, c.id, c.title, c.section, c.text "
                "FROM chunks_fts JOIN chunks c ON c.id = chunks_fts.rowid "
                "WHERE chunks_fts MATCH ? ORDER BY s LIMIT ?", (q, k * 2)).fetchall()
            for r in rows:
                if r[1] not in seen:
                    hits.append(r)
                    seen.add(r[1])
            if len(hits) >= k:
                break
        return hits[:k]

    def url_of(self, chunk_id):
        row = self.db.execute("SELECT d.url FROM chunks c JOIN docs d ON d.id = c.doc_id WHERE c.id = ?",
                              (chunk_id,)).fetchone()
        return row[0] if row else None

    def info(self):
        return {"id": self.id, "name": self.name, "description": self.meta.get("description", ""),
                "license": self.meta.get("license", ""), "source": self.meta.get("source", ""),
                "articles": self.meta.get("articles"), "chunks": self.meta.get("chunks"),
                "size_mb": round(os.path.getsize(os.path.join(self.folder, "pack.sqlite")) / 2**20)}


def slugify(name):
    s = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:40]
    return s or "pack"


class PackWriter:
    """Creates a pack or adds documents to an existing one.

    bulk=True (big imports such as a Wikipedia dump): the full-text index is built once at the end.
    bulk=False (a few files): each document is indexed as it is added.
    """

    def __init__(self, folder, meta=None, bulk=False):
        self.folder, self.bulk = folder, bulk
        os.makedirs(folder, exist_ok=True)
        self.path = os.path.join(folder, "pack.sqlite")
        self.meta_path = os.path.join(folder, "pack.json")
        new = not os.path.exists(self.path)
        self.final = None
        if bulk:  # always a fresh file that replaces the old one only when complete
            self.final, self.path, new = self.path, self.path + ".building", True
            if os.path.exists(self.path):
                os.remove(self.path)
        self.db = sqlite3.connect(self.path)
        if new:
            self.db.executescript(SCHEMA)
            if not bulk:
                self.db.executescript(INDEXES)
        if bulk:
            self.db.executescript("PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF;")
        self.meta = {}
        if os.path.exists(self.meta_path):
            with open(self.meta_path, encoding="utf-8") as f:
                self.meta = json.load(f)
        self.meta.update(meta or {})
        self.next_doc = (self.db.execute("SELECT MAX(id) FROM docs").fetchone()[0] or 0) + 1
        self.pending = 0

    def has_doc(self, title):
        return self.db.execute("SELECT 1 FROM docs WHERE title = ?", (title,)).fetchone() is not None

    def add(self, title, chunks, url=None):
        """chunks: [(section, text)]"""
        doc = self.next_doc
        self.next_doc += 1
        self.db.execute("INSERT INTO docs(id, title, url) VALUES (?, ?, ?)", (doc, title, url))
        for section, text in chunks:
            cur = self.db.execute("INSERT INTO chunks(doc_id, title, section, text) VALUES (?, ?, ?, ?)",
                                  (doc, title, section, text))
            if not self.bulk:
                self.db.execute("INSERT INTO chunks_fts(rowid, title, section, text) VALUES (?, ?, ?, ?)",
                                (cur.lastrowid, title, section, text))
        self.pending += 1
        if self.pending >= 2000:
            self.db.commit()
            self.pending = 0
        return doc

    def add_aliases(self, pairs):
        """pairs: [(alias, target_title)]"""
        titles = {t.lower(): i for i, t in self.db.execute("SELECT id, title FROM docs")}
        rows = [(a, titles[t.lower()]) for a, t in pairs if t.lower() in titles]
        self.db.executemany("INSERT INTO aliases(alias, doc_id) VALUES (?, ?)", rows)
        return len(rows)

    def close(self):
        if self.bulk:
            self.db.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild')")
            self.db.executescript(INDEXES)
        self.db.commit()
        docs = self.db.execute("SELECT COUNT(*) FROM docs").fetchone()[0]
        chunks = self.db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        if self.bulk:
            self.db.execute("VACUUM")
        self.db.close()
        if self.final:
            os.replace(self.path, self.final)
        self.meta.update(articles=docs, chunks=chunks, version=1)
        self.meta.setdefault("id", os.path.basename(self.folder.rstrip("/\\")))
        self.meta.setdefault("name", self.meta["id"])
        self.meta.setdefault("language", "en")
        with open(self.meta_path, "w", encoding="utf-8") as f:
            json.dump(self.meta, f, indent=1, ensure_ascii=False)
        return docs, chunks


class PackManager:
    """Finds packs in a folder and remembers which ones are switched on."""

    def __init__(self, root="packs", state_file=None):
        self.root = root
        self.state_file = state_file or os.path.join(root, "enabled.json")
        self.packs = {}
        self.enabled = set()
        self.reload()

    def reload(self):
        os.makedirs(self.root, exist_ok=True)
        found = {}
        for name in sorted(os.listdir(self.root)):
            if name.startswith(("_", ".")):
                continue
            folder = os.path.join(self.root, name)
            if os.path.isfile(os.path.join(folder, "pack.json")) and os.path.isfile(os.path.join(folder, "pack.sqlite")):
                found[name] = self.packs.get(name) or Pack(folder)
        self.packs = found
        if os.path.exists(self.state_file):
            with open(self.state_file) as f:
                self.enabled = set(json.load(f)) & set(found)
        else:
            self.enabled = set(found)

    def set_enabled(self, pack_id, on):
        if pack_id not in self.packs:
            raise KeyError(pack_id)
        (self.enabled.add if on else self.enabled.discard)(pack_id)
        with open(self.state_file, "w") as f:
            json.dump(sorted(self.enabled), f)

    def list(self):
        return [dict(p.info(), enabled=p.id in self.enabled) for p in self.packs.values()]

    def _save_enabled(self):
        with open(self.state_file, "w") as f:
            json.dump(sorted(self.enabled), f)

    def refresh(self, pack_id, enable=True):
        """Re-open a pack after it was created or changed on disk."""
        old = self.packs.pop(pack_id, None)
        if old:
            old.db.close()
        folder = os.path.join(self.root, pack_id)
        if os.path.isfile(os.path.join(folder, "pack.sqlite")):
            self.packs[pack_id] = Pack(folder)
            if enable:
                self.enabled.add(pack_id)
                self._save_enabled()

    def new_id(self, name):
        base = slugify(name)
        pid, n = base, 2
        while os.path.exists(os.path.join(self.root, pid)):
            pid, n = f"{base}-{n}", n + 1
        return pid

    def delete(self, pack_id):
        import shutil
        p = self.packs.pop(pack_id, None)
        if not p:
            raise KeyError(pack_id)
        p.db.close()
        self.enabled.discard(pack_id)
        self._save_enabled()
        shutil.rmtree(p.folder)

    def search(self, query, k=5):
        """Search every enabled pack and merge.

        bm25 scores from different packs can't be compared (a 2-document pack and Wikipedia
        weigh words very differently), so the merge uses a pack-independent score: how many of
        the question's words the passage contains, plus a bonus for title matches and in-pack rank.
        """
        t0 = time.time()
        terms = {stem(w) for w in re.findall(r"[\w]+", query.lower()) if w not in STOP and len(w) > 1}
        merged = []
        for pid in sorted(self.enabled):
            p = self.packs[pid]
            for rank, (score, cid, title, section, text) in enumerate(p.search(query, k)):
                words = {stem(w) for w in re.findall(r"[\w]+", f"{title} {section} {text}".lower())}
                cover = len(terms & words) / len(terms) if terms else 0.0
                bonus = 1.0 if score <= -100 else 0.5 if score <= -40 else 0.0
                merged.append({"score": cover + bonus - 0.03 * rank, "pack": pid, "pack_name": p.name, "chunk": cid,
                               "title": title, "section": section, "text": text, "url": p.url_of(cid)})
        merged.sort(key=lambda h: -h["score"])
        return merged[:k], (time.time() - t0) * 1000


def stem(w):
    """Crude English stemmer, enough to match boil/boiling/boiled and city/cities."""
    for suf in ("ings", "ing", "ies", "ied", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)]
    return w
