"""Web search through Tavily (https://tavily.com): text results made for language models, no images or ads.

Off until the user saves a Tavily API key in the app (it is stored only in settings.json on this
computer, or read from the TAVILY_API_KEY environment variable). Every search costs one Tavily credit.
Results come back in the same shape as knowledge-pack passages, so the model reads both the same way.
"""
import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

API = "https://api.tavily.com/search"


class Settings:
    """User settings the page can change (settings.json, next to config.json). Never served back in full."""

    def __init__(self, path):
        self.path, self.lock = path, threading.Lock()
        self.data = {}
        if os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as f:
                    self.data = json.load(f)
            except (OSError, ValueError):
                self.data = {}

    def get(self, key, default=None):
        return self.data.get(key, default)

    def update(self, **kv):
        with self.lock:
            for k, v in kv.items():
                if v is None:
                    self.data.pop(k, None)
                else:
                    self.data[k] = v
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.data, f, indent=2)
            os.replace(tmp, self.path)
            try:
                os.chmod(self.path, 0o600)  # the key is a secret: only this user may read the file
            except OSError:
                pass


class WebSearch:
    def __init__(self, settings, cache_dir=None, max_chars=1200):
        self.settings, self.cache_dir, self.max_chars = settings, cache_dir, max_chars

    @property
    def key(self):
        return self.settings.get("tavily_key") or os.environ.get("TAVILY_API_KEY") or ""

    @property
    def enabled(self):
        return bool(self.key) and self.settings.get("web_enabled", True)

    def status(self):
        return {"has_key": bool(self.key), "enabled": self.enabled,
                "from_env": bool(os.environ.get("TAVILY_API_KEY")) and not self.settings.get("tavily_key")}

    def search(self, query, k=5):
        """Returns (hits, ms): hits shaped like PackManager.search results, best first."""
        t0 = time.time()
        if not query.strip():
            return [], 0.0
        results = self._cached(query, k)
        if results is None:
            body = {"query": query[:400], "max_results": k, "search_depth": "basic", "topic": "general",
                    "include_answer": False, "include_images": False, "include_raw_content": False}
            req = urllib.request.Request(API, data=json.dumps(body).encode(), headers={
                "Content-Type": "application/json", "Authorization": f"Bearer {self.key}"})
            try:
                with urllib.request.urlopen(req, timeout=20) as r:
                    results = json.load(r).get("results") or []
            except urllib.error.HTTPError as e:
                msg = {401: "the Tavily key was rejected", 429: "Tavily rate limit reached",
                       432: "the Tavily plan's credits are used up", 433: "the Tavily plan's limit is reached"}
                raise RuntimeError(f"Web search failed: {msg.get(e.code, f'HTTP {e.code}')}") from None
            except (urllib.error.URLError, OSError) as e:
                raise RuntimeError(f"Web search failed: no connection ({getattr(e, 'reason', e)})") from None
            self._store(query, k, results)
        hits = []
        for r in results[:k]:
            text = re.sub(r"\s+", " ", r.get("content") or "").strip()
            if not text:
                continue
            if len(text) > self.max_chars:
                text = text[:self.max_chars].rsplit(" ", 1)[0] + " …"
            url = r.get("url") or ""
            host = urllib.parse.urlparse(url).netloc.removeprefix("www.")
            hits.append({"title": (r.get("title") or host or "Web page").strip(), "section": "Introduction",
                         "text": text, "url": url, "pack": "web", "pack_name": f"web: {host}" if host else "web"})
        return hits, (time.time() - t0) * 1000

    # a file cache: used by the evaluation (same results for every model, each query paid once)
    def _cache_file(self, query, k):
        h = hashlib.sha1(f"{k}|{query.strip().lower()}".encode()).hexdigest()[:20]
        return os.path.join(self.cache_dir, h + ".json")

    def _cached(self, query, k):
        if not self.cache_dir:
            return None
        p = self._cache_file(query, k)
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                return json.load(f)["results"]
        return None

    def _store(self, query, k, results):
        if self.cache_dir:
            os.makedirs(self.cache_dir, exist_ok=True)
            with open(self._cache_file(query, k), "w", encoding="utf-8") as f:
                json.dump({"query": query, "k": k, "results": results}, f)
