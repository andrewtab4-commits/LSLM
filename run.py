"""Start the assistant: the model (llama-server), the knowledge packs and the web page.

    python run.py                 # opens http://127.0.0.1:8765 in your browser
    python run.py --no-browser

If LSLM is already running, it just opens the page again. The page's Quit button stops it.

Settings are read from config.json (see config.example.json); every key is optional.
"""
import argparse
import signal
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from app.agent import Agent  # noqa: E402
from app.ingest import Jobs  # noqa: E402
from app.llm import LlamaServer  # noqa: E402
from app.packs import PackManager  # noqa: E402
from app.server import serve  # noqa: E402
from app.websearch import Settings, WebSearch  # noqa: E402

DEFAULTS = {
    "model": "models/granite-4.2-3b-Q4_K_M.gguf",
    "model_name": "Granite 4.2 3B (stand-in)",
    "lora": None,
    "llama_server": None,
    "llm_port": 8091,
    "app_port": 8765,
    "context": 8192,
    "gpu_layers": 999,
    "packs_dir": "packs",
    "max_searches": 3,
    "passages_per_search": 5,
    "web_mode": "merged",        # merged: web results come with search_knowledge; separate: a web_search tool
    "web_results": 3,            # web results added to each search (merged mode, when packs are on too)
    "system_prompt_file": None,  # a text file that replaces the built-in system prompt (see app/agent.py)
    "settings": "settings.json", # what the page changes (web search on/off, the Tavily key); stays on this computer
    "llama_args": [],            # extra llama-server options, e.g. ["--override-kv", "llama.context_length=int:3072"]
}


def load_config(path):
    cfg = dict(DEFAULTS)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            cfg.update(json.load(f))
    for k in ("model", "lora", "packs_dir", "llama_server", "system_prompt_file", "settings"):
        if cfg[k] and not os.path.isabs(cfg[k]):
            cfg[k] = os.path.join(ROOT, cfg[k])
    return cfg


def probe(url):
    """'lslm' if LSLM already answers on this port, 'other' if something else does, None if it is free."""
    try:
        with urllib.request.urlopen(url + "/api/status", timeout=3) as r:
            return "lslm" if json.load(r).get("app") == "LSLM" else "other"
    except urllib.error.HTTPError:
        return "other"
    except (urllib.error.URLError, OSError, ValueError):
        return None


def wait_ready(url, timeout=300):
    """Wait for an LSLM that is still starting (e.g. the icon was clicked twice)."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url + "/api/status", timeout=3) as r:
                if json.load(r).get("model_ready"):
                    return True
        except (urllib.error.URLError, OSError, ValueError):
            pass
        time.sleep(1)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "config.json"))
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    url = f"http://127.0.0.1:{cfg['app_port']}"

    running = probe(url)
    if running == "lslm":  # already open: just show it again
        print(f"LSLM is already running: {url}", flush=True)
        wait_ready(url)
        if not args.no_browser:
            webbrowser.open(url)
        return
    if running == "other":
        sys.exit(f"Port {cfg['app_port']} is used by another program. Change app_port in config.json.")

    packs = PackManager(cfg["packs_dir"])
    print(f"knowledge packs: {', '.join(p['name'] for p in packs.list()) or 'none (see scripts/)'}")
    llm = LlamaServer(cfg["model"], port=cfg["llm_port"], ctx=cfg["context"], binary=cfg["llama_server"],
                      lora=cfg["lora"], gpu_layers=cfg["gpu_layers"], extra=cfg["llama_args"])
    web = WebSearch(Settings(cfg["settings"]))
    template = None
    if cfg["system_prompt_file"]:
        with open(cfg["system_prompt_file"], encoding="utf-8") as f:
            template = f.read()
    agent = Agent(llm, packs, max_searches=cfg["max_searches"], k=cfg["passages_per_search"], web=web,
                  web_k=cfg["web_results"], web_mode=cfg["web_mode"], system_template=template)
    # take the port first, so a second click finds this copy instead of starting another
    httpd = serve(agent, packs, llm, cfg["model_name"], Jobs(packs), cfg["app_port"], web=web)
    page = threading.Thread(target=httpd.serve_forever, daemon=True)
    page.start()
    stop = lambda *a: (_ for _ in ()).throw(KeyboardInterrupt())  # noqa: E731
    signal.signal(signal.SIGTERM, stop)
    if hasattr(signal, "SIGBREAK"):  # Windows: closing the console window arrives as SIGBREAK
        signal.signal(signal.SIGBREAK, stop)
    try:
        print("starting the model...", flush=True)
        llm.start()
        print(f"ready: {url}  (Ctrl+C or the Quit button in the page stops it)", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        while page.is_alive():  # until Quit is pressed in the page
            page.join(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        if page.is_alive():
            httpd.shutdown()
        httpd.server_close()
        llm.stop()
        print("stopped", flush=True)


if __name__ == "__main__":
    main()
