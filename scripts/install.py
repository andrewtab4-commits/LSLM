"""Set up LSLM after `git clone`: llama.cpp, the model, the adapter, a knowledge pack and the desktop icon.

Normally started by install.sh (macOS, Linux) or install.bat / install.ps1 (Windows):

    uv run python scripts/install.py            # asks before every download
    uv run python scripts/install.py --yes      # no questions
    uv run python scripts/install.py --cpu      # llama.cpp without GPU (if the GPU build does not start)

Safe to run again: whatever is already there and complete is skipped. What to fetch is listed in install.json.
"""
import argparse
import ctypes.util
import datetime
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
UA = {"User-Agent": "lslm-installer"}
YES = False


def say(msg=""):
    print(msg, flush=True)


def ask(question, default=True):
    if YES:
        return True
    hint = "[Y/n]" if default else "[y/N]"
    try:
        a = input(f"{question} {hint} ").strip().lower()
    except EOFError:
        return default
    return default if not a else a.startswith("y") or a.startswith("д")


def mb(n):
    return f"{n / 2**20:,.0f} MB" if n < 2**30 else f"{n / 2**30:.1f} GB"


def get_json(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return json.load(r)


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def download(url, dest, size=None, sha256=None):
    """Download with resume (dest.part), a progress line and an optional SHA-256 check."""
    if os.path.exists(dest) and (size is None or os.path.getsize(dest) == size):
        if not sha256 or sha256_of(dest) == sha256:
            say(f"  already here: {os.path.relpath(dest, ROOT)}")
            return dest
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    part = dest + ".part"
    for attempt in range(5):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        headers = dict(UA, **({"Range": f"bytes={have}-"} if have else {}))
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
                if have and r.status != 206:  # server ignored the range: start over
                    have = 0
                total = size or (have + int(r.headers.get("Content-Length") or 0)) or None
                t0, done, last = time.time(), have, 0
                with open(part, "ab" if have else "wb") as f:
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
                        done += len(chunk)
                        if time.time() - last > 1:
                            last = time.time()
                            speed = (done - have) / max(last - t0, 1e-6)
                            pct = f"{done / total:6.1%}" if total else ""
                            print(f"\r  {pct} {mb(done)}{' of ' + mb(total) if total else ''}  "
                                  f"{speed / 2**20:.1f} MB/s   ", end="", flush=True)
            print()
            break
        except (urllib.error.URLError, OSError) as e:
            print()
            if attempt == 4:
                raise SystemExit(f"download failed: {url}\n  {e}\nRun the installer again to resume.")
            say(f"  connection problem ({e}), retrying...")
            time.sleep(3 * (attempt + 1))
    if size and os.path.getsize(part) != size:
        raise SystemExit(f"download incomplete: {dest}. Run the installer again to resume.")
    if sha256:
        say("  checking the file...")
        if sha256_of(part) != sha256:
            os.remove(part)
            raise SystemExit(f"the downloaded file is damaged (checksum mismatch): {dest}. Run the installer again.")
    os.replace(part, dest)
    return dest


# ------------------------------------------------------------------------------------------- llama.cpp
def llama_asset_name(tag, cpu):
    system, machine = platform.system(), platform.machine().lower()
    arm = machine in ("arm64", "aarch64")
    if system == "Darwin":
        return f"llama-{tag}-bin-macos-{'arm64' if arm else 'x64'}.tar.gz"  # Metal GPU is built in
    if system == "Windows":
        return f"llama-{tag}-bin-win-{'cpu' if cpu else 'vulkan'}-{'arm64' if arm else 'x64'}.zip"
    if system == "Linux":
        gpu = not cpu and ctypes.util.find_library("vulkan")
        return f"llama-{tag}-bin-ubuntu-{'vulkan-' if gpu else ''}{'arm64' if arm else 'x64'}.tar.gz"
    raise SystemExit(f"unsupported system: {system}")


def safe_extract(archive, into):
    if archive.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            for n in z.namelist():
                target = os.path.realpath(os.path.join(into, n))
                if not target.startswith(os.path.realpath(into) + os.sep):
                    raise SystemExit(f"unsafe path in archive: {n}")
            z.extractall(into)
    else:
        with tarfile.open(archive) as t:
            t.extractall(into, filter="data")  # refuses absolute paths, '..' and odd links


def install_llama(cfg, cpu):
    from app.llm import find_llama_server
    tag = cfg["tag"]
    dest = os.path.join(ROOT, "tools", "llama.cpp", "bin", f"llama-{tag}")
    exe = "llama-server.exe" if platform.system() == "Windows" else "llama-server"
    if os.path.isfile(os.path.join(dest, exe)) and not cpu:
        say(f"llama.cpp {tag}: already installed")
        return os.path.join(dest, exe)
    name = llama_asset_name(tag, cpu)
    release = get_json(f"https://api.github.com/repos/{cfg['repo']}/releases/tags/{tag}")
    asset = next((a for a in release["assets"] if a["name"] == name), None)
    if not asset:
        raise SystemExit(f"llama.cpp {tag} has no build named {name} for this computer")
    say(f"llama.cpp {tag} (runs the model): {name}, {mb(asset['size'])}, from github.com/{cfg['repo']}")
    if not ask("  Download it?"):
        return find_llama_server()
    digest = (asset.get("digest") or "").removeprefix("sha256:") or None
    with tempfile.TemporaryDirectory() as tmp:
        archive = download(asset["browser_download_url"], os.path.join(tmp, name), asset["size"], digest)
        unpacked = os.path.join(tmp, "x")
        safe_extract(archive, unpacked)
        found = [os.path.join(d, exe) for d, _, files in os.walk(unpacked) if exe in files]
        if not found:
            raise SystemExit(f"{exe} not found inside {name}")
        if os.path.exists(dest):
            shutil.rmtree(dest)
        shutil.copytree(os.path.dirname(found[0]), dest, symlinks=True)
    server = os.path.join(dest, exe)
    if platform.system() != "Windows":
        os.chmod(server, 0o755)
    out = subprocess.run([server, "--version"], capture_output=True, text=True, timeout=60)
    version = (out.stdout + out.stderr).strip().splitlines()
    if out.returncode != 0:
        raise SystemExit(f"llama-server does not start on this computer:\n{out.stderr[-800:]}\n"
                         "Try again with --cpu.")
    say(f"  works: {next((v for v in version if 'version' in v), version[-1] if version else 'ok')}")
    return server


# ------------------------------------------------------------------------------------------- model
def install_model(cfg):
    dest = os.path.join(ROOT, "models", cfg["file"])
    info = get_json(f"https://huggingface.co/api/models/{cfg['repo']}?blobs=true")
    sib = next((s for s in info["siblings"] if s["rfilename"] == cfg["file"]), None)
    if not sib:
        raise SystemExit(f"{cfg['file']} not found in huggingface.co/{cfg['repo']}")
    size, sha = sib.get("size") or sib.get("lfs", {}).get("size"), sib.get("lfs", {}).get("sha256")
    if os.path.exists(dest) and os.path.getsize(dest) == size:
        say(f"model: already here ({cfg['file']})")
        return dest
    say(f"model: {cfg['file']}, {mb(size)}, from huggingface.co/{cfg['repo']} ({cfg['license']})")
    if not ask("  Download it?"):
        return None
    url = f"https://huggingface.co/{cfg['repo']}/resolve/{info['sha']}/{cfg['file']}"
    return download(url, dest, size, sha)


# ------------------------------------------------------------------------------------------- adapter
def install_adapter(cfg):
    if not cfg.get("url") or not cfg.get("file"):
        return None  # no adapter for this model
    dest = os.path.join(ROOT, cfg["file"])
    if os.path.exists(dest):
        say(f"LSLM adapter: already here ({cfg['file']})")
        return dest
    if not cfg.get("url"):
        say("LSLM adapter: not published yet, skipping (the base model works, but follows the rules less well)")
        return None
    say(f"LSLM adapter (teaches the model to answer from packs): from {cfg['url']}")
    if not ask("  Download it?"):
        return None
    return download(cfg["url"], dest, sha256=cfg.get("sha256"))


# ------------------------------------------------------------------------------------------- pack
def install_pack(cfg):
    from app.packs import PackManager
    packs_dir = os.path.join(ROOT, "packs")
    os.makedirs(packs_dir, exist_ok=True)
    pm = PackManager(packs_dir)
    if any(p["id"] == cfg["id"] for p in pm.list()):
        say(f"knowledge pack: {cfg['name']} already here")
        return
    if cfg.get("url"):
        say(f"knowledge pack: {cfg['name']} ({cfg['license']}), from {cfg['url']}")
        if not ask("  Download it?"):
            return
        from app.ingest import install_pack_zip
        with tempfile.TemporaryDirectory() as tmp:
            z = download(cfg["url"], os.path.join(tmp, "pack.zip"), sha256=cfg.get("sha256"))
            pid = install_pack_zip(z, packs_dir, lambda name: cfg["id"])
    else:
        req = urllib.request.Request(cfg["wiki_dump"], headers=UA, method="HEAD")
        with urllib.request.urlopen(req, timeout=60) as r:
            size = int(r.headers.get("Content-Length") or 0)
        say(f"knowledge pack: {cfg['name']} ({cfg['license']}). It is built here from the Wikipedia dump:\n"
            f"  {cfg['wiki_dump']}\n  download {mb(size)}, then a few minutes of building; "
            "the dump is deleted afterwards")
        if not ask("  Build it?"):
            say("  skipped: you can still add your own files on the page")
            return
        from app.wikidump import build_from_dump
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            dump = download(cfg["wiki_dump"], os.path.join(tmp, os.path.basename(cfg["wiki_dump"])), size or None)
            t0 = time.time()
            meta = {"id": cfg["id"], "name": cfg["name"], "created": datetime.date.today().isoformat(),
                    "description": f"{cfg['name']}, dump of {datetime.date.today().isoformat()}"}
            folder = os.path.join(packs_dir, cfg["id"])
            try:
                docs, chunks = build_from_dump(dump, folder, meta,
                                               progress=lambda f, m: print(f"\r  {f:4.0%} {m:60.60}", end="",
                                                                           flush=True))
            except BaseException:
                shutil.rmtree(folder, ignore_errors=True)  # no half-built pack left behind
                raise
            print()
            say(f"  built: {docs:,} articles in {(time.time() - t0) / 60:.0f} min")
        pid = cfg["id"]
    pm = PackManager(packs_dir)
    pm.set_enabled(pid, True)


# ------------------------------------------------------------------------------------------- config
def write_config(model_cfg, adapter_path):
    path = os.path.join(ROOT, "config.json")
    cfg = {}
    if os.path.exists(path):
        cfg = json.load(open(path, encoding="utf-8"))
    else:
        cfg = json.load(open(os.path.join(ROOT, "config.example.json"), encoding="utf-8"))
        cfg["model"] = f"models/{model_cfg['file']}"
    if adapter_path and not cfg.get("lora"):
        cfg["lora"] = os.path.relpath(adapter_path, ROOT).replace(os.sep, "/")
        cfg["model_name"] = model_cfg["name"]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")


def main():
    global YES
    ap = argparse.ArgumentParser()
    ap.add_argument("--yes", action="store_true", help="answer yes to every question")
    ap.add_argument("--cpu", action="store_true", help="install the CPU-only llama.cpp build")
    ap.add_argument("--no-shortcut", action="store_true", help="do not put an icon on the desktop")
    args = ap.parse_args()
    YES = args.yes
    manifest = json.load(open(os.path.join(ROOT, "install.json"), encoding="utf-8"))
    say(f"Installing LSLM in {ROOT}\n")
    install_llama(manifest["llama_cpp"], args.cpu)
    say()
    model = install_model(manifest["model"])
    say()
    adapter = install_adapter(manifest["adapter"])
    say()
    install_pack(manifest["pack"])
    say()
    write_config(manifest["model"], adapter)
    if not model:
        say("Not finished: the model is missing. Run the installer again when you are ready to download it.")
        return
    if not args.no_shortcut and ask("Put an LSLM icon on the desktop?"):
        from scripts.install_shortcut import main as shortcut_main
        sys.argv = [sys.argv[0]]
        shortcut_main()
    say("\nDone. Start LSLM with the desktop icon (or: uv run python run.py).")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        say("\nStopped. Run the installer again to continue where it left off.")
        sys.exit(1)
