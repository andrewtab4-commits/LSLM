"""Runs the language model: starts llama.cpp's llama-server and talks to its OpenAI-style API.

Works the same on macOS, Windows and Linux: only the llama-server binary differs
(tools/llama.cpp/bin/... or anything on PATH), the model is one GGUF file.
"""
import glob
import json
import os
import platform
import shutil
import subprocess
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def find_llama_server(configured=None):
    exe = "llama-server.exe" if platform.system() == "Windows" else "llama-server"
    if configured and os.path.isfile(configured):
        return configured
    found = sorted(glob.glob(os.path.join(ROOT, "tools", "llama.cpp", "bin", "**", exe), recursive=True))
    if found:
        return found[-1]
    return shutil.which(exe)


class LlamaServer:
    def __init__(self, model, port=8091, ctx=8192, binary=None, lora=None, gpu_layers=999, extra=()):
        self.model, self.port, self.ctx, self.lora = model, port, ctx, lora
        self.binary = find_llama_server(binary)
        self.gpu_layers, self.extra = gpu_layers, list(extra)
        self.proc = None
        self.url = f"http://127.0.0.1:{port}"

    def start(self, log_path=None, timeout=180):
        if self.alive():
            return  # someone already runs it (e.g. started by hand)
        if not self.binary:
            raise RuntimeError("llama-server not found: run the installer or put llama-server on PATH")
        if not os.path.isfile(self.model):
            raise RuntimeError(f"model file not found: {self.model}")
        cmd = [self.binary, "-m", self.model, "--host", "127.0.0.1", "--port", str(self.port),
               "-c", str(self.ctx), "-ngl", str(self.gpu_layers), "--jinja", "--no-webui"] + self.extra
        if self.lora:
            cmd += ["--lora", self.lora]
        log = open(log_path or os.path.join(ROOT, "llama-server.log"), "w")
        flags = subprocess.CREATE_NO_WINDOW if platform.system() == "Windows" else 0
        self.proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited, see {log.name}")
            if self.alive():
                return
            time.sleep(0.5)
        raise RuntimeError("llama-server did not start in time")

    def alive(self):
        try:
            with urllib.request.urlopen(self.url + "/health", timeout=2) as r:
                return r.status == 200
        except (urllib.error.URLError, OSError):
            return False

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    @staticmethod
    def _shorten(messages, keep=700):
        """The same messages with long tool results cut: a retry for when the context window is too small."""
        out = []
        for m in messages:
            m = dict(m)
            c = m.get("content")
            if m.get("role") == "tool" and isinstance(c, str) and len(c) > keep:
                m["content"] = c[:keep] + "\n[...cut to fit the model's context window]"
            out.append(m)
        return out if len(out) <= 6 else out[:1] + out[-5:]

    def chat_stream(self, messages, tools=None, tool_choice=None, max_tokens=1024, temperature=0.2):
        """Yields ('text', str) pieces and finally ('done', {'content', 'tool_calls', 'timings'})."""
        body = {"messages": messages, "stream": True, "max_tokens": max_tokens, "temperature": temperature,
                "chat_template_kwargs": {"enable_thinking": False}, "timings_per_token": False}
        if tools:
            body["tools"] = tools
            if tool_choice:
                body["tool_choice"] = tool_choice
        req = urllib.request.Request(self.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            r = urllib.request.urlopen(req, timeout=600)
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:400]
            if e.code != 400 or "context" not in detail.lower():
                raise RuntimeError(f"The model refused the request (HTTP {e.code}): {detail}") from None
            # The question plus the found passages do not fit the model's window. Try once more with
            # shorter passages instead of failing: a 250M model has a small window, and this is common.
            body["messages"] = self._shorten(messages)
            req = urllib.request.Request(self.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            try:
                r = urllib.request.urlopen(req, timeout=600)
            except urllib.error.HTTPError as e2:
                raise RuntimeError(
                    f"The question and the passages found are longer than the model's {self.ctx}-token window. "
                    "Ask something shorter, or switch to the beta model (config.beta.json).") from None
        content, calls, timings = [], {}, None
        with r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                ev = json.loads(data)
                timings = ev.get("timings") or timings
                for ch in ev.get("choices", []):
                    d = ch.get("delta") or {}
                    if d.get("content"):
                        content.append(d["content"])
                        yield "text", d["content"]
                    for tc in d.get("tool_calls") or []:
                        c = calls.setdefault(tc.get("index", 0), {"id": "", "name": "", "arguments": ""})
                        c["id"] = tc.get("id") or c["id"]
                        fn = tc.get("function") or {}
                        c["name"] += fn.get("name") or ""
                        c["arguments"] += fn.get("arguments") or ""
        yield "done", {"content": "".join(content), "tool_calls": [calls[i] for i in sorted(calls)],
                       "timings": timings}
