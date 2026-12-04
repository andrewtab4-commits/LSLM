"""Compare the base model and the fine-tuned one on held-out examples (articles never trained on).

    uv run --group train python scripts/export_lora.py runs/lora-v1   # -> runs/lora-v1.gguf
    uv run --group train python scripts/eval_lora.py --lora runs/lora-v1.gguf

Each example is replayed up to the point where the model must act; the same request is sent
with the adapter off (scale 0) and on (scale 1), so only the fine-tuning differs.
"""
import argparse
import json
import os
import re
import sys
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from app.agent import TOOLS  # noqa: E402
from app.llm import LlamaServer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--lora", default="runs/lora-v1.gguf")
ap.add_argument("--model", default="models/granite-4.2-3b-Q4_K_M.gguf")
ap.add_argument("--data", default="data/eval.jsonl")
ap.add_argument("--port", type=int, default=8092)
ap.add_argument("--n", type=int, default=0)
ap.add_argument("--show", type=int, default=2)
args = ap.parse_args()

ABSTAIN = re.compile(r"couldn.t find|could not find|no information|don.t mention|does not mention|nothing about|"
                     r"not (in|mentioned)|can.t (answer|tell)|cannot (answer|find|tell)|no (details|mention)", re.I)
META = re.compile(r"\b(passage|passages|the sources?|based on|according to the (?:pack|search|passage))\b", re.I)
NON_LATIN = re.compile(r"[Ѐ-ӿͰ-Ͽ֐-ۿ一-鿿]")


def norm(s):
    return re.sub(r"[\s.,]+", " ", s.lower()).strip()


def ask(srv, msgs, scale):
    clean = [{k: v for k, v in m.items() if k != "train"} for m in msgs]
    body = {"messages": clean, "tools": TOOLS, "max_tokens": 300, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}, "lora": [{"id": 0, "scale": scale}]}
    req = urllib.request.Request(srv.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    m = json.load(urllib.request.urlopen(req, timeout=300))["choices"][0]["message"]
    return (m.get("content") or "").strip(), m.get("tool_calls") or []


def score(ex, target, content, calls):
    """-> dict of checks (True = good)."""
    kind, expect = ex["kind"], ex.get("expect")
    if target.get("tool_calls"):  # the model was supposed to search again
        return {"ok": bool(calls) or (kind == "abstain" and bool(ABSTAIN.search(content)))}
    cited = bool(re.search(r"\[\d+\]", content))
    checks = {"english": not NON_LATIN.search(content), "no_meta": not META.search(content)}
    if kind == "abstain":
        checks["ok"] = bool(ABSTAIN.search(content)) and not cited
    elif kind in ("smalltalk",):
        checks["ok"] = not calls and not cited
    elif kind == "task":
        checks["ok"] = (expect is None or norm(expect) in norm(content)) and not cited
    elif kind == "overview":
        checks["ok"] = cited and not ABSTAIN.search(content) and not calls
    else:  # fact, counterfact, foreign, followup, second_search answer
        checks["ok"] = bool(expect) and norm(expect) in norm(content) and not calls
        checks["cited"] = cited
    return checks


rows = [json.loads(line) for line in open(args.data, encoding="utf-8")]
rows = rows[: args.n] if args.n else rows
srv = LlamaServer(args.model, port=args.port, ctx=8192, lora=args.lora, extra=["--lora-init-without-apply"])
srv.start(log_path="eval-server.log")
results = {}
try:
    for i, ex in enumerate(rows):
        msgs = ex["messages"]
        k = next(j for j, m in enumerate(msgs) if m["role"] == "assistant" and m.get("train"))
        for name, scale in (("base", 0.0), ("tuned", 1.0)):
            content, calls = ask(srv, msgs[:k], scale)
            s = score(ex, msgs[k], content, calls)
            r = results.setdefault(name, {}).setdefault(ex["kind"], {"n": 0, "fails": []})
            r["n"] += 1
            for c, v in s.items():
                r[c] = r.get(c, 0) + v
            if not s["ok"]:
                r["fails"].append((ex["question"], ex.get("expect"), content[:200], bool(calls)))
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(rows)}", flush=True)
finally:
    srv.stop()

kinds = sorted({k for r in results.values() for k in r})
print(f"\n{'kind':14s} {'n':>4s} {'base ok':>8s} {'tuned ok':>9s}   {'base cited':>10s} {'tuned cited':>11s}   "
      f"{'base no-meta':>12s} {'tuned no-meta':>13s}")
tot = {"base": [0, 0], "tuned": [0, 0]}
for kd in kinds:
    b, t = results["base"][kd], results["tuned"][kd]
    pct = lambda r, c: f"{100 * r.get(c, 0) / r['n']:.0f}%" if c in r else "-"  # noqa: E731
    print(f"{kd:14s} {b['n']:4d} {pct(b, 'ok'):>8s} {pct(t, 'ok'):>9s}   {pct(b, 'cited'):>10s} {pct(t, 'cited'):>11s}   "
          f"{pct(b, 'no_meta'):>12s} {pct(t, 'no_meta'):>13s}")
    for name, r in (("base", b), ("tuned", t)):
        tot[name][0] += r["ok"]
        tot[name][1] += r["n"]
print(f"{'ALL':14s} {tot['base'][1]:4d} {100 * tot['base'][0] / tot['base'][1]:7.0f}% {100 * tot['tuned'][0] / tot['tuned'][1]:8.0f}%")
for kd in kinds:
    for q, e, c, called in results["tuned"][kd]["fails"][: args.show]:
        print(f"  tuned ✗ [{kd}] {q} | expected {e!r} | got {c!r}{' +search' if called else ''}")
json.dump(results, open(os.path.splitext(args.lora)[0] + "-eval.json", "w"), indent=1, ensure_ascii=False)
