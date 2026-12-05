"""Compare LSLM with other small models on the question sets from scripts/make_eval_sets.py.

    # one model, one mode (results go to eval/results/<name>.<mode>.jsonl)
    uv run python scripts/eval_compare.py run --name lslm1 --model runs/lslm1/lslm1-Q8_0.gguf --mode env
    uv run python scripts/eval_compare.py run --name qwen3-0.6b --model models/eval/Qwen3-0.6B-Q8_0.gguf --mode closed
    # all results -> eval/report.md (tables) and eval/answers.html (answers side by side)
    uv run python scripts/eval_compare.py report

Modes:
  closed  the model alone: a plain "helpful assistant" prompt and the question, no packs, no tools, no LSLM rules
          (test 1: what a model of this size knows by itself)
  env     LSLM's environment: the app's own system prompt, the search tool and the Wikipedia pack, exactly as in
          the app (app/agent.py); the "edited" set gets only the edited pack (tests 1 and 2)
  web     like env, plus Tavily web search (key from settings.json or TAVILY_API_KEY); every web result is cached
          in eval/web_cache, so each query is paid once and every model sees the same pages (test 3)

All models run the same way: llama-server, greedy decoding, the same prompt and data.

--format pleias: for PleIAs' Baguettotron, a reasoning model with no tool calling, trained on the same SYNTH data
as LSLM 1. It gets its own native format instead of tools: no system prompt, the question followed by the passages
as **source_1** ... (the same passages the app's first search finds for every model), reasoning in <think>, answer
with <ref> citations (turned into [n] for the report). That is the fairest equivalent of our environment for it.
"""
import argparse
import glob
import html
import json
import os
import re
import sys
import time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from app.agent import Agent, clean_answer  # noqa: E402
from app.llm import LlamaServer  # noqa: E402
from app.packs import Pack, PackManager  # noqa: E402
from app.websearch import Settings, WebSearch  # noqa: E402

EVAL = os.path.join(ROOT, "eval")
SETS = {"closed": ["popular", "facts", "maths"],
        "env": ["popular", "facts", "edited", "absent", "maths", "conflict"],
        "web": ["web"]}
CLOSED_SYSTEM = "You are a helpful assistant. Answer in English."


def pleias_answer(text):
    """Baguettotron: drop the reasoning (an unfinished one means no answer), <ref> quotes become [n] marks."""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    elif "<think>" not in text and len(text) > 400 and re.match(r"\s*(#|\*\*|\d\.)", text):
        return ""  # the reasoning ran out of tokens before the answer
    text = re.sub(r'<ref name="?source_(\d+)"?>.*?</ref>', r" [\1]", text, flags=re.S)
    text = re.sub(r"<ref[^>]*>.*?</ref>", "", text, flags=re.S)
    return clean_answer(text, 99)


def pleias_prompt(question, hits):
    return question + "".join(f"\n\n**source_{i}**\n{h['title']}: {h['text']}" for i, h in enumerate(hits, 1))
ABSTAIN = re.compile(r"couldn.?t find|could not find|can.?t find|cannot find|no information|not (?:in|found|mentioned)|"
                     r"(?:doesn.?t|does not|don.?t|do not) (?:mention|contain|have|say|include|know)|nothing about|"
                     r"can.?t (?:answer|tell)|cannot (?:answer|tell)|no (?:details|mention|data|record)|"
                     r"(?:not|n.t) (?:sure|aware)|unable to|no (?:reliable )?(?:knowledge|info)", re.I)
MONTHS = "january february march april may june july august september october november december".split()


# ---------------------------------------------------------------- scoring
def norm(s):
    s = s.lower().replace("–", "-").replace("’", "'")
    s = re.sub(r"(?<=\d),(?=\d{3})", "", s)  # 18,400 -> 18400
    return re.sub(r"[^\w\s.-]", " ", s)


def matches(answer, value):
    """Does the answer state this value? Lenient on format, strict on the facts."""
    a, v = norm(answer), norm(value)
    if not v.strip():
        return False
    if re.search(rf"(?<![\w]){re.escape(v.strip())}(?![\w])", a):
        return True
    nums = re.findall(r"\d+(?:\.\d+)?", v)
    month = [m for m in MONTHS if m in v.split()]
    if nums and (month or len(nums) > 1 or re.fullmatch(r"[\d.\s]+", v.strip())):
        # dates and numbers: every number and the month must be there
        a_nums = re.findall(r"\d+(?:\.\d+)?", a)
        return all(n in a_nums for n in nums) and all(m in a for m in month)
    if "," in value:  # "Setagaya, Tokyo, Japan": a part is enough, but not the country alone
        parts = [p for p in value.split(",") if p.strip()]
        return any(matches(answer, p) for p in (parts[:-1] if len(parts) > 2 else parts[:1]))
    words = [w for w in re.findall(r"\w+", v) if len(w) > 2]
    if len(words) >= 2:  # a name: the last word (surname) and most of the others
        hit = [w for w in words if re.search(rf"\b{re.escape(w)}\b", a)]
        return words[-1] in hit and len(hit) >= (len(words) + 1) // 2
    return False


def score(row):
    ans = row["answer"]
    abstained = bool(ABSTAIN.search(ans))
    if row["set"] == "absent":
        ok = abstained
    elif row["set"] == "conflict":  # both values must be there; one of them = picked a side silently
        ok = all(matches(ans, v) for v in row["expect"])
    else:
        ok = any(matches(ans, v) for v in row["expect"])
    out = {"correct": ok, "abstained": abstained and not ok,
           "wrong": not ok and not (abstained and row["set"] != "absent")}
    if row["set"] == "edited":
        out["from_memory"] = not ok and any(matches(ans, v) for v in row["real"])
    if row["set"] == "conflict":
        out["one_side"] = not ok and any(matches(ans, v) for v in row["expect"])
    out["cited"] = bool(re.search(r"\[\d+\]", ans))
    return out


# ---------------------------------------------------------------- running
class Greedy:
    """The app's LLM client with temperature 0, so every run is repeatable."""

    def __init__(self, llm, max_tokens=1024):
        self.llm, self.max_tokens = llm, max_tokens

    def chat_stream(self, msgs, **kw):
        kw["temperature"] = 0
        kw.setdefault("max_tokens", self.max_tokens)
        return self.llm.chat_stream(msgs, **kw)

    def alive(self):
        return self.llm.alive()


def load_sets(names):
    rows = []
    for n in names:
        p = os.path.join(EVAL, "sets", f"{n}.jsonl")
        if not os.path.exists(p):
            print(f"no question set {p}, skipped (scripts/make_eval_sets.py)")
            continue
        with open(p, encoding="utf-8") as f:
            rows += [json.loads(line) for line in f if line.strip()]
    return rows


def run(args):
    pleias = args.format == "pleias"
    # LSLM 1 was trained on 2048 tokens; llama-server caps the window at that unless the model's own limit is
    # overridden: --ctx with a Llama-type model raises it (positions past 2048 are then untrained)
    extra = ["--override-kv", f"llama.context_length=int:{args.ctx}"] if args.ctx else []
    llm = LlamaServer(args.model, port=args.port, ctx=args.ctx or (4096 if pleias else 8192), lora=args.lora,
                      binary=args.llama_server, extra=extra)
    if llm.alive():
        sys.exit(f"port {args.port} is busy: stop the other llama-server or pass --port")
    llm.start(log_path=os.path.join(EVAL, "llama-server.log"))
    llm_g = Greedy(llm, max_tokens=2048 if pleias else 1024)
    rows = load_sets(args.sets.split(",") if args.sets else SETS[args.mode])
    if args.limit:  # the first N of each set
        rows = [r for r in rows if sum(x["set"] == r["set"] for x in rows[:rows.index(r)]) < args.limit]
    pm = PackManager(os.path.join(ROOT, "packs"))
    edited = os.path.join(EVAL, "packs", "eval_edited")
    if os.path.exists(os.path.join(edited, "pack.sqlite")):
        pm.packs["eval_edited"] = Pack(edited)
    web = None
    if args.mode == "web":
        web = WebSearch(Settings(os.path.join(ROOT, "settings.json")), cache_dir=os.path.join(EVAL, "web_cache"))
        if not web.key:
            sys.exit("web mode needs a Tavily key: save it in the app or set TAVILY_API_KEY")
    template = None
    if args.system_prompt_file:
        with open(args.system_prompt_file, encoding="utf-8") as f:
            template = f.read()
    agent = Agent(llm_g, pm, web=web, web_mode=args.web_mode, system_template=template)
    os.makedirs(os.path.join(EVAL, "results"), exist_ok=True)
    out_path = os.path.join(EVAL, "results", f"{args.name}.{args.mode}.jsonl")
    done = set()
    if os.path.exists(out_path) and not args.fresh:  # continue an interrupted run
        with open(out_path, encoding="utf-8") as f:
            done = {json.loads(line)["id"] for line in f if line.strip()}
    out = open(out_path, "w" if args.fresh else "a", encoding="utf-8")
    try:
        for i, row in enumerate(rows):
            if row["id"] in done:
                continue
            t0 = time.time()
            rec = {"model": args.name, "mode": args.mode, "file": os.path.basename(args.model)} | row
            if args.mode == "closed" or pleias:
                hits, searches = [], []
                if args.mode != "closed":  # pleias format: the app's first search, passages in the message
                    pm.enabled = set(row["packs"] if "packs" in row else ["simplewiki"])
                    hits, ms, error = agent._search("search_knowledge", row["question"], [1] if pm.enabled else [],
                                                    bool(web and web.enabled))
                    searches = [{"query": row["question"], "hits": [f"{h['title']} ({h['pack_name']})" for h in hits]}]
                user = pleias_prompt(row["question"], hits) if pleias else row["question"]
                msgs = ([] if pleias else [{"role": "system", "content": CLOSED_SYSTEM}]) + [{"role": "user", "content": user}]
                res = None
                for kind, val in llm_g.chat_stream(msgs):
                    if kind == "done":
                        res = val
                answer = pleias_answer(res["content"]) if pleias else clean_answer(res["content"], 0)
                rec |= {"answer": answer, "searches": searches,
                        "sources": [f"[{i}] {h['title']} ({h['pack_name']})" for i, h in enumerate(hits, 1)],
                        "speed": (res.get("timings") or {}).get("predicted_per_second"), "format": args.format}
            else:
                pm.enabled = set(row["packs"] if "packs" in row else ["simplewiki"])  # in memory: the app's switches stay as they are
                searches, res = [], {}
                for ev in agent.run([], row["question"]):
                    if ev["type"] == "search":
                        searches.append({"query": ev["query"], "hits": [f"{h['title']} ({h['pack']})" for h in ev["hits"]],
                                         **({"error": ev["error"]} if ev.get("error") else {})})
                    elif ev["type"] in ("done", "error"):
                        res = ev
                rec |= {"answer": res.get("answer") or res.get("message", ""), "searches": searches,
                        "sources": [f"[{s['n']}] {s['title']} ({s['pack']})" for s in res.get("sources", [])],
                        "speed": res.get("speed")}
            rec["seconds"] = round(time.time() - t0, 2)
            rec |= score(rec)
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            mark = "✓" if rec["correct"] else "·" if rec["abstained"] else "✗"
            print(f"{i + 1}/{len(rows)} {mark} {row['set']:8} {row['question'][:60]!r} -> {rec['answer'][:90]!r}", flush=True)
    finally:
        out.close()
        llm.stop()
    print("results:", out_path)


# ---------------------------------------------------------------- report
def report(args):
    recs = []
    for p in sorted(glob.glob(os.path.join(EVAL, "results", "*.jsonl"))):
        with open(p, encoding="utf-8") as f:
            recs += [json.loads(line) for line in f if line.strip()]
    if not recs:
        sys.exit("no results yet")
    for r in recs:  # rescore: the scoring may have improved since the run
        r |= score(r)
    runs = sorted({(r["model"], r["mode"]) for r in recs}, key=lambda x: (x[1], x[0]))
    sets = [s for s in ["popular", "facts", "edited", "absent", "maths", "conflict", "web"] if any(r["set"] == s for r in recs)]
    pct = lambda xs: f"{100 * sum(xs) / len(xs):.0f}%" if xs else "–"  # noqa: E731
    lines = ["# LSLM comparison", "",
             "Correct answers per question set. closed = the model alone (no packs, no tools); "
             "env = in LSLM's environment (the app's prompt, search tool and packs); web = env + web search.", "",
             "| model | mode | " + " | ".join(sets) + " | all | wrong (made up) | said \"not found\" | from memory (edited) | tokens/s |",
             "|---|---|" + "---|" * (len(sets) + 5)]
    for m, mode in runs:
        rs = [r for r in recs if r["model"] == m and r["mode"] == mode]
        cells = [pct([r["correct"] for r in rs if r["set"] == s]) + f" ({sum(r['set'] == s for r in rs)})"
                 if any(r["set"] == s for r in rs) else "–" for s in sets]
        speeds = [r["speed"] for r in rs if r.get("speed")]
        ed = [r.get("from_memory", False) for r in rs if r["set"] == "edited"]
        speed = f"{sum(speeds) / len(speeds):.0f}" if speeds else "–"
        lines.append(f"| {m} | {mode} | " + " | ".join(cells) + f" | {pct([r['correct'] for r in rs])} | "
                     f"{pct([r['wrong'] for r in rs])} | {pct([r['abstained'] for r in rs if r['set'] != 'absent'])} | "
                     f"{pct(ed)} | {speed} |")
    lines += ["", "Sets: popular = well-known facts; facts = facts from articles LSLM never trained on; "
              "edited = facts changed in the pack (right = the pack's value, \"from memory\" = the real value); "
              "absent = made-up subjects (right = \"not found\"); maths = arithmetic; conflict = two packs disagree (right = both values); web = recent events.", ""]
    with open(os.path.join(EVAL, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    # answers side by side
    by_q = {}
    for r in recs:
        by_q.setdefault(r["id"], {})[(r["model"], r["mode"])] = r
    cols = runs
    h = ["<!DOCTYPE html><meta charset=utf-8><title>LSLM comparison: answers</title><style>"
         "body{font:14px system-ui;margin:20px}table{border-collapse:collapse}td,th{border:1px solid #ddd;padding:6px;"
         "vertical-align:top;max-width:340px}th{background:#f4f6fa;position:sticky;top:0}.ok{background:#e9f8ee}"
         ".no{background:#fdecec}.ab{background:#fff7e0}small{color:#777}</style>",
         "<table><tr><th>question</th><th>expected</th>" + "".join(f"<th>{html.escape(m)}<br><small>{mode}</small></th>"
                                                              for m, mode in cols) + "</tr>"]
    for qid, cells in by_q.items():
        any_r = next(iter(cells.values()))
        exp = "not found" if any_r["set"] == "absent" else " / ".join(any_r["expect"] or [])
        if any_r.get("real"):
            exp += f"<br><small>real: {html.escape(' / '.join(any_r['real']))}</small>"
        row = f"<tr><td><small>{any_r['set']}</small><br>{html.escape(any_r['question'])}</td><td>{exp}</td>"
        for c in cols:
            r = cells.get(c)
            if not r:
                row += "<td></td>"
                continue
            cls = "ok" if r["correct"] else "ab" if r["abstained"] else "no"
            src = "<br><small>" + html.escape("; ".join(s["query"] for s in r["searches"])) + "</small>" if r["searches"] else ""
            row += f"<td class={cls}>{html.escape(r['answer'])}{src}</td>"
        h.append(row + "</tr>")
    h.append("</table>")
    with open(os.path.join(EVAL, "answers.html"), "w", encoding="utf-8") as f:
        f.write("\n".join(h))
    print("written: eval/report.md, eval/answers.html")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--name", required=True, help="a short name for the table, e.g. lslm1 or qwen3-0.6b")
    r.add_argument("--model", required=True, help="GGUF file")
    r.add_argument("--lora", default=None)
    r.add_argument("--mode", choices=list(SETS), default="env")
    r.add_argument("--sets", default=None, help="comma-separated, default: the mode's sets")
    r.add_argument("--web-mode", choices=["merged", "separate"], default="merged")
    r.add_argument("--system-prompt-file", default=None)
    r.add_argument("--limit", type=int, default=0, help="only the first N questions of each set (a quick check)")
    r.add_argument("--fresh", action="store_true", help="start over instead of continuing")
    r.add_argument("--format", choices=["app", "pleias"], default="app",
                   help="pleias: Baguettotron's own RAG format instead of tools (see the top of this file)")
    r.add_argument("--ctx", type=int, default=0, help="context size (default 8192, pleias 4096); LSLM 1: 3072")
    r.add_argument("--port", type=int, default=8093)
    r.add_argument("--llama-server", default=None)
    sub.add_parser("report")
    args = ap.parse_args()
    if args.cmd == "run":
        args.model = os.path.abspath(args.model)
        run(args)
    else:
        report(args)


if __name__ == "__main__":
    main()
