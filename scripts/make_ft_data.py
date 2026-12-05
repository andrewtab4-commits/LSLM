"""Fine-tuning data for LSLM 1: web search and agreeing packs (the conflict examples come from
scripts/make_train_data.py --only conflict, already in data/v1/lslm/p7-p9).

    uv run --group train python scripts/make_ft_data.py --out data/v1/ft/web.jsonl

Kinds (all from articles of the training split, so the evaluation articles stay unseen):
  web_fallback    the packs have nothing; the model calls web_search and answers from the web result
  web_direct      no packs switched on, only the web: the app searches the web itself, the model answers
  web_not_needed  the pack has the answer: the model answers at once, without spending a web search
  web_none        neither the packs nor the web know the (made-up) subject: the model says so
  agree           two packs give the same value: a normal answer citing both, no talk of disagreement
Web results use text from Simple English Wikipedia shown the way the app shows Tavily results
("[n] Title (web: site)"), so the model learns the format and when to search, not new facts.
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import make_train_data as mt  # noqa: E402
from app.agent import TOOLS, WEB_TOOL, build_system, format_passages  # noqa: E402
from app.packs import PackManager  # noqa: E402

SITES = ["simple.wikipedia.org", "en.wikipedia.org", "britannica.com", "worldatlas.com", "history.com",
         "nationalgeographic.com", "bbc.co.uk", "theguardian.com", "reuters.com", "apnews.com", "encyclopedia.com",
         "infoplease.com", "factmonster.com", "kids.britannica.com"]
WEB_NONE_A = ["I couldn't find anything about {T} in the enabled knowledge packs or on the web.",
              "I searched the knowledge packs and the web but found no information on {T}.",
              "Neither the knowledge packs nor the web results mention {T}, so I can't answer that."]
AGREE_A = ["{S} [{na}][{nb}].", "{S} [{na}]. {pb} says the same [{nb}].", "{S}; both {pa} and {pb} agree [{na}][{nb}]."]


def convo(system, user, steps, answer):
    """steps: [(tool, query, hits, by_model)]; numbering of passages runs on across searches."""
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    n = 0
    for i, (tool, query, hits, by_model) in enumerate(steps):
        msgs.append({"role": "assistant", "content": "", "train": by_model, "tool_calls": [{
            "id": f"call_{i}", "type": "function", "function": {"name": tool, "arguments": json.dumps({"query": query})}}]})
        msgs.append({"role": "tool", "tool_call_id": f"call_{i}", "content": format_passages(hits, n + 1)})
        n += len(hits)
    msgs.append({"role": "assistant", "content": answer, "train": True})
    return msgs


def as_web(rng, h):
    return dict(h, section="Introduction", pack_name="web: " + rng.choice(SITES))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "v1", "ft", "web.jsonl"))
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--n", default="web_fallback=2000,web_direct=600,web_not_needed=1500,web_none=400,agree=800")
    args = ap.parse_args()
    want = {k: int(v) for k, v in (x.split("=") for x in args.n.split(","))}
    rng = random.Random(args.seed)
    pm = PackManager(os.path.join(ROOT, "packs"))
    pm.enabled = {"simplewiki"}  # memory only
    db = pm.packs["simplewiki"].db
    b = mt.Builder(pm, rng)

    is_eval = lambda t: int(hashlib.md5(t.encode()).hexdigest(), 16) % 10 == 0  # noqa: E731
    by_key = {k: [] for k in mt.FACTS}
    for title, text in db.execute("SELECT title, text FROM chunks WHERE section = 'Facts'"):
        if re.search(r"\(|list of|disambiguation", title, re.I) or len(title) > 50 or is_eval(title):
            continue
        f = mt.parse_facts(text)
        for k, (_, _, _, kind) in mt.FACTS.items():
            if k in f and (v := mt.clean_value(f[k], kind)):
                by_key[k].append((title, v))
    keys = [k for k in mt.FACTS if by_key[k]]
    for k in keys:
        rng.shuffle(by_key[k])
    # a pool of unrelated passages (stand-ins for "the packs found nothing useful")
    pool = [dict(title=t, section=s, text=x, url=None, pack_name="")
            for t, s, x in db.execute("SELECT title, section, text FROM chunks WHERE length(text) BETWEEN 200 AND 900 "
                                      "ORDER BY random() LIMIT 20000")]

    def fact():
        for _ in range(100):
            k = rng.choice(keys)
            if by_key[k]:
                t, v = by_key[k].pop()
                return k, t, v
        return None

    def unrelated(n, avoid, pack):
        out = []
        while len(out) < n:
            h = rng.choice(pool)
            if avoid.lower() not in (h["title"] + h["text"]).lower():
                out.append(dict(h, pack_name=pack))
        return out

    def answer_hits(q, t, v):
        """Wikipedia passages that contain the value (searched like the model would)."""
        kw = None
        for query in (q, t):
            hits = b.search(query)
            n = b.find(hits, v)
            if n is not None:
                return hits, n
        return None, kw

    def make(kind):
        if kind in ("web_fallback", "web_direct", "web_not_needed"):
            got = fact()
            if not got:
                return None
            k, t, v = got
            qs, ans, kw, _ = mt.FACTS[k]
            q = rng.choice(qs).format(T=t)
            hits, n = answer_hits(q, t, v)
            if hits is None:
                return None
            sentence = b.fill(rng.choice(ans), t, v)
            if kind == "web_not_needed":
                system = build_system(mt.PACKS_LINE, True, "separate")
                msgs = convo(system, q, [("search_knowledge", q, hits, False)], mt.cite(sentence, n))
                return {"kind": kind, "messages": msgs, "tools": TOOLS + [WEB_TOOL]}
            web = [as_web(rng, h) for h in hits]
            if kind == "web_direct":
                system = build_system("", True, "separate")
                msgs = convo(system, q, [("web_search", q, web, False)], mt.cite(sentence, n))
                return {"kind": kind, "messages": msgs, "tools": [WEB_TOOL]}
            pack = rng.choice(mt.OTHER_PACKS)
            first = unrelated(rng.choice([0, 2, 3, 4]), t, pack)
            if any(v.lower() in h["text"].lower() for h in first):
                return None
            query = rng.choice([f"{t} {kw.split()[0]}", q, t])
            system = build_system(pack, True, "separate")
            msgs = convo(system, q, [("search_knowledge", q, first, False), ("web_search", query, web, True)],
                         mt.cite(sentence, len(first) + n))
            return {"kind": kind, "messages": msgs, "tools": TOOLS + [WEB_TOOL]}
        if kind == "web_none":
            t = mt.nonce(rng, rng.choice(["person", "place"]))
            q = rng.choice(["Who is {T}?", "What is {T}?", "Tell me about {T}.", "When was {T} founded?",
                            "Where is {T}?", "When was {T} born?"]).format(T=t)
            hits = b.search(q)
            if any(t.lower() in h["text"].lower() for h in hits):
                return None
            web = [as_web(rng, h) for h in unrelated(rng.choice([2, 3, 4]), t, "")]
            system = build_system(mt.PACKS_LINE, True, "separate")
            msgs = convo(system, q, [("search_knowledge", q, hits, False), ("web_search", t, web, True)],
                         rng.choice(WEB_NONE_A).format(T=t))
            return {"kind": kind, "messages": msgs, "tools": TOOLS + [WEB_TOOL]}
        if kind == "agree":
            got = fact()
            if not got:
                return None
            k, t, v = got
            qs, ans, _, _ = mt.FACTS[k]
            q = rng.choice(qs).format(T=t)
            hits = b.search(q)
            n = b.find(hits, v)
            if n is None:
                return None
            orig = hits[n - 1]
            other = rng.choice(mt.OTHER_PACKS)
            copy = dict(orig, pack_name=other)
            rest = [h for h in hits if h is not orig][:3]
            i, j = sorted(rng.sample(range(len(rest) + 2), 2))
            rest.insert(i, orig)
            rest.insert(j, copy)
            na, nb = rest.index(orig) + 1, rest.index(copy) + 1
            if nb < na:
                na, nb = nb, na
            pa, pb = rest[na - 1]["pack_name"], rest[nb - 1]["pack_name"]
            s = b.fill(rng.choice(ans), t, v)
            system = mt.SYSTEM.format(max_searches=3, packs=f"{mt.PACKS_LINE}, {other}")
            msgs = convo(system, q, [("search_knowledge", q, rest, False)],
                         rng.choice(AGREE_A).format(S=s.rstrip("."), pa=pa, pb=pb, na=na, nb=nb))
            return {"kind": kind, "messages": msgs}
        raise ValueError(kind)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    counts = {}
    with open(args.out, "w", encoding="utf-8") as f:
        for kind, n in want.items():
            made, tries = 0, 0
            while made < n and tries < n * 20:
                tries += 1
                ex = make(kind)
                if ex:
                    f.write(json.dumps(ex, ensure_ascii=False) + "\n")
                    made += 1
            counts[kind] = made
    print(counts, "->", args.out)


if __name__ == "__main__":
    main()
