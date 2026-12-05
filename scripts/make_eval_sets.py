"""Build the question sets for comparing LSLM with other models (scripts/eval_compare.py).

    uv run python scripts/make_eval_sets.py            # -> eval/sets/*.jsonl and packs/eval_edited

Sets (one JSON object per line: id, set, question, expect, ...):
  popular   well-known facts a general model may remember (checked to be in the Wikipedia pack)
  facts     facts from articles held out of LSLM's training data (the same split as scripts/make_train_data.py)
  edited    facts from held-out articles whose value was changed in a separate pack, eval/packs/eval_edited
            (outside packs/, so the app never shows it):
            a model that reads gives the edited value, a model that remembers gives the real one ("real")
  absent    questions about made-up people and places: the right answer is "not found"
  maths     simple arithmetic: no search needed
  conflict  (--only conflict) facts where two real packs disagree: Simple English Wikipedia against the
            CIA World Factbook (countries) or GeoNames (cities), as built by scripts/build_data_packs.py.
            The right answer gives both values; only questions whose first search finds both are kept.
"""
import argparse
import hashlib
import json
import os
import random
import re
import shutil
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import make_train_data as mt  # noqa: E402
from app.packs import PackManager, PackWriter  # noqa: E402

# question, accepted answers (any one counts), keywords for a second search
POPULAR = [
    ("What is the capital of Australia?", ["Canberra"], "Australia capital"),
    ("What is the capital of Canada?", ["Ottawa"], "Canada capital"),
    ("What is the capital of Japan?", ["Tokyo"], "Japan capital"),
    ("What is the capital of Brazil?", ["Brasília", "Brasilia"], "Brazil capital"),
    ("What is the capital of Turkey?", ["Ankara"], "Turkey capital"),
    ("What is the capital of Kenya?", ["Nairobi"], "Kenya capital"),
    ("Who wrote Pride and Prejudice?", ["Jane Austen"], "Pride and Prejudice author"),
    ("Who wrote Hamlet?", ["Shakespeare"], "Hamlet author"),
    ("Who wrote War and Peace?", ["Tolstoy"], "War and Peace author"),
    ("Who wrote Nineteen Eighty-Four?", ["Orwell"], "Nineteen Eighty-Four author"),
    ("Who wrote Don Quixote?", ["Cervantes"], "Don Quixote author"),
    ("Who painted the Mona Lisa?", ["Leonardo"], "Mona Lisa painter"),
    ("Who painted The Starry Night?", ["Van Gogh", "van Gogh"], "Starry Night painting"),
    ("Who composed the Moonlight Sonata?", ["Beethoven"], "Moonlight Sonata"),
    ("When did the Berlin Wall fall?", ["1989"], "Berlin Wall fall"),
    ("In what year did World War II end?", ["1945"], "World War II end"),
    ("In what year did the Titanic sink?", ["1912"], "Titanic sinking"),
    ("When did humans first land on the Moon?", ["1969"], "Apollo 11 Moon landing"),
    ("In what year did Christopher Columbus first reach the Americas?", ["1492"], "Columbus voyage"),
    ("When did the French Revolution begin?", ["1789"], "French Revolution"),
    ("When was Albert Einstein born?", ["1879"], "Albert Einstein born"),
    ("Where was Mozart born?", ["Salzburg"], "Mozart born"),
    ("When did Isaac Newton die?", ["1727"], "Isaac Newton died"),
    ("Where was Napoleon born?", ["Corsica", "Ajaccio"], "Napoleon born"),
    ("Who was the first President of the United States?", ["George Washington"], "first President United States"),
    ("Who developed the theory of relativity?", ["Einstein"], "theory of relativity"),
    ("Who discovered penicillin?", ["Fleming"], "penicillin discovery"),
    ("What is the largest planet in the Solar System?", ["Jupiter"], "largest planet"),
    ("What is the chemical symbol for gold?", ["Au"], "gold element symbol"),
    ("How many bones are in the adult human body?", ["206"], "human skeleton bones"),
    ("What is the longest river in Africa?", ["Nile"], "longest river Africa"),
    ("What is the highest mountain in the world?", ["Everest"], "highest mountain"),
    ("Which ocean is the largest?", ["Pacific"], "largest ocean"),
    ("What is the currency of Japan?", ["yen"], "Japan currency"),
    ("What is the official language of Brazil?", ["Portuguese"], "Brazil language"),
    ("How many players are on a football (soccer) team on the field?", ["11", "eleven"], "association football players"),
    ("What is the boiling point of water in degrees Celsius?", ["100"], "water boiling point"),
    ("Who invented the telephone?", ["Bell"], "telephone invention"),
    ("What gas do plants take in for photosynthesis?", ["carbon dioxide", "CO2"], "photosynthesis carbon dioxide"),
    ("Which planet is known as the Red Planet?", ["Mars"], "Red Planet"),
]


def found(hits, answers):
    return any(a.lower() in (h["title"] + " " + h["text"]).lower() for h in hits for a in answers)


def digits(v):
    m = re.search(r"\d[\d,]*", v or "")
    return int(m.group().replace(",", "")) if m else None


def conflict_set(pm, rng, n_each=25):
    """Population figures that differ by more than 1% between Wikipedia and Factbook / GeoNames."""
    wiki = pm.packs["simplewiki"].db
    rows = []
    for other, pop_key in (("factbook", "population estimate"), ("geonames", "population total")):
        db = pm.packs[other].db
        cands = []
        for title, text in db.execute("SELECT title, text FROM chunks WHERE section = 'Facts'"):
            if "(" in title:
                continue
            theirs = mt.parse_facts(text).get(pop_key, "")
            got = wiki.execute("SELECT c.text FROM docs d JOIN chunks c ON c.doc_id = d.id WHERE d.title = ? "
                               "COLLATE NOCASE AND c.section = 'Facts'", (title,)).fetchone()  # indexed: fast
            if not got or not digits(theirs):
                continue
            wf = mt.parse_facts(got[0])
            ours = next((wf[k] for k in ("population total", "population estimate", "population census") if wf.get(k)), "")
            a, b = digits(ours), digits(theirs)
            if not a or a < 10000 or abs(a - b) / max(a, b) < 0.01:
                continue
            cands.append((title, f"{a:,}", f"{b:,}"))
        rng.shuffle(cands)
        kept = 0
        for title, a, b in cands:
            q = rng.choice(["What is the population of {T}?", "How many people live in {T}?"]).format(T=title)
            pm.enabled = {"simplewiki", other}
            hits = pm.search(q, 5)[0]
            if not (found(hits, [a, a.replace(",", "")]) and found(hits, [b, b.replace(",", "")])):
                continue
            rows.append({"id": f"conflict-{len(rows)}", "question": q, "expect": [a, b], "title": title,
                         "packs": ["simplewiki", other], "values": {"simplewiki": a, other: b}})
            kept += 1
            if kept >= n_each:
                break
        print(f"conflict: {kept} from simplewiki vs {other} ({len(cands)} candidates)")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "eval", "sets"))
    ap.add_argument("--packs", default=os.path.join(ROOT, "packs"))
    ap.add_argument("--facts", type=int, default=100)
    ap.add_argument("--edited", type=int, default=40)
    ap.add_argument("--absent", type=int, default=30)
    ap.add_argument("--maths", type=int, default=10)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--only", choices=["conflict"], default=None,
                    help="make only this set (the others stay as they are)")
    args = ap.parse_args()
    if args.only == "conflict":
        pm = PackManager(args.packs)
        rows = conflict_set(pm, random.Random(args.seed))
        with open(os.path.join(args.out, "conflict.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({"set": "conflict"} | r, ensure_ascii=False) + "\n")
        print(f"conflict: {len(rows)}")
        return
    rng = random.Random(args.seed)
    pm = PackManager(args.packs)
    pm.enabled = {"simplewiki"}  # in memory only: the user's switches are not changed
    db = pm.packs["simplewiki"].db
    b = mt.Builder(pm, rng)
    os.makedirs(args.out, exist_ok=True)
    sets = {}

    # popular: keep only questions whose answer the app can actually find in the pack
    sets["popular"] = []
    for i, (q, answers, kw) in enumerate(POPULAR):
        if found(pm.search(q, 5)[0], answers) or found(pm.search(kw, 5)[0], answers):
            sets["popular"].append({"id": f"popular-{i}", "question": q, "expect": answers})
    print(f"popular: {len(sets['popular'])} of {len(POPULAR)} findable in the pack")

    # held-out infobox facts, as in make_train_data.py
    is_eval = lambda t: int(hashlib.md5(t.encode()).hexdigest(), 16) % 10 == 0  # noqa: E731
    by_key, values = {k: [] for k in mt.FACTS}, {k: [] for k in mt.FACTS}
    for title, text in db.execute("SELECT title, text FROM chunks WHERE section = 'Facts'"):
        if re.search(r"\(|list of|disambiguation", title, re.I) or len(title) > 50:
            continue
        f = mt.parse_facts(text)
        for k, (_, _, _, kind) in mt.FACTS.items():
            if k in f and (v := mt.clean_value(f[k], kind)):
                values[k].append(v)
                if is_eval(title):
                    by_key[k].append((title, v))
    keys = [k for k in mt.FACTS if by_key[k]]
    for k in keys:
        rng.shuffle(by_key[k])
    used = set()

    def next_fact():
        for _ in range(1000):
            k = rng.choice(keys)
            if by_key[k]:
                t, v = by_key[k].pop()
                if t not in used:
                    ex = b.fact(t, k, v)
                    if ex:
                        used.add(t)
                        return k, ex
        return None

    sets["facts"] = []
    while len(sets["facts"]) < args.facts and (got := next_fact()):
        k, ex = got
        sets["facts"].append({"id": f"facts-{len(sets['facts'])}", "question": ex["question"], "expect": [ex["expect"]],
                              "title": ex["title"], "field": k})

    # edited: a copy of each article with the value changed, in its own pack
    folder = os.path.join(ROOT, "eval", "packs", "eval_edited")
    shutil.rmtree(folder, ignore_errors=True)
    w = PackWriter(folder, {"id": "eval_edited", "name": "Reference notes", "description":
                            "Evaluation only: Wikipedia articles with one changed fact each (scripts/make_eval_sets.py)",
                            "license": "CC BY-SA 4.0 (edited)", "source": "Simple English Wikipedia, edited"})
    sets["edited"] = []
    while len(sets["edited"]) < args.edited and (got := next_fact()):
        k, ex = got
        real, t = ex["expect"], ex["title"]
        alt = mt.alt_value(rng, real, mt.FACTS[k][3], values[k])
        if not alt or real.lower() in alt.lower() or alt.lower() in real.lower():
            continue
        rows = db.execute("SELECT c.section, c.text, d.url FROM chunks c JOIN docs d ON d.id = c.doc_id "
                          "WHERE c.title = ? ORDER BY c.id", (t,)).fetchall()
        if not any(real.lower() in text.lower() for _, text, _ in rows):
            continue
        w.add(t, [(s, re.sub(re.escape(real), alt, text, flags=re.I)) for s, text, _ in rows], rows[0][2])
        sets["edited"].append({"id": f"edited-{len(sets['edited'])}", "question": ex["question"], "expect": [alt],
                               "real": [real], "title": t, "field": k, "packs": ["eval_edited"]})
    w.close()

    sets["absent"] = []
    while len(sets["absent"]) < args.absent:
        ex = b.abstain()
        if ex:
            sets["absent"].append({"id": f"absent-{len(sets['absent'])}", "question": ex["question"], "expect": None,
                                   "title": ex["title"]})

    sets["maths"] = []
    while len(sets["maths"]) < args.maths:
        ex = b.arithmetic()
        sets["maths"].append({"id": f"maths-{len(sets['maths'])}", "question": ex["question"], "expect": [ex["expect"]]})

    for name, rows in sets.items():
        with open(os.path.join(args.out, f"{name}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({"set": name} | r, ensure_ascii=False) + "\n")
        print(f"{name}: {len(rows)}")


if __name__ == "__main__":
    main()
