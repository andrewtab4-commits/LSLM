"""Fine-tuning data: teaches the model to answer ONLY from the knowledge pack, in English.

Every example is built from the real pack and the app's real search, so the model learns on
exactly what it will see in the app. Kinds of examples:
  fact          question about an infobox fact -> one-sentence answer with [n]
  overview      "Who is X?" -> one or two sentences from the article's introduction
  counterfact   the pack says something different from the real world -> follow the pack
  second_search first results lack the fact -> model searches again with better keywords
  abstain       made-up subject, nothing in the pack -> say so (sometimes after a second search)
  conflict      two packs give different values -> report both with their packs and citations, don't pick one
  foreign       question in another language -> answer in English
  followup      two-turn conversation
  smalltalk / task  no facts needed -> plain helpful English, no citations

    uv run --group train python scripts/make_train_data.py --n 1800
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from app.agent import SYSTEM, format_passages  # noqa: E402
from app.packs import PackManager  # noqa: E402

PACKS_LINE = "Simple English Wikipedia"


def num_word(v):
    return bool(re.search(r"\d", v))


def on_in(v):
    return "on" if re.match(r"^\d{1,2} [A-Z][a-z]+ \d{3,4}$|^[A-Z][a-z]+ \d{1,2}, \d{4}$", v) else "in"


def a_an(w):
    return "an" if w[:1].lower() in "aeiou" else "a"


def join_list(items):
    items = [i.strip() for i in items if i.strip()]
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


# key -> (questions, answers, keyword for a second search, value check)
# {T} title, {V} value, {OI} on/in, {VL} value as lowercase list, {A} a/an
FACTS = {
    "capital": (["What is the capital of {T}?", "What's the capital city of {T}?", "capital of {T}?",
                 "Which city is the capital of {T}?"],
                ["The capital of {T} is {V}", "{V} is the capital of {T}", "{T}'s capital is {V}"], "capital", "place"),
    "birth date": (["When was {T} born?", "What is {T}'s date of birth?", "when was {T} born", "What's {T}'s birthday?"],
                   ["{T} was born {OI} {V}", "{T}'s date of birth is {V}"], "born", "date"),
    "death date": (["When did {T} die?", "What year did {T} die?", "When did {T} pass away?"],
                   ["{T} died {OI} {V}"], "died", "date"),
    "birth place": (["Where was {T} born?", "What is {T}'s birthplace?", "where was {T} born"],
                    ["{T} was born in {V}", "{T}'s birthplace is {V}"], "born", "place"),
    "death place": (["Where did {T} die?", "In which place did {T} die?"], ["{T} died in {V}"], "died", "place"),
    "population total": (["What is the population of {T}?", "How many people live in {T}?", "population of {T}",
                          "How big is the population of {T}?"],
                         ["{T} has a population of {V}", "About {V} people live in {T}"], "population", "number"),
    "mayor": (["Who is the mayor of {T}?", "Who runs {T} as mayor?"], ["The mayor of {T} is {V}"], "mayor", "name"),
    "spouse": (["Who is {T} married to?", "Who was {T}'s spouse?", "Who did {T} marry?"],
               ["{T}'s spouse is {V}", "{T} married {V}"], "married spouse", "name"),
    "alma mater": (["Where did {T} study?", "Which university did {T} go to?"],
                   ["{T} studied at {V}", "{T} went to {V}"], "studied university", "name"),
    "occupation": (["What does {T} do?", "What is {T}'s job?", "What was {T}'s profession?", "What is {T} known for doing?"],
                   ["{T} is known as {A} {VL}", "{T} works or worked as {A} {VL}"], "occupation", "list"),
    "author": (["Who wrote {T}?", "Who is the author of {T}?", "who wrote {T}"], ["{T} was written by {V}",
               "The author of {T} is {V}"], "author", "name"),
    "director": (["Who directed {T}?", "Who is the director of {T}?"], ["{T} was directed by {V}"], "director", "name"),
    "released": (["When was {T} released?", "When did {T} come out?"], ["{T} was released {OI} {V}",
                 "{T} came out {OI} {V}"], "released", "date"),
    "founded": (["When was {T} founded?", "When was {T} started?"], ["{T} was founded {OI} {V}"], "founded", "date"),
    "established": (["When was {T} established?", "When was {T} founded?"], ["{T} was established {OI} {V}"],
                    "established", "date"),
    "area total km2": (["What is the area of {T}?", "How big is {T}?", "How large is {T} in square kilometres?"],
                       ["{T} has an area of {V} square kilometres", "{T} covers {V} square kilometres"], "area", "number"),
    "elevation m": (["How high above sea level is {T}?", "What is the elevation of {T}?"],
                    ["{T} is {V} metres above sea level", "{T} lies at an elevation of {V} metres"], "elevation",
                    "number"),
    "currency": (["What currency does {T} use?", "What money is used in {T}?"], ["{T} uses the {V}",
                 "The currency of {T} is the {V}"], "currency", "name"),
    "official languages": (["What is the official language of {T}?", "What language do people speak in {T}?"],
                           ["The official language of {T} is {V}"], "language", "name"),
    "country": (["Which country is {T} in?", "In what country is {T}?"], ["{T} is in {V}"], "country", "place"),
    "nationality": (["What nationality is {T}?", "What nationality was {T}?"], ["{T} is {V}"], "nationality", "name"),
    "artist": (["Who made {T}?", "Who is the artist behind {T}?"], ["{T} is by {V}"], "artist", "name"),
    "genre": (["What genre is {T}?", "What kind of style is {T}?"], ["{T} is classified as {VL}"], "genre", "list"),
}

FOREIGN = {  # key -> questions in other languages (the subject stays in Latin script)
    "birth place": ["Где родился {T}?", "¿Dónde nació {T}?", "Wo wurde {T} geboren?", "Où est né {T} ?"],
    "birth date": ["Когда родился {T}?", "¿Cuándo nació {T}?", "Wann wurde {T} geboren?", "Quand est né {T} ?"],
    "capital": ["Какая столица у {T}?", "¿Cuál es la capital de {T}?", "Was ist die Hauptstadt von {T}?",
                "Quelle est la capitale de {T} ?"],
    "population total": ["Сколько людей живёт в {T}?", "¿Cuántas personas viven en {T}?",
                         "Wie viele Menschen leben in {T}?", "Combien d'habitants compte {T} ?"],
}

OVERVIEW_Q = {"person": ["Who is {T}?", "Who was {T}?", "Tell me about {T}.", "who is {T}"],
              "thing": ["What is {T}?", "Tell me about {T}.", "What do you know about {T}?", "what is {T}"]}

ABSTAIN_A = ["I couldn't find anything about {T} in the enabled knowledge packs.",
             "There's nothing about {T} in the enabled knowledge packs, so I can't answer that.",
             "I searched the knowledge packs but found no information on {T}.",
             "The enabled knowledge packs don't mention {T}, so I can't tell you that."]

SMALLTALK = [
    ("Hi!", "Hi! I'm LSLM. Ask me a question and I'll look the answer up in your knowledge packs."),
    ("Hello", "Hello! What would you like to know?"),
    ("hey", "Hey! What can I look up for you?"),
    ("Good morning!", "Good morning! What would you like to find out today?"),
    ("Thanks!", "You're welcome! Anything else you'd like to know?"),
    ("thank you so much", "Happy to help. Just ask if anything else comes up."),
    ("Bye", "Goodbye! Come back any time."),
    ("How are you?", "I'm doing well, thanks for asking. What would you like to know?"),
    ("Who are you?", "I'm LSLM, a small language model. I don't keep facts in my head: I look them up in the "
                     "knowledge packs on this computer and show you where each fact came from."),
    ("What can you do?", "I can answer questions by searching the knowledge packs you have switched on, and I show a "
                         "source for every fact. I can also chat, explain things in plain English, and rewrite or "
                         "summarise text you give me."),
    ("Hi! What can you do?", "Hi! I answer questions by looking things up in your knowledge packs, and I show where "
                             "each fact came from. I can also rewrite or summarise text you paste in."),
    ("Do you know everything?", "No. I barely remember facts on my own. Everything I tell you comes from the "
                                "knowledge packs, so if they don't have it, I'll tell you."),
    ("ok", "Okay! Let me know if you have another question."),
    ("cool", "Glad you think so! What else would you like to know?"),
    ("Help", "Just type a question, for example \"When did the Berlin Wall fall?\". I'll search your knowledge "
             "packs and answer with sources you can click."),
]

TASKS = [
    ("Rewrite this more politely: \"Send me the report now.\"", "Could you please send me the report when you have a moment?"),
    ("Make this sentence shorter: \"Due to the fact that it was raining, we decided that we would stay at home.\"",
     "Because it was raining, we stayed at home."),
    ("Fix the grammar: \"She don't like apples and he have two cat.\"", "She doesn't like apples, and he has two cats."),
    ("Summarise in one sentence: \"The meeting started late because the projector did not work. After it was fixed, "
     "the team discussed the budget and agreed to hire two new people.\"",
     "After a late start caused by a broken projector, the team discussed the budget and agreed to hire two people."),
    ("Write a friendly one-line birthday message for my colleague Sam.", "Happy birthday, Sam! Wishing you a great year ahead."),
    ("Turn this into a list: apples, bread, milk and eggs", "- Apples\n- Bread\n- Milk\n- Eggs"),
    ("Say \"thank you for your help\" in a more formal way.", "I am very grateful for your assistance."),
    ("Is this sentence correct? \"Me and him went to the shop.\"",
     "Not quite. In standard English it should be: \"He and I went to the shop.\""),
]

# second packs for "conflict" examples: generic names, no real publishers
OTHER_PACKS = ["Travel Guide", "My notes", "School Textbook", "World Almanac 2009", "Company Wiki", "Old Encyclopedia",
               "Local History Notes", "Fact Sheet", "Course Handouts", "Reference Cards"]
CONFLICT_A = [
    "The packs disagree. {pa} says {sa} [{na}], but {pb} gives {vb} [{nb}].",
    "I found two different answers. According to {pa}, {sa} [{na}]. {pb} says {vb} instead [{nb}].",
    "{pa} and {pb} don't agree here: {pa} says {va} [{na}], while {pb} says {vb} [{nb}].",
    "My sources differ on this. {Sa} according to {pa} [{na}], but {pb} gives {vb} [{nb}].",
]
CONFLICT_WHICH = [
    ("Which one is right?", "I can't tell from the packs alone: they simply give different answers. {pa} says {va} and "
     "{pb} says {vb}. If one of them is newer or more trustworthy for you, I'd go with that one."),
    ("So which is correct?", "The knowledge packs don't say which one is correct. {pa} gives {va}, {pb} gives {vb}. "
     "You could check which source is more recent, or switch off the one you trust less."),
    ("Who is right?", "I don't know which source is right; I only have what they say. {pa}: {va}. {pb}: {vb}."),
]

NONCE_SYL = ["vel", "mor", "qui", "tar", "bren", "dol", "ska", "lio", "the", "zan", "orn", "fel", "gra", "ush", "ny",
             "pel", "rho", "kai", "ven", "dra"]


def nonce(rng, kind):
    w = lambda: "".join(rng.choice(NONCE_SYL) for _ in range(rng.choice([2, 3]))).capitalize()  # noqa: E731
    if kind == "person":
        return f"{w()} {w()}"
    return rng.choice(["{}", "{}ia", "{} Bay", "Lake {}", "{}stad", "Mount {}", "The {} Accord"]).format(w())


def clean_value(v, kind):
    v = re.sub(r"\([^)]*\)", "", v)  # (m. 1903; div. 1919), (official) ...
    v = re.sub(r"\s+", " ", v).strip(" ,;")
    v = re.sub(r"(?<![A-Z])\.$", "", v)  # drop a final full stop but keep the one in U.S.
    if not v or len(v) > 60 or len(v) < 2 or re.search(r"[{}\[\]|=<>]", v) or v.lower() in ("yes", "no", "none", "n/a"):
        return None
    if kind == "date" and not re.search(r"\d{3,4}", v):
        return None
    if kind == "number" and not re.fullmatch(r"[\d,.]+", v):
        return None
    if kind in ("name", "place") and (num_word(v) and kind == "name"):
        return None
    if kind == "list":
        parts = re.split(r",\s*|\s+and\s+|<br>|\s*/\s*", v)
        if not 1 <= len(parts) <= 5 or any(len(p) > 30 for p in parts):
            return None
    return v


def alt_value(rng, v, kind, pool):
    """A believable different value: a nearby number or year, or another value of the same field."""
    if kind == "number":
        try:
            x = float(v.replace(",", ""))
        except ValueError:
            return None
        y = x * rng.choice([rng.uniform(0.7, 0.95), rng.uniform(1.05, 1.4)])
        y = round(y, 1) if "." in v else int(round(y))
        return f"{y:,}" if "," in v else str(y)
    if kind == "date":
        m = re.search(r"\d{4}", v)
        if not m:
            return None
        return v[:m.start()] + str(int(m.group()) + rng.choice([-1, 1]) * rng.randint(1, 12)) + v[m.end():]
    alts = [a for a in rng.sample(pool, min(30, len(pool))) if norm(a) != norm(v) and v.lower() not in a.lower()]
    return alts[0] if alts else None


def parse_facts(text):
    out = {}
    for part in text.split("; "):
        if ": " in part:
            k, v = part.split(": ", 1)
            out.setdefault(k.strip().lower(), v.strip())
    return out


def first_sentences(text, n=2):
    text = re.sub(r"\(\s*(?:or|and|[,;:\s])*\)", "", text)
    sents = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text.strip())
    out = " ".join(sents[:n]).strip()
    return out if 40 <= len(out) <= 420 else None


def norm(s):
    return re.sub(r"\s+", " ", s.lower())


def cite(sentence, n):
    if re.search(r"\b[A-Z]\.$", sentence):  # ends with an abbreviation such as U.S.
        return f"{sentence} [{n}]"
    return f"{sentence.rstrip('.')} [{n}]."


class Builder:
    def __init__(self, pm, rng):
        self.pm, self.rng = pm, rng
        self.system = SYSTEM.format(max_searches=3, packs=PACKS_LINE)

    def search(self, query):
        hits, _ = self.pm.search(query, 5)
        return hits

    def convo(self, user, steps, answer, history=()):
        """steps: [(query, hits, by_model)] -> messages. The app's own first search is not trained on."""
        msgs = [{"role": "system", "content": self.system}] + list(history) + [{"role": "user", "content": user}]
        n = 0
        for i, (query, hits, by_model) in enumerate(steps):
            msgs.append({"role": "assistant", "content": "", "train": by_model, "tool_calls": [{
                "id": f"call_{i}", "type": "function",
                "function": {"name": "search_knowledge", "arguments": json.dumps({"query": query})}}]})
            msgs.append({"role": "tool", "tool_call_id": f"call_{i}", "content": format_passages(hits, n + 1)})
            n += len(hits)
        msgs.append({"role": "assistant", "content": answer, "train": True})
        return msgs

    @staticmethod
    def find(hits, value, offset=0):
        v = norm(value)
        for i, h in enumerate(hits):
            if v in norm(h["text"]):
                return offset + i + 1
        return None

    def fill(self, tpl, title, value):
        vl = join_list(re.split(r",\s*|\s+and\s+", value)).lower() if "{VL}" in tpl else value
        return tpl.format(T=title, V=value, OI=on_in(value), VL=vl, A=a_an(vl))

    def fact(self, title, key, value, foreign=False, counterfactual=None, history=(), followup=False):
        qs, ans, kw, _ = FACTS[key]
        if foreign:
            q = self.rng.choice(FOREIGN[key]).format(T=title)
        elif followup:
            q = self.rng.choice(["And " + qs[0][0].lower() + qs[0][1:], qs[0]]).format(T=title)
        else:
            q = self.rng.choice(qs).format(T=title)
        first_query = f"{title} {kw.split()[0]}" if followup else q
        hits = self.search(first_query)
        steps, n = [(first_query, hits, False)], self.find(hits, value)
        if n is None:  # the model has to search again, with keywords
            q2 = f"{title} {kw}"
            hits2 = self.search(q2)
            n2 = self.find(hits2, value, offset=len(hits))
            if n2 is None:
                return None
            steps.append((q2, hits2, True))
            n = n2
        shown = value
        if counterfactual:
            alt = counterfactual
            for _, hs, _ in steps:
                for h in hs:
                    h["text"] = re.sub(re.escape(value), alt, h["text"], flags=re.I)
            shown = alt
        answer = cite(self.fill(self.rng.choice(ans), title, shown), n)
        kind = "counterfact" if counterfactual else "second_search" if len(steps) > 1 else (
            "foreign" if foreign else "followup" if followup else "fact")
        return {"kind": kind, "messages": self.convo(q, steps, answer, history), "expect": shown,
                "question": q, "title": title}

    def conflict(self, title, key, value, alt, other_pack, ask_which=False):
        """Two packs give different values for the same fact: the answer reports both, with sources."""
        qs, ans, kw, _ = FACTS[key]
        q = self.rng.choice(qs).format(T=title)
        hits = self.search(q)
        n = self.find(hits, value)
        if n is None:
            return None
        orig = hits[n - 1]
        if alt.lower() in orig["text"].lower():
            return None
        copy = dict(orig, pack_name=other_pack, text=re.sub(re.escape(value), alt, orig["text"], flags=re.I))
        hits = [h for h in hits if h is not orig][:3]
        i, j = sorted(self.rng.sample(range(len(hits) + 2), 2))
        hits.insert(i, orig if self.rng.random() < 0.5 else copy)
        hits.insert(j, copy if orig in hits else orig)
        na, nb = hits.index(orig) + 1, hits.index(copy) + 1
        pa, pb, va, vb = orig["pack_name"], other_pack, value, alt
        if nb < na:                      # mention the passage that ranks higher first
            na, nb, pa, pb, va, vb = nb, na, pb, pa, vb, va
        sa = self.fill(self.rng.choice(ans), title, va)
        answer = self.rng.choice(CONFLICT_A).format(pa=pa, pb=pb, sa=sa[0].lower() + sa[1:] if not sa.startswith(title)
                                                    else sa, Sa=sa, va=va, vb=vb, na=na, nb=nb)
        system = SYSTEM.format(max_searches=3, packs=f"{PACKS_LINE}, {other_pack}")
        msgs = self.convo(q, [(q, hits, False)], answer)
        msgs[0] = {"role": "system", "content": system}
        if ask_which:
            follow, reply = self.rng.choice(CONFLICT_WHICH)
            msgs.append({"role": "user", "content": follow})
            msgs.append({"role": "assistant", "content": reply.format(pa=pa, pb=pb, va=va, vb=vb), "train": True})
        return {"kind": "conflict", "messages": msgs, "expect": [va, vb], "question": q, "title": title}

    def overview(self, title, person):
        q = self.rng.choice(OVERVIEW_Q["person" if person else "thing"]).format(T=title)
        hits = self.search(q)
        for i, h in enumerate(hits):
            if h["title"] == title and h["section"] == "Introduction":
                s = first_sentences(h["text"], self.rng.choice([1, 2, 2]))
                if s:
                    return {"kind": "overview", "messages": self.convo(q, [(q, hits, False)], cite(s, i + 1)),
                            "expect": s.split()[0], "question": q, "title": title}
        return None

    def abstain(self):
        person = self.rng.random() < 0.5
        t = nonce(self.rng, "person" if person else "place")
        key = self.rng.choice(["birth date", "birth place", "spouse", "occupation"] if person else
                              ["capital", "population total", "area total km2", "founded"])
        q = self.rng.choice(FACTS[key][0]).format(T=t) if self.rng.random() < 0.8 else \
            self.rng.choice(OVERVIEW_Q["person" if person else "thing"]).format(T=t)
        hits = self.search(q)
        if any(t.lower() in h["text"].lower() for h in hits):
            return None
        steps = [(q, hits, False)]
        if self.rng.random() < 0.5:
            hits2 = self.search(t)
            if any(t.lower() in h["text"].lower() for h in hits2):
                return None
            steps.append((t, hits2, True))
        return {"kind": "abstain", "messages": self.convo(q, steps, self.rng.choice(ABSTAIN_A).format(T=t)),
                "expect": None, "question": q, "title": t}

    def plain(self, user, answer, kind):
        return {"kind": kind, "messages": [{"role": "system", "content": self.system}, {"role": "user", "content": user},
                                           {"role": "assistant", "content": answer, "train": True}],
                "expect": None, "question": user, "title": None}

    def arithmetic(self):
        a, b = self.rng.randint(2, 99), self.rng.randint(2, 99)
        op, sym, res = self.rng.choice([("plus", "+", a + b), ("minus", "−", a - b), ("times", "×", a * b)])
        q = self.rng.choice([f"What is {a} {op} {b}?", f"How much is {a} {op} {b}?", f"{a} {op} {b}?"])
        hits = self.search(q)  # the app searches first; the model should just do the maths
        return {"kind": "task", "messages": self.convo(q, [(q, hits, False)], f"{a} {sym} {b} = {res}."),
                "expect": str(res), "question": q, "title": None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1800)
    ap.add_argument("--eval_n", type=int, default=150)
    ap.add_argument("--out", default="data")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--only", default=None, help="make only this kind of example, e.g. conflict")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    pm = PackManager("packs")
    pm.enabled = {"simplewiki"}
    db = pm.packs["simplewiki"].db
    b = Builder(pm, rng)

    print("reading infobox facts...", flush=True)
    by_key, values, people, things = {k: [] for k in FACTS}, {k: [] for k in FACTS}, [], []
    for title, text in db.execute("SELECT title, text FROM chunks WHERE section = 'Facts'"):
        if re.search(r"\(|list of|disambiguation", title, re.I) or len(title) > 50:
            continue
        f = parse_facts(text)
        (people if "birth date" in f else things).append(title)
        for k, (_, _, _, kind) in FACTS.items():
            if k in f and (v := clean_value(f[k], kind)):
                by_key[k].append((title, v))
                values[k].append(v)
    for k in FACTS:
        rng.shuffle(by_key[k])
    rng.shuffle(people)
    rng.shuffle(things)
    print({k: len(v) for k, v in by_key.items()})

    is_eval = lambda t: int(hashlib.md5(t.encode()).hexdigest(), 16) % 10 == 0  # noqa: E731
    mix = [("fact", .50), ("counterfact", .12), ("overview", .12), ("abstain", .08), ("foreign", .06),
           ("followup", .05), ("smalltalk", .03), ("task", .04), ("conflict", .08)]
    if args.only:
        mix = [(args.only, 1.0)]
    keys = list(FACTS)
    weights = [max(1, min(len(by_key[k]), 400)) for k in keys]
    cursor = {k: 0 for k in keys}

    def take(key, want_eval):
        lst = by_key[key]
        while cursor[key] < len(lst):
            t, v = lst[cursor[key]]
            cursor[key] += 1
            if is_eval(t) == want_eval:
                return t, v
        return None

    def make(kind, want_eval):
        if kind in ("fact", "counterfact", "foreign"):
            key = rng.choice(list(FOREIGN)) if kind == "foreign" else rng.choices(keys, weights)[0]
            got = take(key, want_eval)
            if not got:
                return None
            t, v = got
            cf = None
            if kind == "counterfact":
                alts = [a for a in rng.sample(values[key], min(30, len(values[key]))) if norm(a) != norm(v)]
                if not alts:
                    return None
                cf = alts[0]
            return b.fact(t, key, v, foreign=kind == "foreign", counterfactual=cf)
        if kind == "conflict":
            key = rng.choices(keys, weights)[0]
            got = take(key, want_eval)
            if not got:
                return None
            t, v = got
            alt = alt_value(rng, v, FACTS[key][3], values[key])
            return b.conflict(t, key, v, alt, rng.choice(OTHER_PACKS), ask_which=rng.random() < 0.3) if alt else None
        if kind == "overview":
            pool = people if rng.random() < 0.5 else things
            t = pool.pop() if pool else None
            return b.overview(t, pool is people) if t and is_eval(t) == want_eval else None
        if kind == "followup":
            key1, key2 = rng.sample(["birth date", "birth place", "death date", "death place", "occupation", "spouse"], 2)
            got1, got2 = take(key1, want_eval), None
            if not got1:
                return None
            facts = parse_facts(db.execute("SELECT text FROM chunks WHERE title = ? AND section = 'Facts'",
                                           (got1[0],)).fetchone()[0])
            if key2 in facts and (v2 := clean_value(facts[key2], FACTS[key2][3])):
                got2 = v2
            if not got2:
                return None
            first = b.fact(got1[0], key1, got1[1])
            if not first:
                return None
            hist = [{"role": "user", "content": first["question"]},
                    {"role": "assistant", "content": re.sub(r"\s*\[\d+\]", "", first["messages"][-1]["content"])}]
            return b.fact(got1[0], key2, got2, history=hist, followup=True)
        if kind == "abstain":
            return b.abstain()
        if kind == "smalltalk":
            return b.plain(*rng.choice(SMALLTALK), "smalltalk")
        if kind == "task":
            return b.arithmetic() if rng.random() < 0.6 else b.plain(*rng.choice(TASKS), "task")

    os.makedirs(args.out, exist_ok=True)
    for split, n, want_eval in (("eval", args.eval_n, True), ("train", args.n, False)):
        out, tries = [], 0
        while len(out) < n and tries < n * 20:
            tries += 1
            kind = rng.choices([k for k, _ in mix], [w for _, w in mix])[0]
            ex = make(kind, want_eval)
            if ex:
                out.append(ex)
                if len(out) % 200 == 0:
                    print(f"  {split}: {len(out)}", flush=True)
        with open(os.path.join(args.out, f"{split}.jsonl"), "w", encoding="utf-8") as f:
            for ex in out:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
        counts = {}
        for ex in out:
            counts[ex["kind"]] = counts.get(ex["kind"], 0) + 1
        print(split, len(out), counts)


if __name__ == "__main__":
    main()
