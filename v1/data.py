"""Turn source datasets into LSLM 1 training conversations (text rendered with the LSLM chat template).

The LSLM idea is built into the data: factual questions always come with the passage that answers them,
so the model learns to read, reason and answer from text it is given, not to recall facts by heart.

SYNTH (PleIAs, CC BY 4.0; seed passages from Wikipedia, CC BY-SA 4.0):
  memorization, mcq      -> read-to-answer: passage in context, then the question, reasoning, answer
                            (some rendered as a search_knowledge tool call + numbered passage, like the app)
                            + ~10% "counterfactual": a year changed in passage and answer, so the passage wins
                            + "not in the passage" negatives: the question paired with an unrelated passage
  rag                    -> numbered sources, citations rewritten to LSLM's [n] marks
  maths, writing, editing, cooking -> plain instruction following, no passage
FineWeb-Edu (ODC-By): plain text, for varied human-written English.
Tool conversations (OpenAI messages format): rendered as they are, with their tool list.
"""
import json
import os
import random
import re
from urllib.parse import unquote

import jinja2

HERE = os.path.dirname(os.path.abspath(__file__))
SEARCH_TOOL = {"type": "function", "function": {
    "name": "search_knowledge",
    "description": "Search the enabled knowledge packs (offline encyclopedia-style texts and the user's own files). "
                   "Returns numbered passages with their titles.",
    "parameters": {"type": "object", "properties": {"query": {"type": "string",
                   "description": "a few keywords, e.g. 'Mount Everest height'"}}, "required": ["query"]}}}

_env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
_env.filters["tojson"] = lambda x, indent=None: json.dumps(x, ensure_ascii=False, indent=indent)
with open(os.path.join(HERE, "tokenizer", "chat_template.jinja")) as f:
    TEMPLATE = _env.from_string(f.read())


def render(messages, tools=None):
    return TEMPLATE.render(messages=messages, tools=tools, add_generation_prompt=False)


SYSTEMS_READ = [
    "Answer the user's question using only the passage below. If the passage does not contain the answer, say so.",
    "You are LSLM, a helpful assistant. Facts come only from the text you are given. Read the passage and answer.",
    "Use the reference text to answer. Do not add facts that are not in it.",
    "You are a careful reader. Answer from the passage; never from memory.",
]
USER_READ = [
    "Read this passage:\n\n{p}\n\n{q}",
    "{p}\n\nBased on the text above: {q}",
    "Passage:\n{p}\n\nQuestion: {q}",
    "Here is some text.\n\n\"\"\"\n{p}\n\"\"\"\n\n{q}",
]
NOT_FOUND = [
    "The passage doesn't say. It is about {other}, and it has nothing on this question, so I can't answer it from what I was given.",
    "I can't answer that from this text: the passage covers {other} and doesn't mention what you're asking about.",
    "That isn't in the passage. It only talks about {other}. If you have a source on {topic}, I can read it and answer.",
    "The text you gave me is about {other}, so it doesn't contain the answer. I'd rather not guess from memory.",
]
NOT_FOUND_THINK = [
    "The question is about {topic}. The passage is about {other}. Nothing in it answers the question. "
    "I should not fill the gap from memory, so I say the passage does not contain it.",
    "Check the passage for the answer: it discusses {other}, not {topic}. No relevant facts → the answer is not in the text.",
]
COMMON_CAPS = set("""I A An The This That These Those It Its In On At For From By With And But Or If When While As
Yes No Not Also However So Then There Here What Which Who Why How Where One Two Three First Second Finally Note
Overall Today Some Many Most Each Both All Any Because Although Since After Before During Unlike Like Even Just
Still Yet Thus Therefore Instead Rather Answer Question Passage Source Text Based According You Your We Our They
He She His Her Their Let Okay Ok Well Sure Great Good Hi Hello Hey Step Solution Final Result Summary Key
Important Additionally Furthermore Moreover Meanwhile Similarly Generally Typically Specifically Essentially""".split())


def title_of(url):
    if not url:
        return ""
    t = unquote(url.rstrip("/").rsplit("/", 1)[-1]).replace("_", " ")
    return re.sub(r"\s*\(.*?\)\s*$", "", t) if len(t) < 80 else ""


def think(reasoning, answer):
    reasoning = (reasoning or "").strip()
    return (f"<think>\n{reasoning}\n</think>\n\n{answer.strip()}" if reasoning else answer.strip())


def numbers(text):
    return set(re.findall(r"\d+(?:[.,]\d+)*", text))


def norm_num(n):
    return n.replace(",", "")


def grounded(answer, passage, query):
    """False if the answer states numbers or names that neither the passage nor the question contain."""
    src = passage + "\n" + query
    src_nums = {norm_num(n) for n in numbers(src)}
    for n in numbers(answer):
        if norm_num(n) not in src_nums and len(norm_num(n)) > 1:
            return False
    src_low = src.lower()
    missing = 0
    for m in re.finditer(r"(?<![.!?:\n]\s)(?<!^)\b([A-Z][a-z]{2,})\b", answer):
        w = m.group(1)
        if w in COMMON_CAPS or w.lower() in src_low:
            continue
        missing += 1
        if missing > 1:
            return False
    return True


def counterfactual(rng, passage, reasoning, answer, query):
    """Shift one year that the passage and the answer share, everywhere, so the answer follows the passage."""
    years = sorted({y for y in re.findall(r"\b(1[0-9]{3}|20[0-2][0-9])\b", answer) if y in passage})
    if not years:
        return None
    y = rng.choice(years)
    new = str(int(y) + rng.choice([-1, 1]) * rng.randint(3, 40))
    if new in passage or new in answer:
        return None
    sub = lambda s: re.sub(rf"\b{y}\b", new, s or "")  # noqa: E731
    return sub(passage), sub(reasoning), sub(answer), sub(query)


def read_to_answer(rng, row, passage=None, cf=False):
    q, a, r = row["query"].strip(), row["synthetic_answer"], row["synthetic_reasoning"]
    p = (passage or row["query_seed_text"] or "").strip()
    title = title_of(row.get("query_seed_url"))
    if cf:
        out = counterfactual(rng, p, r, a, q)
        if out is None:
            return None
        p, r, a, q = out
    style = rng.random()
    if style < 0.25:                      # the app's way: search tool call, numbered passage
        hits = f"[1] {title}\n{p}" if title else f"[1] {p}"
        msgs = [{"role": "system", "content": rng.choice(SYSTEMS_READ[1:2] + SYSTEMS_READ[3:])},
                {"role": "user", "content": q},
                {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {
                    "name": "search_knowledge", "arguments": {"query": title or " ".join(q.split()[:5])}}}]},
                {"role": "tool", "content": hits},
                {"role": "assistant", "content": think(r, a)}]
        return render(msgs, [SEARCH_TOOL])
    if style < 0.65:
        msgs = [{"role": "system", "content": rng.choice(SYSTEMS_READ) + "\n\nPassage" +
                 (f" ({title})" if title else "") + ":\n" + p},
                {"role": "user", "content": q}]
    else:
        msgs = [{"role": "user", "content": rng.choice(USER_READ).format(p=p, q=q)}]
    msgs.append({"role": "assistant", "content": think(r, a)})
    return render(msgs)


def not_in_passage(rng, row, other):
    p = (other["query_seed_text"] or "").strip()
    topic = title_of(row.get("query_seed_url")) or "this topic"
    other_t = title_of(other.get("query_seed_url")) or "something else"
    if not p or topic.lower() == other_t.lower():
        return None
    fill = {"topic": topic, "other": other_t}
    msgs = [{"role": "system", "content": rng.choice(SYSTEMS_READ) + "\n\nPassage (" + other_t + "):\n" + p},
            {"role": "user", "content": row["query"].strip()},
            {"role": "assistant", "content": think(rng.choice(NOT_FOUND_THINK).format(**fill),
                                                    rng.choice(NOT_FOUND).format(**fill))}]
    return render(msgs)


def rag(rng, row):
    sources = re.findall(r"<source_(\d+)>\n?(.*?)\n?</source_\1>", row["constraints"] or "", flags=re.S)
    if not sources:
        return None
    order = {sid: i + 1 for i, (sid, _) in enumerate(sources)}
    passages = "\n\n".join(f"[{order[sid]}] {txt.strip()}" for sid, txt in sources)
    fix = lambda s: re.sub(r'<ref name="source_(\d+)">.*?</ref>',  # noqa: E731
                           lambda m: f" [{order.get(m.group(1), m.group(1))}]", s or "", flags=re.S)
    answer = re.sub(r"\s+\[", " [", fix(row["synthetic_answer"]))
    reasoning = re.sub(r"source_(\d+)", lambda m: f"[{order.get(m.group(1), m.group(1))}]", row["synthetic_reasoning"] or "")
    if "<ref" in answer or "<source" in answer:
        return None
    if rng.random() < 0.5:
        msgs = [{"role": "system", "content": "You are LSLM. Answer from the numbered sources and cite them like [1].\n\n"
                 + passages}, {"role": "user", "content": row["query"].strip()},
                {"role": "assistant", "content": think(reasoning, answer)}]
        return render(msgs)
    msgs = [{"role": "system", "content": "You are LSLM. Answer from the search results and cite them like [1]."},
            {"role": "user", "content": row["query"].strip()},
            {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {
                "name": "search_knowledge", "arguments": {"query": title_of(row.get("query_seed_url")) or
                                                          " ".join(row["query"].split()[:5])}}}]},
            {"role": "tool", "content": passages},
            {"role": "assistant", "content": think(reasoning, answer)}]
    return render(msgs, [SEARCH_TOOL])


def instruction(row):
    a = (row["synthetic_answer"] or "").strip()
    if len(a) < (1 if "mcq" in row["exercise"] else 20):
        return None
    if row["exercise"] == "editing" and len(a) < 0.3 * len(row["query"]):
        return None                       # some editing answers stop after the first line
    return render([{"role": "user", "content": row["query"].strip()},
                   {"role": "assistant", "content": think(row["synthetic_reasoning"], a)}])


READ_KINDS = {"memorization", "mcq"}
SKILL_KINDS = {"math exercise", "math mcq", "constrained writing", "creative writing", "editing", "cooking"}


def synth_docs(rows, seed, stats=None, p_cf=0.10, p_neg=0.06):
    """Yield training texts for a list of SYNTH rows (dicts). Non-English rows are dropped."""
    rng = random.Random(seed)
    stats = stats if stats is not None else {}
    en = [r for r in rows if r.get("language") == "en"]
    read_pool = [r for r in en if r["exercise"] in READ_KINDS and r.get("query_seed_text")]
    for r in en:
        kind = r["exercise"]
        out = None
        if kind in READ_KINDS:
            if not r.get("query_seed_text") or not r.get("synthetic_answer"):
                key = "drop_empty"
            elif kind == "memorization" and not grounded(r["synthetic_answer"], r["query_seed_text"], r["query"]):
                key = "drop_ungrounded"
            else:
                cf = rng.random() < p_cf
                out = read_to_answer(rng, r, cf=cf) if cf else None
                key = "read_counterfactual" if out else "read"
                out = out or read_to_answer(rng, r)
            if read_pool and rng.random() < p_neg:
                neg = not_in_passage(rng, r, rng.choice(read_pool))
                if neg:
                    stats["not_in_passage"] = stats.get("not_in_passage", 0) + 1
                    yield neg
        elif kind == "rag":
            out = rag(rng, r)
            key = "rag" if out else "drop_rag"
        elif kind in SKILL_KINDS:
            out = instruction(r)
            key = kind if out else "drop_" + kind
        else:
            key = "drop_other"
        stats[key] = stats.get(key, 0) + 1
        if out:
            yield out


def contradictions(rng, n):
    """Stage 1 ("minus times minus"): contradictory fact pairs, so the model learns syntax
    (affirmative + negated form) without memorizing a specific fact.

    Yields plain-text strings "X. Not X." — both forms side by side, so the confidence in the
    fact cancels out while the grammar of both forms is learned.
    """
    subjects = ["a doctor", "a teacher", "a firefighter", "a chef", "a pilot", "a lawyer",
                "a nurse", "a farmer", "an engineer", "a scientist"]
    verbs = ["treat", "teach", "extinguish", "cook", "fly", "defend", "care for",
             "grow", "build", "study"]
    objects = ["patients", "students", "fires", "meals", "planes", "clients", "the sick",
               "crops", "bridges", "cells"]

    def third_person(v):
        # правильное 3-е лицо ед.ч.: teach->teaches, study->studies, fly->flies, care for->cares for
        head, _, tail = v.partition(" ")
        if head.endswith(("ch", "sh", "s", "x", "z", "o")):
            head += "es"
        elif head.endswith("y") and len(head) > 1 and head[-2] not in "aeiou":
            head = head[:-1] + "ies"
        else:
            head += "s"
        return head + (" " + tail if tail else "")
    fixed = [
        ("The capital of France is Paris.", "The capital of France is not Paris."),
        ("Water boils at 100 degrees Celsius.", "Water does not boil at 100 degrees Celsius."),
        ("The sun rises in the east.", "The sun does not rise in the east."),
        ("Cats are mammals.", "Cats are not mammals."),
        ("The Earth orbits the Sun.", "The Earth does not orbit the Sun."),
    ]
    for i in range(n):
        if i % 2 == 0:
            s, v, o = rng.choice(subjects), rng.choice(verbs), rng.choice(objects)
            pos = f"{s.capitalize()} {third_person(v)} {o}."
            neg = f"{s.capitalize()} does not {v} {o}."
        else:
            pos, neg = fixed[i // 2 % len(fixed)]
        yield f"{pos} {neg}"


def tool_conversation(rec, rng=None):
    """An OpenAI-format record {messages, tools, metadata}. Skips examples that answer facts from memory."""
    meta = rec.get("metadata") or {}
    if meta.get("no_tool_needed") and meta.get("category") == "knowledge_qa":
        return None
    msgs = []
    for m in rec["messages"]:
        m = dict(m)
        m["content"] = m.get("content") or ""
        msgs.append(m)
    return render(msgs, rec.get("tools") or None)


def lslm_conversation(rec):
    """An example from scripts/make_train_data.py: {kind, messages, tools?}."""
    return render(rec["messages"], rec.get("tools") or [SEARCH_TOOL])
