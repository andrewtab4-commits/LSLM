"""The assistant loop: the model calls search_knowledge, we run it on the enabled packs,
hand back numbered passages, and the model answers from them with [n] citations.

Model-agnostic: anything served by llama-server with tool calling works (Granite now,
our own from-scratch model later).
"""
import json
import re

from app.packs import STOP

SYSTEM = """You are LSLM, a friendly assistant who speaks clear, natural English.
You have almost no reliable knowledge of your own. Facts live in knowledge packs on disk, which you read with the search_knowledge tool.

Rules:
1. For any question that needs facts (people, places, dates, numbers, events, science, history, definitions, how something works), call search_knowledge before answering. Use short keyword queries, e.g. "Eiffel Tower height". You may search up to {max_searches} times with different keywords if the results are not enough.
2. Answer ONLY with what the passages say, even if it differs from what you believe.
3. Write the fact itself, then its citation mark: "The capital of France is Paris [1]." Never write a citation mark in place of the fact, and never cite before you have searched.
4. If the passages do not contain the answer, say plainly that you could not find it in the enabled knowledge packs. Never guess or fill gaps from memory.
5. Greetings, small talk, questions about yourself, rewriting or summarising text the user gave you, and simple arithmetic need no search.
6. Answer naturally, like a knowledgeable person: the answer first, in one to four sentences unless the user asks for more. Do not quote the passages and do not describe your search.
7. If the passages disagree, give the most likely answer and mention the other figure briefly.
8. Always answer in English.
Enabled knowledge packs: {packs}"""

TOOLS = [{
    "type": "function",
    "function": {
        "name": "search_knowledge",
        "description": "Search the enabled knowledge packs (offline encyclopedia-style texts and the user's own files). "
                       "Returns numbered passages with their titles.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "a few keywords, e.g. 'Mount Everest height'"}},
            "required": ["query"],
        },
    },
}]

SMALL_TALK = re.compile(
    r"^\s*(hi|hello|hey|yo|good (morning|afternoon|evening|night)|thanks?( you)?( so much)?|thank you|thx|ok(ay)?|cool|"
    r"great|nice|bye|goodbye|see you|how are you|how's it going|what can you do|who are you|what are you|help)\b[\s!?.,]*"
    r"(what can you do|who are you|how are you)?[\s!?.]*$", re.I)


# a follow-up that only makes sense with the conversation ("when was he born?", "and its population?")
FOLLOWUP = re.compile(r"\b(he|she|it|its|they|them|their|theirs|his|her|hers|him|there|this|that|these|those)\b"
                      r"|^\s*(and|what about|how about)\b", re.I)
# letters of non-Latin scripts (Greek, Cyrillic, Armenian ... CJK, Hangul)
NON_LATIN = re.compile(r"[\u0370-\u03FF\u0400-\u052F\u0530-\u1FFF\u3040-\u9FFF\uAC00-\uD7AF]")
ENGLISH_ONLY = ("\nThe user's message is not in English. You understand it, but reply ONLY in English, "
                "never in the user's language.")


NOT_ENGLISH_REPLY = ("Sorry, I can only reply in English, and I couldn't answer this one in English. "
                     "Could you ask it in English?")


def mostly_non_latin(text):
    letters = re.findall(r"[^\W\d_]", text)
    return bool(letters) and len(NON_LATIN.findall(text)) / len(letters) > 0.2


def needs_search(text):
    """True for anything that looks like a question about the world (then a search is forced)."""
    if SMALL_TALK.match(text) or len(text) > 600:  # long text = user pasted something to work on
        return False
    words = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP and len(w) > 1]
    if not words and NON_LATIN.search(text):
        # another script: any message longer than a greeting counts as a question
        words = [w for w in re.findall(r"\w+", text) if len(w) > 1][2:]
    return bool(words)


def format_passages(hits, start):
    if not hits:
        return "No passages found. Try different keywords, or tell the user it is not in the knowledge packs."
    lines = []
    for i, h in enumerate(hits, start):
        sec = "" if h["section"] == "Introduction" else f" / {h['section']}"
        lines.append(f"[{i}] {h['title']}{sec} ({h['pack_name']})\n{h['text']}")
    return "\n\n".join(lines)


def clean_answer(text, n_sources):
    """Drop leaked reasoning and citation marks that point at nothing."""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    text = re.sub(r"<think>.*", "", text, flags=re.S)
    text = re.sub(r"</?solution>", "", text)
    text = re.sub(r"<tool_call>.*?(</tool_call>|$)", "", text, flags=re.S)  # a call made after the search budget
    text = re.sub(r"\s*\[(\d+)\]", lambda m: m.group(0) if 0 < int(m.group(1)) <= n_sources else "", text)
    return text.strip()


def strip_citations(text):
    return re.sub(r"\s*\[\d+\]", "", text)


class Agent:
    def __init__(self, llm, packs, max_searches=3, k=5):
        self.llm, self.packs, self.max_searches, self.k = llm, packs, max_searches, k

    def run(self, history, user_text):
        """history: earlier turns [{'role','content'}]. Yields UI events (dicts)."""
        enabled = [self.packs.packs[p].name for p in sorted(self.packs.enabled)]
        system = SYSTEM.format(max_searches=self.max_searches, packs=", ".join(enabled) or "none")
        if NON_LATIN.search(user_text):
            system += ENGLISH_ONLY
        # earlier answers without their [n] marks: otherwise the model copies marks it never looked up
        past = [{"role": m["role"], "content": strip_citations(m["content"])} for m in history[-10:]
                if m.get("role") in ("user", "assistant") and m.get("content")]
        user_msg = user_text + ("\n\n(Reply in English.)" if NON_LATIN.search(user_text) else "")
        msgs = [{"role": "system", "content": system}] + past + [{"role": "user", "content": user_msg}]
        sources, searches, retried = [], 0, False
        if enabled and needs_search(user_text):
            # The first search is done by the app, not left to the model: small models too often
            # answer from memory instead. Follow-ups ("when was he born?") get a standalone query first.
            # only real follow-ups are rewritten: the rewrite can slip remembered "facts" into the query
            query = self.standalone_query(past, user_text) if past and FOLLOWUP.search(user_text) else user_text
            searches = 1
            hits, ms = self.packs.search(query, self.k)
            yield self._search_event(query, hits, ms, sources)
            msgs.append({"role": "assistant", "content": "", "tool_calls": [{
                "id": "call_0", "type": "function",
                "function": {"name": "search_knowledge", "arguments": json.dumps({"query": query})}}]})
            msgs.append({"role": "tool", "tool_call_id": "call_0", "content": format_passages(hits, 1)})
        while True:
            tools = TOOLS if enabled and searches < self.max_searches else None
            result = None
            for kind, val in self.llm.chat_stream(msgs, tools=tools):
                if kind == "text":
                    yield {"type": "token", "text": val}
                else:
                    result = val
            calls = result["tool_calls"]
            if not calls:
                answer = clean_answer(result["content"], len(sources))
                if retried and mostly_non_latin(answer):
                    answer = NOT_ENGLISH_REPLY  # the English-only rule is not left to the model
                if retried and not answer:
                    answer = "I couldn't find that in the enabled knowledge packs."
                if (not answer or mostly_non_latin(answer)) and not retried:
                    # empty (e.g. it tried to search past the budget) or not in English: ask once more
                    retried, searches = True, self.max_searches
                    msgs.append({"role": "assistant", "content": result["content"]})
                    msgs.append({"role": "user", "content": f"Now reply to my last message, \"{user_text[:300]}\", "
                                 "in English only. Use the passages above if they help; do not search again."})
                    continue
                used = sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer)})
                yield {"type": "done", "answer": answer, "sources": sources, "cited": used,
                       "speed": (result.get("timings") or {}).get("predicted_per_second")}
                return
            call_ids = [c["id"] or f"call_{searches}_{i}" for i, c in enumerate(calls)]
            msgs.append({"role": "assistant", "content": "",
                         "tool_calls": [{"id": call_ids[i], "type": "function",
                                         "function": {"name": c["name"], "arguments": c["arguments"] or "{}"}}
                                        for i, c in enumerate(calls)]})
            for i, c in enumerate(calls):
                try:
                    query = json.loads(c["arguments"] or "{}").get("query", "")
                except json.JSONDecodeError:
                    query = c["arguments"]
                searches += 1
                hits, ms = self.packs.search(query, self.k) if c["name"] == "search_knowledge" else ([], 0)
                start = len(sources) + 1
                yield self._search_event(query, hits, ms, sources)
                msgs.append({"role": "tool", "tool_call_id": call_ids[i], "content": format_passages(hits, start)})

    @staticmethod
    def _search_event(query, hits, ms, sources):
        start = len(sources) + 1
        for n, h in enumerate(hits, start):
            sources.append({"n": n, "title": h["title"], "section": h["section"], "pack": h["pack_name"],
                            "url": h["url"], "text": h["text"]})
        return {"type": "search", "query": query, "ms": round(ms, 1),
                "hits": [{"n": n, "title": h["title"], "section": h["section"]} for n, h in enumerate(hits, start)]}

    def standalone_query(self, past, user_text):
        """Turn a follow-up into a self-contained keyword query using the conversation."""
        convo = "\n".join(f"{m['role']}: {m['content'][:300]}" for m in past[-4:])
        prompt = (f"Conversation so far:\n{convo}\n\nNew message: {user_text}\n\n"
                  "Write a short keyword search query (2-6 words) for the facts the new message asks about. "
                  "Replace words like he, she, it, they, there with the names they refer to. Use only words from "
                  "the conversation and the new message: add no facts, dates or descriptions. Output only the query.")
        out = ""
        for kind, val in self.llm.chat_stream([{"role": "user", "content": prompt}], max_tokens=24, temperature=0):
            if kind == "done":
                out = val["content"]
        out = out.strip().splitlines()[0].strip(' "\'.') if out.strip() else ""
        return out if 2 <= len(out) <= 80 else user_text
