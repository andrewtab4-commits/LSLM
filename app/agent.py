"""The assistant loop: the model calls search_knowledge, we run it on the enabled packs,
hand back numbered passages, and the model answers from them with [n] citations.

Web search (Tavily, optional) works in one of two ways (config "web_mode"):
  merged    the model keeps its one tool, search_knowledge; when web search is on, each search also asks
            the web and the web results follow the pack passages. Works with any model, no retraining.
  separate  the model gets a second tool, web_search, and chooses which one to call
            (for a model trained to use both).

Model-agnostic: anything served by llama-server with tool calling works.
"""
import collections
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
7. If the passages disagree, say so: give each answer with its citation and the pack it comes from. Do not pick one silently.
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

WEB_TOOL = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": "Search the web. Use it for recent events, news, prices, schedules, or anything the "
                       "knowledge packs do not have. Returns numbered results with their titles and sites.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "a short search query, e.g. 'Nobel Prize physics 2026'"}},
            "required": ["query"],
        },
    },
}

# added to the rules only when web search is on (the base prompt stays as the model was trained on it)
WEB_RULE = {
    "merged": "\n9. search_knowledge also searches the web: passages whose source starts with \"web:\" come from web pages. "
              "Prefer them for recent events. If a web page and a pack disagree, say so, as in rule 7.",
    "separate": "\n9. You can also search the web with the web_search tool. Use it for recent events, news, prices, "
                "or when the knowledge packs do not have the answer. Treat web results like passages: answer only "
                "with what they say and cite them the same way.",
}


def build_system(packs, web_on, web_mode="merged", max_searches=3, template=None):
    """The system prompt. template: a custom prompt (config "system_prompt_file"); it may use {packs},
    {max_searches} and {web}, and gets the web rule appended when web search is on and it has no {web}."""
    tpl = template or SYSTEM
    web = WEB_RULE.get(web_mode, WEB_RULE["merged"]) if web_on else ""
    out = tpl.format_map(collections.defaultdict(str, packs=packs or "none", max_searches=max_searches, web=web))
    if web and "{web}" not in tpl:
        out = out.replace("\nEnabled knowledge packs:", web + "\nEnabled knowledge packs:", 1) \
            if "\nEnabled knowledge packs:" in out else out + web
    if web_on:
        out += "\nWeb search: on"
    return out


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

# a greeting or a "thanks" that the model answered with its canned "not in the packs" sentence
SMALL_TALK_REPLY = ("Happy to help. Ask me anything: I look the answer up in the knowledge packs you have "
                    "switched on, and say so honestly when it isn't there.")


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


def format_passages(hits, start, error=None):
    note = f"({error})\n\n" if error else ""
    if not hits:
        return note + "No passages found. Try different keywords, or tell the user it is not in the knowledge packs."
    lines = []
    for i, h in enumerate(hits, start):
        sec = "" if h["section"] == "Introduction" else f" / {h['section']}"
        lines.append(f"[{i}] {h['title']}{sec} ({h['pack_name']})\n{h['text']}")
    return note + "\n\n".join(lines)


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
    def __init__(self, llm, packs, max_searches=3, k=5, web=None, web_k=3, web_mode="merged", system_template=None):
        self.llm, self.packs, self.max_searches, self.k = llm, packs, max_searches, k
        self.web, self.web_k, self.web_mode, self.system_template = web, web_k, web_mode, system_template

    def _search(self, tool, query, enabled, web_on):
        """Runs one search. Returns (hits, ms, error)."""
        hits, ms, error = [], 0.0, None
        if tool == "search_knowledge" and enabled:
            hits, ms = self.packs.search(query, self.k)
        if web_on and (tool == "web_search" or (self.web_mode == "merged" and tool == "search_knowledge")):
            try:
                web_hits, web_ms = self.web.search(query, self.k if not enabled or tool == "web_search" else self.web_k)
                hits, ms = hits + web_hits, ms + web_ms
            except RuntimeError as e:
                error = str(e)
        return hits, ms, error

    def run(self, history, user_text):
        """history: earlier turns [{'role','content'}]. Yields UI events (dicts)."""
        enabled = [self.packs.packs[p].name for p in sorted(self.packs.enabled)]
        web_on = bool(self.web and self.web.enabled)
        system = build_system(", ".join(enabled), web_on, self.web_mode, self.max_searches, self.system_template)
        all_tools = (TOOLS if enabled or (web_on and self.web_mode == "merged") else []) + \
                    ([WEB_TOOL] if web_on and self.web_mode == "separate" else [])
        # A greeting, small talk or a long text the user pasted needs no search. Do not even offer the
        # tool then: a small model calls it anyway and answers "I found nothing" instead of talking.
        if not needs_search(user_text):
            all_tools = []
        if NON_LATIN.search(user_text):
            system += ENGLISH_ONLY
        # earlier answers without their [n] marks: otherwise the model copies marks it never looked up
        past = [{"role": m["role"], "content": strip_citations(m["content"])} for m in history[-10:]
                if m.get("role") in ("user", "assistant") and m.get("content")]
        user_msg = user_text + ("\n\n(Reply in English.)" if NON_LATIN.search(user_text) else "")
        msgs = [{"role": "system", "content": system}] + past + [{"role": "user", "content": user_msg}]
        sources, searches, retried = [], 0, False
        not_found = "I couldn't find that in the enabled knowledge packs" + (" or on the web." if web_on else ".")
        if all_tools and needs_search(user_text):
            # The first search is done by the app, not left to the model: small models too often
            # answer from memory instead. Follow-ups ("when was he born?") get a standalone query first.
            # only real follow-ups are rewritten: the rewrite can slip remembered "facts" into the query
            query = self.standalone_query(past, user_text) if past and FOLLOWUP.search(user_text) else user_text
            tool = all_tools[0]["function"]["name"]
            searches = 1
            hits, ms, error = self._search(tool, query, enabled, web_on)
            yield self._search_event(query, hits, ms, sources, error)
            msgs.append({"role": "assistant", "content": "", "tool_calls": [{
                "id": "call_0", "type": "function",
                "function": {"name": tool, "arguments": json.dumps({"query": query})}}]})
            msgs.append({"role": "tool", "tool_call_id": "call_0", "content": format_passages(hits, 1, error)})
        while True:
            tools = all_tools if all_tools and searches < self.max_searches else None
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
                    answer = not_found
                if (not answer or mostly_non_latin(answer)) and not retried:
                    # empty (e.g. it tried to search past the budget) or not in English: ask once more
                    retried, searches = True, self.max_searches
                    msgs.append({"role": "assistant", "content": result["content"]})
                    msgs.append({"role": "user", "content": f"Now reply to my last message, \"{user_text[:300]}\", "
                                 "in English only. Use the passages above if they help; do not search again."})
                    continue
                used = sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer)})
                yield {"type": "done", "answer": answer, "raw": result["content"], "sources": sources, "cited": used,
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
                known = c["name"] in {t["function"]["name"] for t in all_tools}
                hits, ms, error = self._search(c["name"], query, enabled, web_on) if known else ([], 0.0, None)
                start = len(sources) + 1
                yield self._search_event(query, hits, ms, sources, error, web=c["name"] == "web_search")
                msgs.append({"role": "tool", "tool_call_id": call_ids[i],
                             "content": format_passages(hits, start, error)})

    @staticmethod
    def _search_event(query, hits, ms, sources, error=None, web=False):
        start = len(sources) + 1
        for n, h in enumerate(hits, start):
            sources.append({"n": n, "title": h["title"], "section": h["section"], "pack": h["pack_name"],
                            "url": h["url"], "text": h["text"]})
        ev = {"type": "search", "query": query, "ms": round(ms, 1), "web": web,
              "hits": [{"n": n, "title": h["title"], "section": h["section"], "pack": h["pack_name"]}
                       for n, h in enumerate(hits, start)]}
        if error:
            ev["error"] = error
        return ev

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
