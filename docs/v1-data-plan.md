# LSLM 1 — training data (approved 2026-12-04)

Target: ~253M-parameter decoder-only transformer, 3.8B training tokens (~15 per parameter; cut from 5B to fit the $35 budget), English only, Apache 2.0.
Code: `v1/data.py` (formatting), `v1/prepare.py` (tokenizing), `v1/train.py`, `cloud/` (the rented-GPU run).

## Idea

Ordinary pretraining makes a model memorise facts. LSLM should instead learn to **read** facts.
So every factual example puts the source passage in the context, before the answer:
the model learns language, reasoning and how to answer from a passage, while facts always arrive from outside.
This is the LSLM principle (facts in packs, logic in the model) built into pretraining itself.

## Sources and licences

| Source | Licence | Used for |
|---|---|---|
| [PleIAs/SYNTH](https://huggingface.co/datasets/PleIAs/SYNTH), first 41 of 500 files | CC BY 4.0; seed passages from Wikipedia, CC BY-SA 4.0 | main part |
| [HuggingFaceFW/fineweb-edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), `sample/10BT`, one file | ODC-By 1.0 | varied human-written English |
| [stindardlogic/tool-calling-english-100k](https://huggingface.co/datasets/stindardlogic/tool-calling-english-100k) | Apache 2.0 | calling any tool (final phase); turned out to hold only ~90 distinct conversations repeated with new call ids, so it adds almost nothing |
| LSLM's own conversations, `scripts/make_train_data.py` over Simple English Wikipedia | CC BY-SA 4.0 (quoted text) | LSLM's search tool, citations, "not in the packs" (final phase) |

Rejected: Xerv-AI/TART (aggregate with Claude-distilled data and the HLE test benchmark, unclear licence);
SmolTalk (no licence in its card); Common Pile pre-1929 books (OCR noise, old English).

## How SYNTH is used (measured on synth_001: 154,674 rows → 95,362 documents, 105.6M tokens)

| SYNTH exercise | Becomes | Per file |
|---|---|---|
| memorization, mcq (English) | **read-to-answer**: passage in the system prompt (40%), in the user message (35%) or as a `search_knowledge` call + numbered result like the app (25%); then question, reasoning in `<think>`, answer | 78,300 |
| ↳ ~10% of those with a year in passage and answer | **counterfactual**: the year is changed everywhere, so the passage beats memory | 1,270 of them |
| ↳ random 6% | **"not in the passage"**: the question with an unrelated passage; the answer says the text doesn't contain it | 6,900 |
| memorization whose answer has numbers or names the passage and question lack | dropped (answers that "know" more than they read) | −35,400 |
| rag | numbered sources, SYNTH's `<ref>` citations rewritten to LSLM's `[n]` | 1,590 |
| maths, math mcq, constrained and creative writing, editing, cooking | plain instructions, no passage | 7,900 |
| other languages (20% of SYNTH) | dropped | |

## Mix

| Phase | Data | Tokens |
|---|---|---|
| Main (whole run) | SYNTH as above (41 files) | ~4.3B |
| | FineWeb-Edu | 0.5B |
| Final 20% (learning-rate decay) | + 8% tool conversations: tool-calling-english-100k (drops its "answer from memory" knowledge_qa examples and its many exact duplicates: only ~1 in 5 rows is unique) and ~28k LSLM conversations (conflict examples left out) | ~39M, seen ~1.6× |

Every document: `<s>` + text in the LSLM chat template + `</s>`. Loss on all tokens.

## When packs disagree

Generated, but **left out of the LSLM 1 run** (user's decision, 2026-12-04): they will be taught later by fine-tuning
on a local machine, which also lets us compare the model before and after. 3,000 "conflict" examples: the same fact appears in two packs with different
values (the second pack is a copy of the real passage with a nearby number or year, or another value of the same
field, under a generic name such as "Travel Guide" or "My notes"). The answer reports both, each with its pack
and citation, and does not pick one silently; in 30% the user then asks "Which one is right?" and the answer says
the packs alone can't tell, suggesting the newer or more trusted source. The app's rule 7 says the same.

## Chat format

ChatML turns (`<|im_start|>role ... <|im_end|>`), reasoning in `<think> ... </think>`,
Hermes-style tool calls (`<tool_call>{"name": ..., "arguments": ...}</tool_call>`, results in `<tool_response>`).
llama.cpp, Ollama, LM Studio and transformers all understand this format; the template ships with the model
(`v1/tokenizer/chat_template.jinja`).

## Tokenizer

SentencePiece BPE, 32,000 pieces, trained on synth_001: byte fallback (any text can be encoded),
digits split one by one (helps arithmetic), no dummy space prefix (so llama.cpp tokenizes exactly as in training;
checked token by token).

## Known limits

* SYNTH's reasoning drafts sometimes recall background facts from memory; they are kept (the reasoning style is
  the valuable part), but only answers are checked against the passage.
* A ~250M model will still remember some facts it reads; the app's rules and the "not in the passage" data
  keep it from answering from them.
