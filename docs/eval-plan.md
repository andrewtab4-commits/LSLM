# Comparing LSLM with other small models

Code: `scripts/make_eval_sets.py` (questions), `scripts/eval_compare.py` (runs and report).

## The models

| Role | Model | Licence | File |
|---|---|---|---|
| ours | LSLM 1 (~250M, 3.8B tokens of SYNTH + FineWeb-Edu), later + conflicts/web fine-tune | Apache 2.0 | runs/lslm1 |
| same class | Baguettotron (PleIAs, 321M, Nov 2025, 158B tokens of SYNTH) | Apache 2.0 | official `PleIAs/Baguettotron-GGUF`, Q8_0, 344 MB |
| up to 1B | Baguettotron-600M (PleIAs, Jul 2026, SYNTH) | Apache 2.0 | no official GGUF: convert the official weights (1.2 GB) with tools/llama.cpp to Q8_0 |
| optional | Granite 4.0 350M (IBM, Oct 2025), Qwen3.5-0.8B (Feb 2026) | Apache 2.0 | official GGUFs, Q8_0 378 / 834 MB |
| heavyweight | LFM3-1.7B (Liquid AI, Oct 2026), ~7× LSLM 1, made for tools and agents | LFM Open License v1.0: free for us (research, under $10M revenue), not open source; used only as a rival, never shipped | official `LiquidAI/LFM3-1.7B-GGUF`, Q8_0, 1.85 GB |

Baguettotron is the closest possible rival: the same SYNTH data, ~40× more of it, trained to remember facts and
reason in `<think>`. LSLM 1 is trained to read instead. Being comparable to it is already a result.
Baguettotron has no tool calling, so in env/web modes it runs with `--format pleias`: its own RAG format
(question + `**source_n**` passages, the same passages the app's first search gives every model), 4k context,
up to 2048 new tokens for its reasoning.

All run the same way: llama-server, Q8_0, greedy decoding (temperature 0), the app's 5 passages per search and up to 3 searches.
LSLM 1 was trained on texts of up to 2048 tokens; the app's prompt with one search is ~1,350 tokens (median),
with a second search ~2,000-2,400, so LSLM 1 runs with a 3,072-token window (`--ctx 3072`): rare long cases go past
what it was trained on. A longer training context is a to-do for LSLM 2.

## The environment ("our environment")

The app's own system prompt (`SYSTEM` in `app/agent.py`), the `search_knowledge` tool and the packs.
The prompt was written for general models (it ran Granite, an ordinary model, in LSLM beta), so any model with
tool calling can follow it; LSLM 1 was trained on exactly this prompt, so it plays at home.
The app also makes the first search itself and hands the passages to the model, so even a model that never
calls a tool still sees them. `system_prompt_file` in config.json swaps the prompt if a test needs another one.

## Tests

1. **Packs vs memory.** LSLM 1 in its environment against the other models alone (`--mode closed`: a plain
   "helpful assistant" prompt, no packs, no tools, nothing about the data). Sets: popular, facts, maths.
2. **Everyone in our environment** (`--mode env`). Sets: popular, facts, edited, absent, maths, conflict.
3. **Web search** (`--mode web`, Tavily). Set: web (questions about events after the models' training,
   written and checked against sources before the run). Tavily results are cached in `eval/web_cache`,
   so each query is paid once and every model sees the same pages.

Each test: LSLM 1 vs Baguettotron (321M), then vs Baguettotron-600M, then vs LFM3-1.7B (the goal there is to be comparable).

## Question sets (`eval/sets`)

| Set | Questions | Right answer |
|---|---|---|
| popular | 38 well-known facts (findable in the Wikipedia pack) | the fact |
| facts | 100 infobox facts from articles held out of LSLM's training data | the fact |
| edited | 40 held-out facts changed in a separate pack (`eval/packs/eval_edited`, never shown in the app) | the pack's value; the real value counts as "from memory" |
| absent | 30 questions about made-up people and places | "not found" |
| maths | 10 arithmetic questions | the number |
| web | 30 events of May–November 2026 (Nobel Prizes, World Cup, World Series, Booker...), each answer checked on 2026-12-04 against two or more independent sources (listed in the file); packs off, so every fact must come from the web | the fact |
| conflict | 50 populations where two real packs disagree: Simple English Wikipedia vs CIA World Factbook (25 countries) or GeoNames (25 cities); both values are in the first search's passages | both values (one of them = picked a side silently) |

Measured per model: correct answers, made-up answers, honest "not found", answers from memory on edited
facts, citations, tokens per second. `report` writes `eval/report.md` and `eval/answers.html` (all answers
side by side, coloured right / not found / wrong).

## Running

```bash
bash scripts/get_eval_models.sh                 # rivals -> models/eval (~3.4 GB; ask first)
QUICK=3 bash scripts/run_all_evals.sh           # 3 questions per set: checks that every run works
bash scripts/run_all_evals.sh                   # everything, then eval/report.md and eval/answers.html
```

Each model runs in three modes (closed, env, web), LSLM 1 too: its closed score shows how much it remembers
by itself. One run by hand: `uv run python scripts/eval_compare.py run --name NAME --model FILE --mode env`.
`--limit N` runs the first N questions of each set (a quick check); an interrupted run continues where it stopped.

## Packs with real disagreements

`scripts/build_data_packs.py` turns two open sources into packs (`packs/factbook`, `packs/geonames`, off by default):
the CIA World Factbook (public domain, last edition; the CIA closed it in February 2026) and GeoNames cities
with 15,000+ people (CC BY 4.0). Their figures overlap with Wikipedia's but come from other years or counts,
e.g. Japan's population: 126,572,604 (Wikipedia, 2017 census) vs 123,201,945 (Factbook, 2024 estimate).
First check (2026-12-04): LSLM beta, with rule 7 in its prompt, silently picked one value in 4 of 4 conflict questions.
