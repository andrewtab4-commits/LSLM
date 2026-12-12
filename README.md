# LSLM — Logical Small Language Model

<img src="assets/lslm.png" width="120" align="right" alt="LSLM icon">

**LSLM is a logical small language model: it reasons and talks, but looks facts up in swappable
on-disk knowledge packs instead of memorizing them.** Runs locally on macOS, Windows and Linux.

Most language models are large because they store the whole world in their weights. LSLM asks a
different question: how small can a model be, if it is not required to know anything? The answer:
remove the knowledge from the weights, keep only language and reasoning, and move the facts to
**knowledge packs** — ordinary folders on your disk that you can add, swap or combine. Wikipedia
today; a medical handbook, a survival guide or your own notes tomorrow.

The packs are a consequence, not the point. The point is a model freed from memorization that can
stay small while its language and reasoning grow with scale — not a "smart search engine", but a
brilliant assistant that knows nothing and can do everything.

When a question needs a fact, LSLM searches the enabled packs, reads what it found and answers
from it, citing a source for every claim. If the packs don't have the answer, it says so instead
of guessing. Change the pack and the answers change with it: the model trusts the pack, not its memory.

### Why

* **Knowledge you control.** Update, check or replace it without retraining the model.
* **Honest answers.** Every fact leads back to a source. No source, no claim.
* **Small and local.** Runs offline on an ordinary laptop. Packs are searched on disk,
  so even large ones barely use memory (the whole app needs about 3 GB of RAM).

### Who this is for

The idea is bigger than "swappable knowledge packs". It means the model's knowledge is **not in its
weights**, and that changes what a model can be for everyone:

* **For business** — the model's knowledge never goes stale. Update the pack (new market data, new
  policies, new docs), not the model. No retraining, no waiting.
* **For everyday users** — one small model can become anything: swap the pack and the same weights
  become an encyclopedia, a medical reference, a coding assistant or your own notes.
* **For AI labs** — no more endless research into *what to bake into the weights and what to leave
  out*. Separate the two cleanly: skills in the weights, knowledge in the packs.
* **For hardware** — because the weights stay small while the knowledge lives on disk, the same set
  of skills and knowledge needs **far less RAM/VRAM** than an equivalent model that memorizes it all.

### Status and roadmap

| Version | Model | State |
|---|---|---|
| LSLM beta | IBM Granite 4.2 3B (Apache 2.0), fine-tuned with the LSLM adapter ([NoMusic/LSLM-beta](https://huggingface.co/NoMusic/LSLM-beta)) | works now |
| **LSLM 1** | LSLM's own model, ~253M parameters, trained from scratch to read, reason and answer from the text it is given, not to memorize facts ([NoMusic/LSLM-1](https://huggingface.co/NoMusic/LSLM-1)) | **this release** |
| **LSLM 2** | own model, ~500M parameters | next |
| **LSLM 3** | own model, ~1B parameters | later: needs far more compute, so it will depend on funding and donations |
| **LSLM 4** | own model, ~3B parameters, many languages | the long-term goal |

LSLM 1 replaces the Granite beta: a ~253M model trained from scratch for this exact task. Alone it
memorizes almost nothing (0% on held-out facts); inside LSLM's environment — with the search tool and
the knowledge packs — it answers 70% correctly, beating a 600M baseline (1%) and a 321M baseline
(56%). One comparison makes the idea clearest: **LSLM 1 (253M) *with* its packs scores 70%, while
a 1.7B model *without* packs scores 48%** — a model 6.7× smaller, given the packs, outdoes a much
larger model relying on memory alone. The earlier beta (Granite + adapter) raised correct answers
from 72% to 92% on 150 held-out questions; LSLM 1 keeps the same app and packs, with its own model.

The closest published work is **KLLMs** (arXiv:2607.12831) — "knowledgeless" models pretrained with
named entities anonymized. The difference: KLLMs remove knowledge by anonymizing entities and offer
no runtime way to put it back; LSLM removes it behaviorally (counterfactuals + grounding filter) and
puts it back through **swappable packs**, which is the whole point.

### Support

LSLM is funded by one person out of pocket. If you find it useful, you can help fund the next
versions (LSLM 2 and LSLM 3 need rented GPUs): **[lslm.netlify.app](https://lslm.netlify.app)**.

**Have compute to spare?** If you can provide compute — rented GPUs (H100, 5090, or anything
modern), spare GPU time, or a donation toward the next training run — please get in touch:
**[andrei.no.music@proton.me](mailto:andrei.no.music@proton.me)**.

## Install

You need [git](https://git-scm.com/downloads) and about 4 GB of free space.

macOS / Linux:

```bash
git clone https://github.com/andrewtab4-commits/LSLM.git
cd LSLM
./install.sh
```

Windows: `git clone https://github.com/andrewtab4-commits/LSLM.git`, then double-click `install.bat` in the LSLM folder.

The installer asks before each download and shows its size: [uv](https://docs.astral.sh/uv/) (sets up Python),
llama.cpp (runs the model), the model (~270 MB) and the Simple English Wikipedia pack
(built on your computer from the Wikipedia dump). Then it puts an LSLM icon on your desktop.
If it stops (no internet, Ctrl+C), run it again: it continues where it left off.
`--yes` answers every question, `--cpu` installs llama.cpp without GPU support.

## How it works

```
question ──► model ──► search_knowledge("keywords") ──► packs (SQLite full-text, on disk)
                ▲                                              │
                └──────────── numbered passages ◄──────────────┘
model ──► answer with [1][2] citations ──► web page (sources open the passage and the article)
```

* `app/packs.py` — pack format and search (SQLite FTS5/BM25, plus a boost for articles named in the question). A pack is read from disk on demand, so its size barely affects RAM.
* `app/agent.py` — the loop: tool call → search → passages → answer. Rules for the model are in `SYSTEM`.
* `app/llm.py` — starts `llama-server` and talks to its OpenAI-style API (streaming, tool calls).
* `app/server.py`, `app/web/index.html` — the local web app (Python standard library only).
* `run.py` — starts everything. Settings: `config.json` (optional, see `config.example.json`).
* `scripts/build_wiki_pack.py` — turns a Wikipedia dump into a pack.
* `scripts/download_model.py`, `scripts/probe_lora.py` — base model download and a LoRA fine-tuning check.

## Run

```bash
uv sync
uv run python run.py
```
Opens http://127.0.0.1:8765. Needs `models/lslm1-Q8_0.gguf`, a `llama-server` binary
(in `tools/llama.cpp/bin/…` or on PATH) and at least one pack in `packs/`.

Desktop icon (macOS, Windows, Linux):

```bash
uv run python scripts/install_shortcut.py           # --remove takes it away
```
Clicking the icon starts LSLM and opens it in the browser; clicking again only reopens the page.
The page's **Quit LSLM** button stops it (on macOS, quitting LSLM from the Dock does too).
Run the script again if you move the LSLM folder. Icons are built from `assets/icon-drawing.jpg`
by `scripts/make_icons.py` (macOS only; the results are kept in `assets/`).

## Knowledge packs

```
packs/<id>/pack.json    name, licence, source, counts
packs/<id>/pack.sqlite  docs, chunks, redirects, full-text index
```

Build the Simple English Wikipedia pack (dump ≈ 390 MB, pack ≈ 640 MB, ~2 minutes):
```bash
curl -L -o data_raw/simplewiki.xml.bz2 https://dumps.wikimedia.org/simplewiki/latest/simplewiki-latest-pages-articles-multistream.xml.bz2
uv run python scripts/build_wiki_pack.py data_raw/simplewiki.xml.bz2 --id simplewiki --name "Simple English Wikipedia" --wiki https://simple.wikipedia.org
```
The same script works for full English Wikipedia (`enwiki`) and other language editions.
Wikipedia text is CC BY-SA 4.0; every answer links to the article it came from.

## Measured on a MacBook Air M4, 16 GB

| | |
|---|---|
| Chat (LSLM 1 Q8_0, llama.cpp, Metal) | ~360 tokens/s |
| Chat (Granite 3B Q4_K_M, llama.cpp, Metal) | ~37–41 tokens/s, answers in 2–10 s |
| Search in Simple English Wikipedia (264k articles, 721k passages) | 1–20 ms |
| Pack build from the dump | ~2 min |
| Trusts an altered pack over its own memory | 90% |
| LSLM 1 in its environment, 298 held-out questions | 70% correct |
| LSLM adapter (beta), 150 held-out questions: correct answers, base → tuned | 72% → 92% |

## Training (for developers)

The training tools need PyTorch and are kept apart from the app: `uv run --group train python scripts/…`.

* `scripts/make_train_data.py` — builds pack-grounded training conversations from a pack.
* `scripts/train_lora.py` — LoRA fine-tuning (PyTorch, works on Apple Silicon and NVIDIA).
* `scripts/export_lora.py` — converts the adapter to GGUF for llama.cpp.
* `scripts/eval_lora.py` — compares the base model and the tuned one on held-out questions.

## Licence

LSLM's code is released under the Apache License 2.0 (see `LICENSE`).
LSLM 1 weights are Apache 2.0. llama.cpp is MIT. Wikipedia text is CC BY-SA 4.0.
