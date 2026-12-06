# LSLM: A Small Language Model That Does Not Memorize Facts

*Draft for arXiv — not yet submitted.*

---

## Abstract

I train a 253M-parameter language model from scratch with a single constraint: it must not store
facts in its weights. Instead, the model learns only language, reasoning, and tool use, while all
factual knowledge lives in swappable on-disk "knowledge packs" — small SQLite full-text indexes that
the model searches and cites. On a 298-question evaluation, the model answers 0% correctly when the
packs are removed (it has memorized almost nothing) and 70% when they are present, beating a 600M
baseline (1%) and a 321M baseline (56%) in the same environment and trailing only a 1.7B model
(94%). When a fact is deliberately changed inside a pack, the model reports the pack's value 90% of
the time instead of falling back to memory. I argue that separating skills (in the weights) from
knowledge (in the packs) yields a model that does not go stale, cannot hallucinate facts it never
retrieved, and needs far less memory than an equivalent model that memorizes the world. Training
cost about $30 on a single H100.

---

## 1. Introduction

Most language models store the world in their weights, which is why they need billions of
parameters and still hallucinate. LSLM (Logical Small Language Model) inverts this: the model stays
small and learns only what a model is good at — understanding a question, reasoning, and answering
in clear English — while facts live outside it, in swappable knowledge packs on disk.

I use the term **Logical Small Language Model (LSLM)** for the *class* of models trained to have
no factual knowledge in their weights and instead read facts from swappable external stores, citing
every source. This paper describes the first instance of the class. If the approach holds as it
scales, "LSLM" may come to name the class itself — the way "RAG" names a technique and "LLM" names
a family — rather than a single model.

This is not retrieval-augmented generation (RAG). RAG adds retrieval *on top of* a model that
already knows the world; LSLM is trained so the model does not know the world at all and must look
it up. The distinction is measurable: LSLM answers 0% correctly with the packs removed.

## 2. Method

### 2.1 Model

A decoder-only transformer with 252,968,960 parameters (tied embeddings): 20 layers, hidden size
1024, 16 attention heads / 8 KV heads (GQA), SwiGLU MLP with intermediate size 2560, RMSNorm, RoPE,
context 2048, a 32k SentencePiece BPE vocabulary. Trained from scratch on ~3.8B tokens (~15
tokens/parameter) on a single H100 NVL in about 8 hours (~$30).

### 2.2 Knowledge packs

A pack is a folder containing `pack.json` (metadata) and `pack.sqlite` (documents, chunks, aliases,
and an FTS5 full-text index). Packs are opened read-only and searched on disk, so a pack of any
size costs almost no RAM. Several packs can be enabled at once. Swapping a pack changes the model's
knowledge without retraining.

### 2.3 Training data

The training signal is behavioral, not architectural. The corpus is built so that in nearly every
example the source passage appears *before* the answer (in the system message, the user message, or
a tool result), so the model learns to take facts from the text rather than from memory. Key
ingredients:

- **Counterfactuals (~10%):** a fact in the passage is deliberately changed (e.g. a year), and the
  correct answer is the passage's value, even when it contradicts what the model might "know".
- **Abstention (~6%):** the question has no answer in the passage, and the correct response is to
  say "not found" rather than guess.
- **Grounding filter:** examples whose answer contains numbers or names absent from both the
  passage and the question are discarded, so the model is never rewarded for filling in from memory.
- **Tool-use dialogues:** the model is taught to call `search_knowledge`, read the retrieved
  passages, and answer with `[n]` citations.

## 3. Evaluation

298 questions across seven sets, in three modes: **closed** (model alone), **env** (its prompt,
search tool, and packs), and **web** (env plus live web search). Compared against three open models:
baguettotron (321M), bag-600m (600M), and lfm3-1.7b (1.7B).

| model | closed | env | web |
|---|---|---|---|
| lfm3-1.7b | 48% | 94% | 97% |
| **LSLM 1 (253M)** | **0%** | **70%** | **53%** |
| baguettotron (321M) | 34% | 56% | 100% |
| bag-600m (600M) | 38% | 1% | 0% |

The headline result: alone, LSLM 1 answers 0% correctly — it has almost no facts memorized. Inside
its environment it reaches 70%, beating the 600M and 321M baselines and trailing only the 1.7B
model. One comparison makes the idea clearest: **LSLM 1 (253M) with packs scores 70%, while
lfm3-1.7b without packs scores 48%** — a model 6.7× smaller, given the packs, outdoes a much larger
model relying on memory alone.

Per-set results in the environment: facts from unseen articles 92%, pack value overrides memory
90%, made-up subject → "not found" 87%, well-known facts 79%, two packs disagree → report both 6%,
arithmetic 0%.

## 4. Discussion

**What this shows.** A model can be trained to have almost no factual knowledge in its weights and
still be useful, provided the facts live in a retrievable store it is trained to trust. The
"honesty" is not a prompt instruction but a property of the training distribution: the model was
never rewarded for answering from memory.

**Why it matters.** (1) The model does not go stale — update the pack, not the weights. (2) It
cannot hallucinate a fact it never retrieved, because it has almost nothing to retrieve from.
(3) Because the weights stay small while knowledge lives on disk, the same skills and knowledge
need far less RAM/VRAM than a model that memorizes everything. (4) For labs, it removes the endless
question of what to bake into the weights and what to leave out.

**Limitations.** Arithmetic is near zero (a calculator/formal tool is future work); reporting both
sides when two packs disagree is weak (6%); web search reaches 53%. The model is a prototype trained
on only ~15 tokens/parameter, so its language is rough. Scaling to 500M with ~100 tokens/parameter
is the planned next step.

## 5. Related work

- **RETRO** (DeepMind) and **Atlas** (Meta): retrieval-enhanced transformers with an external
  document store — the same idea of knowledge outside the weights, but large research models, not a
  small local assistant with user-swappable packs.
- **Pleias-RAG** (arXiv:2504.18225): small RAG models that quote sources; the closest in spirit, but
  retrieval-augmented (facts partly in weights) rather than trained to have none.
- **RAG stacks** (LangChain, LlamaIndex): retrieval on top of a model that still memorizes.
- **TabPFN**: a foundation model for tabular data that skips per-task training — the same philosophy
  (separate the fixed from the changing), a different domain.
- **kNN-LM, REALM**: earlier work on augmenting a language model with an external store.

In one line: the others add retrieval *to* a model that already knows the world; LSLM trains a model
that *doesn't* know the world and must look it up.

## 6. Conclusion

I trained a small model that does not memorize facts and instead reads them from swappable on-disk
packs, citing every source. The result is a model that is honest by construction, does not go stale,
and needs far less memory than an equivalent memorizing model. I release the weights, GGUF, and
code, and plan to scale the approach to 500M parameters.

## Acknowledgments

The ideas, decisions, and funding are the author's own. The implementation would not have been
possible without an AI assistant, which handled the architecture, code, and debugging. The project
was built with Claude; when that assistant was, at one point, banned mid-project, the work moved to
DeepSeek and survived the transition — as did the author.

---

*Code: https://github.com/andrewtab4-commits/LSLM · Model: https://huggingface.co/NoMusic/LSLM-1*
