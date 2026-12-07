"""Format and tokenize training data into uint16 token shards for v1/train.py.

    python -m v1.prepare --out /workspace/tokens \
        --synth /workspace/raw/synth/*.parquet --fineweb /workspace/raw/fineweb/*.parquet --fineweb-tokens 5e8 \
        --tools /workspace/raw/tools/*.jsonl --lslm /workspace/raw/lslm/*.jsonl

Writes OUT/main/train_*.bin and OUT/main/val.bin (SYNTH + FineWeb-Edu) and OUT/anneal/*.bin
(tool-use conversations, used only in the final phase). Every document is <s> text </s>.
Runs one process per input file.
"""
import argparse
import glob
import hashlib
import json
import os
import random
import sys
from multiprocessing import Pool

import numpy as np

TOK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tokenizer", "tokenizer.model")
SP_THREADS = int(os.environ.get("SP_THREADS", "-1"))   # tokenizer threads per process (-1: all)
VAL_EVERY = 200          # one document in 200 goes to the validation set


class Writer:
    def __init__(self, path):
        self.f = open(path, "wb")
        self.n = 0

    def add(self, ids):
        a = np.asarray(ids, dtype=np.uint16)
        a.tofile(self.f)
        self.n += len(a)

    def close(self):
        self.f.close()
        return self.n


def encoder():
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=TOK)
    assert sp.get_piece_size() < 65536
    return sp


def write_docs(docs, out_dir, name, budget=None, val=True):
    sp = encoder()
    tr = Writer(os.path.join(out_dir, f"train_{name}.bin"))
    va = Writer(os.path.join(out_dir, f"val_{name}.bin")) if val else None
    batch, count = [], 0

    def flush():
        nonlocal count
        for ids in sp.encode(batch, num_threads=SP_THREADS):
            count += 1
            w = va if va and count % VAL_EVERY == 0 else tr
            w.add([1] + ids + [2])
        batch.clear()

    for d in docs:
        batch.append(d)
        if len(batch) == 256:
            flush()
            if budget and tr.n >= budget:
                break
    if batch:
        flush()
    n_val = va.close() if va else 0
    return name, tr.close(), n_val, count


def job_synth(args):
    path, out_dir, seed = args
    import pyarrow.parquet as pq
    from v1.data import synth_docs
    stats = {}
    rows = pq.read_table(path).to_pylist()
    name = os.path.splitext(os.path.basename(path))[0]
    res = write_docs(synth_docs(rows, seed, stats), out_dir, name)
    return res + (stats,)


def job_fineweb(args):
    path, out_dir, budget = args
    import pyarrow.parquet as pq
    f = pq.ParquetFile(path)

    def docs():
        for i in range(f.num_row_groups):
            t = f.read_row_group(i, columns=["text", "language"] if "language" in f.schema_arrow.names else ["text"])
            for row in t.to_pylist():
                if row.get("language", "en") == "en" and len(row["text"]) > 200:
                    yield row["text"].strip()

    name = "fineweb_" + os.path.splitext(os.path.basename(path))[0]
    return write_docs(docs(), out_dir, name, budget=budget) + ({},)


def job_jsonl(args):
    path, out_dir, kind, idx = args
    from v1.data import lslm_conversation, tool_conversation
    seen = set()

    def docs():
        with open(path) as f:
            for line in f:
                rec = json.loads(line)
                text = tool_conversation(rec) if kind == "tools" else lslm_conversation(rec)
                if not text:
                    continue
                h = hashlib.md5(text.encode()).digest()
                if h in seen:
                    continue
                seen.add(h)
                yield text

    name = f"{kind}_{idx}_" + os.path.splitext(os.path.basename(path))[0]
    return write_docs(docs(), out_dir, name, val=False) + ({"unique": len(seen)},)


def job_contradictions(args):
    n, out_dir, seed = args
    from v1.data import contradictions
    rng = random.Random(seed)

    def docs():
        yield from contradictions(rng, n)

    return write_docs(docs(), out_dir, "contradictions", val=False) + ({"unique": n},)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--synth", nargs="*", default=[])
    ap.add_argument("--fineweb", nargs="*", default=[])
    ap.add_argument("--fineweb-tokens", type=float, default=5e8, help="FineWeb-Edu tokens in total")
    ap.add_argument("--tools", nargs="*", default=[])
    ap.add_argument("--lslm", nargs="*", default=[])
    ap.add_argument("--contradictions", type=int, default=0, help="number of contradictory fact pairs (stage 1)")
    mem_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    ap.add_argument("--workers", type=int, default=max(1, min(os.cpu_count(), int(mem_gb // 3))),
                    help="parallel files (each SYNTH file needs ~1.6 GB of RAM)")
    args = ap.parse_args()

    main_dir, anneal_dir = os.path.join(args.out, "main"), os.path.join(args.out, "anneal")
    os.makedirs(main_dir, exist_ok=True)
    os.makedirs(anneal_dir, exist_ok=True)
    jobs = [(job_synth, (p, main_dir, i)) for i, p in enumerate(sorted(args.synth))]
    if args.fineweb:
        per_file = int(args.fineweb_tokens / len(args.fineweb)) + 1
        jobs += [(job_fineweb, (p, main_dir, per_file)) for p in sorted(args.fineweb)]
    jobs += [(job_jsonl, (p, anneal_dir, "tools", i)) for i, p in enumerate(args.tools)]
    jobs += [(job_jsonl, (p, anneal_dir, "lslm", i)) for i, p in enumerate(args.lslm)]
    if args.contradictions:
        jobs += [(job_contradictions, (args.contradictions, main_dir, 1234))]

    totals, stats = {}, {}
    with Pool(min(args.workers, max(1, len(jobs)))) as pool:
        for name, n_train, n_val, n_docs, st in pool.imap_unordered(_run, jobs):
            src = name.split("_")[0]
            t = totals.setdefault(src, [0, 0, 0])
            t[0] += n_train; t[1] += n_val; t[2] += n_docs
            for k, v in st.items():
                stats[k] = stats.get(k, 0) + v
            print(f"{name}: {n_train / 1e6:.1f}M train tokens, {n_docs} docs", flush=True)

    vals = sorted(glob.glob(os.path.join(main_dir, "val_*.bin")))
    with open(os.path.join(main_dir, "val.bin"), "wb") as out:
        for v in vals:
            with open(v, "rb") as f:
                out.write(f.read())
            os.remove(v)
    for v in glob.glob(os.path.join(anneal_dir, "val_*.bin")):
        os.remove(v)
    for p in glob.glob(os.path.join(anneal_dir, "train_*.bin")):      # the trainer reads anneal/*.bin
        os.replace(p, os.path.join(anneal_dir, os.path.basename(p)[len("train_"):]))
    summary = {"tokens": {k: {"train": v[0], "val": v[1], "docs": v[2]} for k, v in totals.items()}, "stats": stats}
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


def _run(job):
    fn, a = job
    return fn(a)


if __name__ == "__main__":
    sys.exit(main())
