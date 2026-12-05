"""Train LSLM's English tokenizer: SentencePiece BPE, 32k pieces, byte fallback, digits split one by one.

    uv run --group train python -m v1.tokenizer_train data/synth/synth_001.parquet

Writes v1/tokenizer/tokenizer.model plus the Hugging Face files (tokenizer_config.json, special_tokens_map.json),
so a trained model directory loads in transformers and converts to GGUF (llama.cpp reads tokenizer.model).
"""
import json
import os
import sys
import tempfile

import pyarrow.parquet as pq
import sentencepiece as spm

from v1.data import synth_docs

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tokenizer")
SPECIAL = ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>",
           "<tool_response>", "</tool_response>", "<|pad|>"]
VOCAB = 32000


def main(paths):
    with tempfile.TemporaryDirectory() as tmp:
        corpus = os.path.join(tmp, "corpus.txt")
        n = 0
        with open(corpus, "w") as f:
            for i, p in enumerate(paths):
                for doc in synth_docs(pq.read_table(p).to_pylist(), seed=i):
                    f.write(doc.replace("\r", "") + "\n")
                    n += 1
        print(f"{n} documents, {os.path.getsize(corpus) / 1e6:.0f} MB of text")
        spm.SentencePieceTrainer.train(
            input=corpus, model_prefix=os.path.join(OUT, "tokenizer"), model_type="bpe", vocab_size=VOCAB,
            character_coverage=0.9999, byte_fallback=True, split_digits=True, allow_whitespace_only_pieces=True,
            remove_extra_whitespaces=False, normalization_rule_name="identity", add_dummy_prefix=False,
            user_defined_symbols=SPECIAL, unk_id=0, bos_id=1, eos_id=2, pad_id=-1,
            input_sentence_size=4_000_000, shuffle_input_sentence=True, max_sentence_length=8192,
            num_threads=os.cpu_count(), train_extremely_large_corpus=False)
    os.remove(os.path.join(OUT, "tokenizer.vocab"))
    with open(os.path.join(OUT, "chat_template.jinja")) as f:
        template = f.read()
    sp = spm.SentencePieceProcessor(model_file=os.path.join(OUT, "tokenizer.model"))
    added = {str(sp.piece_to_id(t)): {"content": t, "lstrip": False, "rstrip": False, "normalized": False,
                                       "single_word": False, "special": t in ("<|im_start|>", "<|im_end|>", "<|pad|>")}
             for t in SPECIAL}
    cfg = {"tokenizer_class": "LlamaTokenizer", "model_max_length": 2048, "add_bos_token": True,
           "add_eos_token": False, "legacy": False, "add_prefix_space": False, "clean_up_tokenization_spaces": False,
           "bos_token": "<s>", "eos_token": "<|im_end|>", "unk_token": "<unk>", "pad_token": "<|pad|>",
           "added_tokens_decoder": added, "chat_template": template}
    with open(os.path.join(OUT, "tokenizer_config.json"), "w") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    with open(os.path.join(OUT, "special_tokens_map.json"), "w") as f:
        json.dump({"bos_token": "<s>", "eos_token": "<|im_end|>", "unk_token": "<unk>", "pad_token": "<|pad|>"}, f, indent=2)
    with open(os.path.join(OUT, "generation_config.json"), "w") as f:
        json.dump({"bos_token_id": 1, "eos_token_id": [sp.piece_to_id("<|im_end|>"), 2], "pad_token_id":
                   sp.piece_to_id("<|pad|>")}, f, indent=2)
    print("ids:", {t: sp.piece_to_id(t) for t in SPECIAL})


if __name__ == "__main__":
    main(sys.argv[1:])
