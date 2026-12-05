"""Try a trained LSLM 1 checkpoint on a few fixed conversations (greedy decoding).

    uv run --group train python -m v1.sample runs/v1-test/final
"""
import json
import os
import sys

import sentencepiece as spm
import torch
from safetensors.torch import load_file

from v1.data import SEARCH_TOOL, render
from v1.model import LSLM, Config

PASSAGE = ("Lake Baikal is a rift lake in Siberia, Russia. It is the deepest lake in the world, with a maximum depth "
           "of 1,642 metres, and contains about 22 to 23 percent of the world's fresh surface water.")
CASES = [
    ("read", [{"role": "system", "content": "Answer the user's question using only the passage below. If the passage "
               "does not contain the answer, say so.\n\nPassage (Lake Baikal):\n" + PASSAGE},
              {"role": "user", "content": "How deep is Lake Baikal?"}], None),
    ("not in passage", [{"role": "system", "content": "Answer the user's question using only the passage below.\n\n"
                         "Passage (Lake Baikal):\n" + PASSAGE},
                        {"role": "user", "content": "Who wrote the novel War and Peace?"}], None),
    ("tool call", [{"role": "system", "content": "You are LSLM. Facts come only from the search_knowledge tool."},
                   {"role": "user", "content": "What is the capital of Australia?"}], [SEARCH_TOOL]),
    ("maths", [{"role": "user", "content": "A box holds 12 eggs. How many eggs are in 7 boxes?"}], None),
]


def main(path, max_new=200):
    with open(os.path.join(path, "lslm_config.json")) as f:
        cfg = Config(**json.load(f))
    model = LSLM(cfg)
    model.load_state_dict(load_file(os.path.join(path, "model.safetensors")), strict=False)
    model.eval()
    tok_path = os.path.join(path, "tokenizer.model")
    sp = spm.SentencePieceProcessor(model_file=tok_path if os.path.exists(tok_path) else "v1/tokenizer/tokenizer.model")
    stop = {sp.piece_to_id("<|im_end|>"), 2}
    for name, msgs, tools in CASES:
        prompt = render(msgs, tools) + "<|im_start|>assistant\n"
        ids = torch.tensor([[1] + sp.encode(prompt)])
        out = model.generate(ids, max_new=max_new, stop=stop)[0, ids.size(1):].tolist()
        print(f"=== {name}\n{sp.decode(out)}\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
