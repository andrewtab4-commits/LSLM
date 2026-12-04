"""LoRA fine-tuning on data from make_train_data.py. Same script on a Mac (MPS) and a PC (CUDA).

    uv run --group train python scripts/train_lora.py --out runs/lora-v1
    python scripts/train_lora.py --out runs/lora-8b --model models/granite-4.2-8b --load_4bit   # 8 GB NVIDIA GPU

Loss is computed only on what the model itself must write (its answers and its own extra
searches), never on the question, the passages or the app's first search. The output layer is
applied only at those positions, which saves several GB of memory on long examples.
Interrupted? Run the same command again: it continues from the last checkpoint.
"""
import argparse
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from app.agent import TOOLS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="models/granite-4.2-3b")
ap.add_argument("--data", default="data/train.jsonl")
ap.add_argument("--eval", default="data/eval.jsonl")
ap.add_argument("--out", default="runs/lora-v1")
ap.add_argument("--epochs", type=float, default=1.0)
ap.add_argument("--accum", type=int, default=8)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--rank", type=int, default=16)
ap.add_argument("--max_len", type=int, default=3072)
ap.add_argument("--save_every", type=int, default=25, help="optimizer steps")
ap.add_argument("--load_4bit", action="store_true")
ap.add_argument("--limit", type=int, default=0)
args = ap.parse_args()
sys.stdout.reconfigure(line_buffering=True)

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(args.model)


def render(msgs, gen=False):
    clean = []
    for m in msgs:
        m = {k: v for k, v in m.items() if k != "train"}
        if m.get("tool_calls"):  # the HF template wants arguments as a dict, llama-server sends a JSON string
            m["tool_calls"] = [{**c, "function": {**c["function"], "arguments": json.loads(c["function"]["arguments"])}}
                               for c in m["tool_calls"]]
        clean.append(m)
    return tok.apply_chat_template(clean, tools=TOOLS, tokenize=False, add_generation_prompt=gen,
                                   enable_thinking=False)


def encode(ex):
    """-> (input_ids, labels) with labels = -100 except on tokens the model must produce."""
    msgs = ex["messages"]
    full = render(msgs)
    spans = []
    for i, m in enumerate(msgs):
        if m["role"] == "assistant" and m.get("train"):
            prefix, through = render(msgs[:i], gen=True), render(msgs[: i + 1])
            if not (full.startswith(prefix) and full.startswith(through)):
                return None
            spans.append((len(prefix), len(through)))
    enc = tok(full, return_offsets_mapping=True, add_special_tokens=False)
    ids = enc["input_ids"]
    labels = [-100] * len(ids)
    for j, (a, b) in enumerate(enc["offset_mapping"]):
        if any(s <= a < e for s, e in spans):
            labels[j] = ids[j]
    if len(ids) > args.max_len or all(x == -100 for x in labels):
        return None
    return ids, labels


def load(path):
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    if args.limit:
        rows = rows[: args.limit]
    out = [e for e in map(encode, rows) if e]
    print(f"{path}: {len(out)}/{len(rows)} examples, {sum(len(i) for i, _ in out) / 1e6:.2f}M tokens, "
          f"{sum(sum(x != -100 for x in lab) for _, lab in out):,} trained tokens")
    return out


train, evals = load(args.data), load(args.eval)[:16]

kw = {"dtype": torch.bfloat16}
if args.load_4bit:
    from transformers import BitsAndBytesConfig
    kw.update(quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                     bnb_4bit_compute_dtype=torch.bfloat16), device_map={"": 0})
base = AutoModelForCausalLM.from_pretrained(args.model, **kw)
if not args.load_4bit:
    base.to(device)
base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
base.enable_input_require_grads()
base.config.use_cache = False
os.makedirs(args.out, exist_ok=True)
state_path = os.path.join(args.out, "state.json")
state = json.load(open(state_path)) if os.path.exists(state_path) else {"step": 0, "seed": 0}
if state["step"] and os.path.exists(os.path.join(args.out, "adapter_config.json")):
    model = PeftModel.from_pretrained(base, args.out, is_trainable=True)
    print(f"continuing from step {state['step']}")
else:
    model = get_peft_model(base, LoraConfig(
        r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
model.print_trainable_parameters()
inner = model.base_model.model  # GraniteForCausalLM
scale = getattr(inner.config, "logits_scaling", 1.0) or 1.0
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
opt_path = os.path.join(args.out, "optimizer.pt")
if state["step"] and os.path.exists(opt_path):
    opt.load_state_dict(torch.load(opt_path, map_location=device))


def loss_of(ids, labels):
    x = torch.tensor([ids], device=inner.device)
    y = torch.tensor(labels[1:], device=inner.device)
    pos = (y != -100).nonzero().squeeze(1)
    h = inner.model(input_ids=x).last_hidden_state[0, :-1]  # hidden state that predicts token t+1
    logits = inner.lm_head(h[pos]).float() / scale
    return F.cross_entropy(logits, y[pos])


@torch.no_grad()
def eval_loss():
    model.eval()
    v = sum(loss_of(i, lab).item() for i, lab in evals) / len(evals)
    model.train()
    return v


total = max(1, int(len(train) * args.epochs) // args.accum)
warm = max(5, total // 20)
lr_at = lambda s: args.lr * min(1.0, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))  # noqa: E731
order = []
for ep in range(math.ceil(args.epochs)):
    o = list(range(len(train)))
    random.Random(state["seed"] + ep).shuffle(o)
    order += o
order = order[: total * args.accum]
log = open(os.path.join(args.out, "log.jsonl"), "a")
print(f"device {device}; {total} optimizer steps of {args.accum} examples; starting at {state['step']}")
if state["step"] == 0:
    e0 = eval_loss()
    print(f"eval loss before training: {e0:.4f}")
    log.write(json.dumps({"step": 0, "eval": e0}) + "\n")

model.train()
t0, toks, run = time.time(), 0, []
for step in range(state["step"], total):
    for g in opt.param_groups:
        g["lr"] = lr_at(step)
    for k in range(args.accum):
        ids, labels = train[order[step * args.accum + k]]
        loss = loss_of(ids, labels) / args.accum
        loss.backward()
        run.append(loss.item() * args.accum)
        toks += len(ids)
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    opt.zero_grad(set_to_none=True)
    if device == "mps":
        torch.mps.empty_cache()
    done = step + 1
    if done % 5 == 0 or done == total:
        dt = time.time() - t0
        eta = (total - done) * dt / max(1, done - state["step"]) / 3600
        print(f"step {done}/{total} loss {sum(run) / len(run):.4f} lr {lr_at(step):.1e} "
              f"{toks / dt:.0f} tok/s, ~{eta:.1f} h left")
        log.write(json.dumps({"step": done, "loss": sum(run) / len(run)}) + "\n")
        log.flush()
        run = []
    if done % args.save_every == 0 or done == total:
        ev = eval_loss()
        model.save_pretrained(args.out)
        torch.save(opt.state_dict(), opt_path)
        json.dump({"step": done, "seed": state["seed"]}, open(state_path, "w"))
        print(f"  saved at step {done}, eval loss {ev:.4f}")
        log.write(json.dumps({"step": done, "eval": ev}) + "\n")
        log.flush()
tok.save_pretrained(args.out)
print("done")
