"""Can this machine fine-tune the model with LoRA? Measures memory and speed on a few real steps.

    uv run --group train python scripts/probe_lora.py --model models/granite-4.2-3b --seq 1024 --steps 6

Works the same on a Mac (MPS) and on a PC with NVIDIA (CUDA); on CUDA add --load_4bit
to train on 4-bit weights (QLoRA, needs bitsandbytes) when the GPU has little memory.
"""
import argparse
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="models/granite-4.2-3b")
ap.add_argument("--seq", type=int, default=1024)
ap.add_argument("--batch", type=int, default=1)
ap.add_argument("--steps", type=int, default=6)
ap.add_argument("--rank", type=int, default=16)
ap.add_argument("--load_4bit", action="store_true")
ap.add_argument("--no_generate", action="store_true")
ap.add_argument("--save", default=None, help="save the LoRA adapter here")
args = ap.parse_args()

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(args.model)
kw = {"dtype": torch.bfloat16}
if args.load_4bit:
    from transformers import BitsAndBytesConfig
    kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                   bnb_4bit_compute_dtype=torch.bfloat16)
    kw["device_map"] = {"": 0}
t0 = time.time()
model = AutoModelForCausalLM.from_pretrained(args.model, **kw)
if not args.load_4bit:
    model.to(device)
print(f"device {device}, loaded in {time.time() - t0:.0f}s, params {model.num_parameters() / 1e9:.2f}B")


def mem():
    if device == "mps":
        return torch.mps.driver_allocated_memory() / 2**30
    if device == "cuda":
        return torch.cuda.max_memory_allocated() / 2**30
    return 0.0


# 1) does the untouched model talk?
if not args.no_generate:
    msgs = [{"role": "user", "content": "In two sentences: why is the sky blue?"}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True,
                                  enable_thinking=False)["input_ids"].to(model.device)
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=80, do_sample=False)
    n = out.shape[1] - ids.shape[1]
    print(f"generate: {n / (time.time() - t0):.1f} tok/s\n  {tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)!r}")

# 2) LoRA training steps
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()
model.config.use_cache = False
lcfg = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.0, task_type="CAUSAL_LM",
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
model = get_peft_model(model, lcfg)
model.print_trainable_parameters()
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)

text = ("The knowledge pack says the river is 412 km long. " * 400)
ids = tok(text, return_tensors="pt").input_ids[:, : args.seq].repeat(args.batch, 1).to(model.device)
model.train()
times = []
for step in range(args.steps):
    t0 = time.time()
    loss = model(input_ids=ids, labels=ids).loss
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()
    dt = time.time() - t0
    times.append(dt)
    print(f"step {step}: loss {loss.item():.3f}, {dt:.1f}s, {ids.numel() / dt:.0f} tok/s, memory {mem():.1f} GB")
steady = times[2:] or times
print(f"steady speed: {ids.numel() * len(steady) / sum(steady):.0f} tok/s at seq {args.seq}, batch {args.batch}")
if args.save:
    model.save_pretrained(args.save)
    tok.save_pretrained(args.save)
    print("adapter saved to", args.save)
