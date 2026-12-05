"""Fine-tune a trained LSLM 1 on new skills without forgetting the old ones (any NVIDIA GPU, Apple GPU or CPU).

    # on the Mac: turn conversations into tokens (needs sentencepiece + jinja2)
    python -m v1.finetune prepare --out kit/data data/v1/ft/web.jsonl data/v1/lslm/p7/train.jsonl ...
    # anywhere (only torch, numpy, safetensors): train
    python -m v1.finetune train --model kit/model --data kit/data --out kit/result

Training mix: half new examples, half replay of what the model already learned (LSLM's tool conversations,
SYNTH, FineWeb-Edu slices from the GPU run), with a learning rate ten times lower than in pretraining, so the
new skills are added without wiping the old ones. Before and after, it measures the loss on the old data's
validation set and on held-out new examples, and writes both to result/report.json: if the old loss got
clearly worse, the fine-tune hurt. Saves a checkpoint every 10 minutes and continues from it after a restart.
"""
import argparse
import glob
import json
import math
import os
import platform
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))


# ---------------------------------------------------------------- prepare (Mac)
def prepare(args):
    import sentencepiece as spm
    from v1.data import lslm_conversation
    sp = spm.SentencePieceProcessor(model_file=os.path.join(HERE, "tokenizer", "tokenizer.model"))
    os.makedirs(args.out, exist_ok=True)
    docs = []
    for path in args.files:
        with open(path, encoding="utf-8") as f:
            docs += [lslm_conversation(json.loads(line)) for line in f if line.strip()]
    rng = np.random.default_rng(0)
    rng.shuffle(docs)
    n_val = max(1, len(docs) // 20)
    for name, part in (("new_val", docs[:n_val]), ("new_train", docs[n_val:])):
        ids = []
        for row in sp.encode(part):
            ids += [1] + row + [2]
        np.asarray(ids, dtype=np.uint16).tofile(os.path.join(args.out, f"{name}.bin"))
        print(f"{name}: {len(part)} conversations, {len(ids) / 1e6:.1f}M tokens")


# ---------------------------------------------------------------- train (any machine)
class Source:
    def __init__(self, path, seed):
        self.m = np.memmap(path, dtype=np.uint16, mode="r")
        self.rng = np.random.default_rng(seed)

    def batch(self, n, seq):
        import torch
        out = np.empty((n, seq + 1), dtype=np.int64)
        for i in range(n):
            s = self.rng.integers(0, len(self.m) - seq - 1)
            out[i] = self.m[s:s + seq + 1]
        return torch.from_numpy(out)


def keep_awake():
    """Windows: no sleep while training (only for this process; no settings are changed)."""
    if platform.system() == "Windows":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def fmt_time(s):
    return f"{int(s // 3600)} h {int(s % 3600 // 60):02d} min" if s >= 3600 else f"{int(s // 60)} min"


def train(args):
    import torch
    from safetensors.torch import load_file
    from v1.model import LSLM, Config, save_hf

    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if dev == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        print(f"GPU: {torch.cuda.get_device_name(0)}, "
              f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB")
    elif args.require_gpu:
        sys.exit("ERROR: no NVIDIA GPU visible to PyTorch. Check the graphics driver (see README).")
    else:
        print(f"device: {dev} (no NVIDIA GPU: this will be slow)")
    bf16 = dev == "cuda" and torch.cuda.is_bf16_supported()
    if dev == "cuda":
        amp = torch.autocast("cuda", dtype=torch.bfloat16 if bf16 else torch.float16)
    elif dev == "mps":  # Apple GPU: bf16, one sequence at a time, layers recomputed in the backward pass
        amp = torch.autocast("mps", dtype=torch.bfloat16)  # (full 2048-token texts fit in ~7.5 GB, ~460 tok/s on M4)
        args.micro, args.checkpoint = 1, True
    else:
        amp = torch.autocast("cpu", enabled=False)
    keep_awake()

    if args.checkpoint:  # recompute each layer in the backward pass: much less memory, a little slower
        from torch.utils.checkpoint import checkpoint
        from v1.model import Block
        plain = Block.forward
        Block.forward = lambda self, *a: checkpoint(plain, self, *a, use_reentrant=False) if self.training \
            else plain(self, *a)
        print("memory saving on: layers are recomputed during training")
    with open(os.path.join(args.model, "lslm_config.json")) as f:
        cfg = Config(**json.load(f))
    model = LSLM(cfg)
    model.load_state_dict(load_file(os.path.join(args.model, "model.safetensors")), strict=False)
    model.to(dev)
    seq = min(args.seq, cfg.max_seq)

    new = Source(os.path.join(args.data, "new_train.bin"), 1)
    replay = {os.path.basename(p)[:-4]: Source(p, i + 2) for i, p in enumerate(sorted(glob.glob(
        os.path.join(args.data, "replay", "*.bin")))) if not p.endswith("val.bin")}
    weights = {"lslm_0_train": .2, "synth": .2, "fineweb": .1}
    mix = [("new", new, args.new_frac)] + [(k, s, weights.get(k, .1) * (1 - args.new_frac) / .5)
                                           for k, s in replay.items()]
    total_w = sum(w for _, _, w in mix)
    mix = [(k, s, w / total_w) for k, s, w in mix]
    print("mix: " + ", ".join(f"{k} {w:.0%}" for k, _, w in mix))
    val_old = Source(os.path.join(args.data, "replay", "val.bin"), 0) \
        if os.path.exists(os.path.join(args.data, "replay", "val.bin")) else None
    val_new = Source(os.path.join(args.data, "new_val.bin"), 0)
    rng = np.random.default_rng(3)

    new_tokens = len(new.m)
    total = int(args.epochs * new_tokens / args.new_frac)
    step_tokens = args.batch_tokens
    steps = max(1, total // step_tokens)

    decay, no_decay = [], []
    for p in model.parameters():
        (decay if p.dim() >= 2 else no_decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95), eps=1e-8)
    scaler = torch.amp.GradScaler("cuda") if dev == "cuda" and not bf16 else None
    os.makedirs(args.out, exist_ok=True)
    ckpt = os.path.join(args.out, "ckpt.pt")
    step, report = 0, {}
    if os.path.exists(ckpt):
        ck = torch.load(ckpt, map_location=dev)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step, report = ck["step"], ck["report"]
        print(f"continuing from step {step} of {steps}")

    micro = args.micro

    def evaluate(src, n=12):
        if src is None:
            return None
        model.eval()
        losses = []
        with torch.no_grad(), amp:
            for _ in range(n):
                b = src.batch(min(micro, 4), seq).to(dev)
                losses.append(model(b[:, :-1], b[:, 1:]).item())
        model.train()
        return round(sum(losses) / len(losses), 4)

    if not report:
        print("measuring the model before fine-tuning...")
        report["before"] = {"old_data_loss": evaluate(val_old), "new_skills_loss": evaluate(val_new)}
        print(f"  before: old data {report['before']['old_data_loss']}, new skills {report['before']['new_skills_loss']}")
    print(f"{steps} steps x {step_tokens:,} tokens ({total / 1e6:.0f}M tokens; new examples: {new_tokens / 1e6:.1f}M)")

    def lr_at(s):
        if s < args.warmup:
            return args.lr * (s + 1) / args.warmup
        return args.lr * max(0.0, (steps - s) / max(1, steps - args.warmup))

    def save():
        tmp = ckpt + ".tmp"
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "report": report}, tmp)
        os.replace(tmp, ckpt)

    model.train()
    t0, last_save, last_print, done_tokens = time.time(), time.time(), 0, 0
    while step < steps:
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        accum = max(1, step_tokens // (micro * seq))
        try:
            loss_sum = 0.0
            for _ in range(accum):
                r = rng.random()
                for _, src, w in mix:
                    r -= w
                    if r <= 0:
                        break
                b = src.batch(micro, seq).to(dev)
                with amp:
                    loss = model(b[:, :-1], b[:, 1:]) / accum
                (scaler.scale(loss) if scaler else loss).backward()
                loss_sum += loss.item()
        except torch.OutOfMemoryError:
            opt.zero_grad(set_to_none=True)
            if micro == 1:
                sys.exit("ERROR: not enough GPU memory even for one sequence. Close other programs and start again.")
            micro //= 2
            torch.cuda.empty_cache()
            print(f"(not enough GPU memory: now {micro} sequences at a time, same result, a bit slower)")
            continue
        if scaler:
            scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if scaler:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        done_tokens += accum * micro * seq
        now = time.time()
        if now - last_print > 30 or step == steps:
            last_print = now
            speed = done_tokens / (now - t0)
            left = (steps - step) * step_tokens / speed
            print(f"  {100 * step / steps:5.1f}%  step {step}/{steps}  loss {loss_sum:.3f}  "
                  f"{speed:,.0f} tokens/s  about {fmt_time(left)} left", flush=True)
        if now - last_save > 600:
            save()
            last_save = now

    print("measuring the model after fine-tuning...")
    report["after"] = {"old_data_loss": evaluate(val_old), "new_skills_loss": evaluate(val_new)}
    report["steps"], report["tokens"], report["hours"] = steps, steps * step_tokens, round((time.time() - t0) / 3600, 2)
    report["settings"] = {k: v for k, v in vars(args).items() if k not in ("func",)}
    out_model = os.path.join(args.out, "model")
    save_hf(model, out_model)
    for f in os.listdir(args.model):  # tokenizer and chat template travel with the weights
        if f not in ("model.safetensors", "config.json", "lslm_config.json") and os.path.isfile(os.path.join(args.model, f)):
            shutil.copy(os.path.join(args.model, f), out_model)
    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
    os.remove(ckpt) if os.path.exists(ckpt) else None
    b, a = report["before"], report["after"]
    print(f"\n  old data loss:   {b['old_data_loss']} -> {a['old_data_loss']}  (should stay about the same)")
    print(f"  new skills loss: {b['new_skills_loss']} -> {a['new_skills_loss']}  (should go down)")
    print(f"  saved: {out_model}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--out", required=True)
    p.add_argument("files", nargs="+")
    t = sub.add_parser("train")
    t.add_argument("--model", required=True, help="folder with model.safetensors and lslm_config.json")
    t.add_argument("--data", required=True, help="folder with new_train.bin, new_val.bin and replay/*.bin")
    t.add_argument("--out", required=True)
    t.add_argument("--epochs", type=float, default=1.5, help="passes over the new examples")
    t.add_argument("--new-frac", type=float, default=0.5, help="share of new examples in the mix")
    t.add_argument("--lr", type=float, default=2e-4)
    t.add_argument("--warmup", type=int, default=30)
    t.add_argument("--batch-tokens", type=int, default=65536)
    t.add_argument("--micro", type=int, default=4, help="sequences per pass; halves itself if GPU memory runs out")
    t.add_argument("--seq", type=int, default=2048)
    t.add_argument("--require-gpu", action="store_true")
    t.add_argument("--checkpoint", action="store_true", help="save GPU memory by recomputing layers (on by itself on Macs)")
    args = ap.parse_args()
    prepare(args) if args.cmd == "prepare" else train(args)


if __name__ == "__main__":
    main()
