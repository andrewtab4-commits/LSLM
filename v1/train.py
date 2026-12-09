"""Train LSLM 1 from scratch on token shards written by v1/prepare.py.

    # laptop check (Apple GPU or CPU), a few minutes:
    uv run --group train python -m v1.train --preset test-20m --data data/v1/tokens --out runs/v1-test \
        --tokens 20e6 --batch-tokens 32768 --micro 8 --seq 1024
    # the real run on one H100 (see cloud/README.md):
    python -m v1.train --preset lslm1-250m --data /workspace/tokens --out /workspace/run --tokens 5e9

Data: --data DIR holds train_*.bin (uint16 tokens) and val.bin. --anneal DIR (optional) is mixed in,
with weight --anneal-weight, only during the final learning-rate decay. The run saves a checkpoint every
--ckpt-min minutes and continues from it when restarted with the same --out.
"""
import argparse
import glob
import json
import math
import os
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

from v1.model import LSLM, PRESETS, save_hf


class AdamW_bf16(torch.optim.AdamW):
    """AdamW that stores the two moments (exp_avg, exp_avg_sq) in bfloat16 to halve optimizer
    memory, while keeping fp32 master weights (the params stay fp32). Moment updates are done in
    fp32 then rounded to bf16, so quality is essentially unchanged — unlike a full fp8 optimizer.
    """

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            lr = group["lr"]
            wd = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("AdamW_bf16 does not support sparse gradients")
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p, dtype=torch.bfloat16)
                    state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.bfloat16)
                exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
                state["step"] += 1
                step = state["step"]
                # decoupled weight decay on the fp32 param
                if wd != 0:
                    p.mul_(1 - lr * wd)
                # update moments in fp32, store in bf16
                exp_avg_f = exp_avg.float()
                exp_avg_sq_f = exp_avg_sq.float()
                exp_avg_f.mul_(beta1).add_(grad, alpha=1 - beta1)
                exp_avg_sq_f.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                exp_avg.copy_(exp_avg_f)
                exp_avg_sq.copy_(exp_avg_sq_f)
                bias1 = 1 - beta1 ** step
                bias2 = 1 - beta2 ** step
                denom = (exp_avg_sq_f.sqrt() / math.sqrt(bias2)).add_(eps)
                step_size = lr / bias1
                p.addcdiv_(exp_avg_f, denom, value=-step_size)
        return loss


class Shards:
    """Random windows of seq+1 tokens from memory-mapped uint16 files."""

    def __init__(self, paths, seed):
        self.maps = [np.memmap(p, dtype=np.uint16, mode="r") for p in paths]
        sizes = np.array([len(m) for m in self.maps], dtype=np.float64)
        self.p = sizes / sizes.sum()
        self.total = int(sizes.sum())
        self.rng = np.random.default_rng(seed)

    def batch(self, n, seq):
        out = np.empty((n, seq + 1), dtype=np.int64)
        which = self.rng.choice(len(self.maps), size=n, p=self.p)
        for i, w in enumerate(which):
            m = self.maps[w]
            s = self.rng.integers(0, len(m) - seq - 1)
            out[i] = m[s:s + seq + 1]
        return torch.from_numpy(out)


def lr_at(step, total, peak, warmup, decay_frac):
    """Warmup, then constant, then linear decay to zero over the last decay_frac of the run (WSD)."""
    decay_start = int(total * (1 - decay_frac))
    if step < warmup:
        return peak * (step + 1) / warmup
    if step < decay_start:
        return peak
    return peak * max(0.0, (total - step) / max(1, total - decay_start))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="lslm1-250m", choices=PRESETS)
    ap.add_argument("--data", required=True)
    ap.add_argument("--anneal", default=None)
    ap.add_argument("--anneal-weight", type=float, default=0.3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", type=float, default=5e9, help="training tokens in total")
    ap.add_argument("--batch-tokens", type=int, default=524288, help="tokens per optimizer step")
    ap.add_argument("--micro", type=int, default=16, help="sequences per forward pass")
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--decay-frac", type=float, default=0.2)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--ckpt-min", type=float, default=30)
    ap.add_argument("--max-hours", type=float, default=11, help="stop (and save) after this long")
    ap.add_argument("--price", type=float, default=0.0, help="GPU price per hour, for the cost estimate")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--opt-dtype", default="fp32", choices=["fp32", "bf16"],
                    help="optimizer state precision; bf16 halves Adam memory with negligible quality loss")
    ap.add_argument("--fp8", action="store_true", help="FP8 matmuls via torchao (needs torchao installed)")
    ap.add_argument("--tokenizer", default="v1/tokenizer")
    ap.add_argument("--ddp", action="store_true", help="use torch.distributed (launch with torchrun)")
    args = ap.parse_args()

    # --- distributed setup (DDP) ---
    ddp = args.ddp and "RANK" in os.environ
    if ddp:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        world = dist.get_world_size()
        torch.cuda.set_device(rank)
        dev = f"cuda:{rank}"
    else:
        rank, world = 0, 1
        dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    is_main = rank == 0

    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(1234 + rank)
    if dev.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if dev.startswith("cuda") else torch.autocast("cpu", enabled=False)
    use_fp8 = args.fp8 and dev.startswith("cuda")

    cfg = PRESETS[args.preset]
    cfg.max_seq = max(cfg.max_seq, args.seq)
    model = LSLM(cfg).to(dev)
    n_params = model.n_params()
    tokens_per_step = args.batch_tokens
    accum = max(1, tokens_per_step // (args.micro * args.seq))
    tokens_per_step = accum * args.micro * args.seq
    total_steps = int(args.tokens // tokens_per_step)

    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (decay if p.dim() >= 2 else no_decay).append(p)

    if use_fp8:
        from torchao.float8 import convert_to_float8_training
        convert_to_float8_training(model, module_filter_fn=lambda m, fqn: isinstance(m, nn.Linear)
                                   and m.in_features % 16 == 0 and m.out_features % 16 == 0)

    opt_cls = AdamW_bf16 if (args.opt_dtype == "bf16" and dev.startswith("cuda")) else torch.optim.AdamW
    opt = opt_cls([{"params": decay, "weight_decay": args.wd}, {"params": no_decay, "weight_decay": 0.0}],
                  lr=args.lr, betas=(0.9, 0.95), eps=1e-8, fused=(dev.startswith("cuda") and opt_cls is torch.optim.AdamW))

    ckpt_path = os.path.join(args.out, "ckpt.pt")
    step = 0
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=dev)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
        if is_main:
            print(f"resumed at step {step}")

    fwd = torch.compile(model) if dev.startswith("cuda") and not args.no_compile else model
    if ddp:
        fwd = DDP(fwd, device_ids=[rank])
    train = Shards(sorted(glob.glob(os.path.join(args.data, "train_*.bin"))), seed=step + 1 + rank)
    val = Shards([os.path.join(args.data, "val.bin")], seed=0)
    anneal = Shards(sorted(glob.glob(os.path.join(args.anneal, "*.bin"))), seed=step + 2 + rank) if args.anneal else None
    decay_start = int(total_steps * (1 - args.decay_frac))

    if is_main:
        print(f"device {dev} | rank {rank}/{world} | params {n_params / 1e6:.1f}M | {total_steps} steps x {tokens_per_step} tokens "
              f"(micro {args.micro} x seq {args.seq} x accum {accum}) | train data {train.total / 1e9:.2f}B tokens")
        with open(os.path.join(args.out, "args.json"), "w") as f:
            json.dump(vars(args) | {"params": n_params, "total_steps": total_steps, "world": world}, f, indent=2)

    def evaluate(n=20):
        model.eval()
        losses = []
        with torch.no_grad(), amp:
            for _ in range(n):
                b = val.batch(args.micro, args.seq).to(dev)
                losses.append(fwd(b[:, :-1], b[:, 1:]).item())
        model.train()
        return sum(losses) / len(losses)

    def save(final=False):
        if not is_main:
            return
        tmp = ckpt_path + ".tmp"
        sd = fwd.module.state_dict() if ddp else model.state_dict()
        torch.save({"model": sd, "opt": opt.state_dict(), "step": step}, tmp)
        os.replace(tmp, ckpt_path)
        if final:
            save_hf(fwd.module if ddp else model, os.path.join(args.out, "final"))

    log = open(os.path.join(args.out, "log.jsonl"), "a") if is_main else None
    t_start = t_last = time.time()
    last_ckpt = time.time()
    tok_since = 0
    model.train()
    while step < total_steps:
        if step == decay_start and not os.path.exists(os.path.join(args.out, "predecay")):
            # the last point before the learning rate falls: training can later continue from here with more data
            save()
            save_hf(fwd.module if ddp else model, os.path.join(args.out, "predecay"))
            if is_main:
                print(f"saved the pre-decay model at step {step}", flush=True)
        lr = lr_at(step, total_steps, args.lr, args.warmup, args.decay_frac)
        for g in opt.param_groups:
            g["lr"] = lr
        loss_sum = 0.0
        for _ in range(accum):
            src = anneal if anneal and step >= decay_start and train.rng.random() < args.anneal_weight else train
            b = src.batch(args.micro, args.seq).to(dev, non_blocking=True)
            with amp:
                loss = fwd(b[:, :-1], b[:, 1:]) / accum
            loss.backward()
            loss_sum += loss.item()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        tok_since += tokens_per_step

        if is_main and (step % 10 == 0 or step == total_steps):
            now = time.time()
            tps = tok_since / (now - t_last)
            t_last, tok_since = now, 0
            hours_left = (total_steps - step) * tokens_per_step / tps / 3600
            flops = 6 * n_params * tps + 12 * cfg.n_layers * cfg.dim * args.seq * tps
            rec = {"step": step, "loss": round(loss_sum, 4), "lr": lr, "gnorm": round(gnorm, 3),
                   "tok_s": int(tps), "tflops": round(flops / 1e12, 1),
                   "hours_left": round(hours_left, 2), "elapsed_h": round((now - t_start) / 3600, 3)}
            if args.price:
                rec["cost_left"] = round(hours_left * args.price, 2)
            if step % args.eval_every == 0 or step == total_steps:
                rec["val_loss"] = round(evaluate(), 4)
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()

        over_time = (time.time() - t_start) / 3600 > args.max_hours
        if time.time() - last_ckpt > args.ckpt_min * 60 or over_time:
            save()
            last_ckpt = time.time()
        if over_time:
            if is_main:
                print(f"stopping: --max-hours {args.max_hours} reached at step {step}")
            break

    save(final=step >= total_steps)
    if step >= total_steps and is_main:
        for f in glob.glob(os.path.join(args.tokenizer, "*")):
            if os.path.isfile(f):
                with open(f, "rb") as a, open(os.path.join(args.out, "final", os.path.basename(f)), "wb") as b:
                    b.write(a.read())
        with open(os.path.join(args.out, "DONE"), "w") as f:
            f.write(json.dumps({"step": step, "hours": (time.time() - t_start) / 3600}))
        print("done:", os.path.join(args.out, "final"))
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
