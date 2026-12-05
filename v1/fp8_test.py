"""Is FP8 training worth it for LSLM 2? A short A/B run on one H100: the same ~480M model, the same data and
seed, once in bf16 and once with FP8 matrix multiplications (torchao float8), compared on speed and loss.

    python -m v1.fp8_test --data /workspace/tokens/main --out /workspace/fp8_test.jsonl

Each mode: ~13M tokens (100 steps x 131k), about 4-5 minutes on an H100 including compilation. One JSON line per
mode is written as soon as it finishes, then a summary line. Decision rule agreed with the project owner:
use FP8 if it is at least 15% faster and its loss is within about 1% of bf16.
"""
import argparse
import json
import os
import sys
import time

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from v1.model import LSLM, Config  # noqa: E402
from v1.train import Shards  # noqa: E402
import glob  # noqa: E402

LSLM2 = Config(dim=1280, n_layers=24, n_heads=20, n_kv_heads=10, ffn_dim=3456, max_seq=2048)  # ~478M


def run(mode, args, out):
    torch.manual_seed(0)
    model = LSLM(LSLM2).cuda()
    if mode == "fp8":
        from torchao.float8 import convert_to_float8_training
        convert_to_float8_training(model, module_filter_fn=lambda m, fqn: isinstance(m, nn.Linear)
                                   and m.in_features % 16 == 0 and m.out_features % 16 == 0)
    fwd = torch.compile(model)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1, fused=True)
    train = Shards(sorted(glob.glob(os.path.join(args.data, "train_*.bin"))), seed=1)  # same batches for both modes
    val = Shards([os.path.join(args.data, "val.bin")], seed=0)
    accum = args.batch_tokens // (args.micro * args.seq)
    step_tokens = accum * args.micro * args.seq
    losses, t_start = [], None
    for step in range(args.steps):
        if step == args.skip:  # time only after compilation and warm-up
            torch.cuda.synchronize()
            t_start = time.time()
        for g in opt.param_groups:
            g["lr"] = args.lr * min(1.0, (step + 1) / 30)
        total = 0.0
        for _ in range(accum):
            b = train.batch(args.micro, args.seq).cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = fwd(b[:, :-1], b[:, 1:]) / accum
            loss.backward()
            total += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(total)
        if step % 20 == 0:
            print(f"  {mode} step {step} loss {total:.3f}", flush=True)
    torch.cuda.synchronize()
    tok_s = (args.steps - args.skip) * step_tokens / (time.time() - t_start)
    model.eval()
    vl = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(20):
            b = val.batch(args.micro, args.seq).cuda()
            vl.append(fwd(b[:, :-1], b[:, 1:]).item())
    rec = {"mode": mode, "params_M": round(model.n_params() / 1e6, 1), "tokens_per_s": int(tok_s),
           "train_loss_last10": round(sum(losses[-10:]) / 10, 4), "val_loss": round(sum(vl) / len(vl), 4),
           "steps": args.steps, "tokens": args.steps * step_tokens,
           "peak_mem_GB": round(torch.cuda.max_memory_allocated() / 2**30, 1), "gpu": torch.cuda.get_device_name(0),
           "torch": torch.__version__}
    print(json.dumps(rec), flush=True)
    out.write(json.dumps(rec) + "\n")
    out.flush()
    del model, fwd, opt
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--skip", type=int, default=15)
    ap.add_argument("--micro", type=int, default=8)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--batch-tokens", type=int, default=131072)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--modes", default="bf16,fp8")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    res = {}
    with open(args.out, "a") as out:
        for mode in args.modes.split(","):
            try:
                res[mode] = run(mode, args, out)
            except Exception as e:  # report and go on: the other mode's result still counts
                rec = {"mode": mode, "error": f"{type(e).__name__}: {e}"[:500]}
                print(json.dumps(rec), flush=True)
                out.write(json.dumps(rec) + "\n")
                out.flush()
        if "bf16" in res and "fp8" in res:
            b, f = res["bf16"], res["fp8"]
            s = {"summary": True, "speedup": round(f["tokens_per_s"] / b["tokens_per_s"], 3),
                 "val_loss_diff_pct": round(100 * (f["val_loss"] - b["val_loss"]) / b["val_loss"], 2)}
            s["use_fp8"] = s["speedup"] >= 1.15 and s["val_loss_diff_pct"] <= 1.0
            print(json.dumps(s), flush=True)
            out.write(json.dumps(s) + "\n")


if __name__ == "__main__":
    main()
