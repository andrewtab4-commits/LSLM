# Training LSLM 1 on a rented GPU

LSLM 1: ~253M-parameter Llama-style model, ~5B training tokens, one H100 NVL (RunPod), about 8–9 hours
and ~$27–30. Everything after the pod starts is scripted; the GPU pod never waits on a person for long.

## Once

1. Make an SSH key just for the pods (on the Mac):

   ```bash
   ssh-keygen -t ed25519 -f ~/.ssh/runpod_lslm -C lslm-runpod
   ```

   Then copy the public half (`cat ~/.ssh/runpod_lslm.pub`) into RunPod → Settings → SSH Public Keys.
2. Add credit in RunPod → Billing (about $35; auto-pay off).
3. On the Mac, build LSLM's own tool conversations (from the local Wikipedia pack):

   ```bash
   for i in 1 2 3 4 5 6; do uv run --group train python scripts/make_train_data.py --n 5000 --eval_n 0 --seed $((100+i)) --out data/v1/lslm/p$i & done; wait
   ```

## The run

1. RunPod → Pods → Deploy: **1 × H100 NVL**, On-Demand, template **RunPod PyTorch** (PyTorch 2.5 or newer).
   Edit the template: container disk 30 GB, **volume disk 80 GB** (mounted at `/workspace`),
   TCP port 22 exposed (it is by default).
2. When it runs: Connect → "SSH over exposed TCP" shows `ssh root@IP -p PORT`.
3. On the Mac:

   ```bash
   bash cloud/push.sh IP PORT      # copies the code, starts download -> tokenize -> train on the pod
   bash cloud/status.sh IP PORT    # progress: step, loss, tokens/s, hours and dollars left
   ```

   After ~10 minutes of training the status line shows the real speed, hours left and cost left.
   If it is far off the estimate, stop the pod and rethink before spending more.
4. When status says `DONE`:

   ```bash
   bash cloud/fetch.sh IP PORT     # -> runs/lslm1/run/final (Hugging Face format) + runs/lslm1/lslm1-Q8_0.gguf
   ```

5. Terminate the pod in RunPod (this also deletes its volume).

Safety: the pod stops itself 20 minutes (STOP_AFTER_MIN) after the script ends for any reason (finished or failed);
`touch /workspace/KEEP` on the pod prevents that. Training also stops itself after 12.5 hours (MAX_HOURS).
It saves a checkpoint every 30 minutes; running `bash cloud/run_pod.sh` again on the same volume
skips finished steps and continues training from the last checkpoint.

## What happens on the pod (`cloud/run_pod.sh`)

1. Installs sentencepiece and pyarrow (PyTorch comes with the template).
2. Downloads, with SHA-256 checks: 41 SYNTH files (~19 GB), one FineWeb-Edu file (~2.2 GB),
   tool-calling-english-100k (~180 MB).
3. `v1/prepare.py`: formats everything with the LSLM chat template and tokenizes it
   (~4.4B SYNTH + 0.5B FineWeb-Edu tokens for the main phase, tool conversations for the final phase).
4. `v1/train.py`: bf16, torch.compile, AdamW (lr 2e-3, betas 0.9/0.95, wd 0.1), 0.5M tokens per step,
   warmup → constant → linear decay over the last 20%; tool conversations are mixed in (8%) only
   during that decay.
