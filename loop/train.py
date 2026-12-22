"""LoRA SFT worker (runs in its own process). Fixed number of optimizer steps per round.

  python -m loop.train --model M [--init-adapter DIR] --data sft.jsonl --out DIR \
      --steps 64 --batch 16 --micro-batch 4 --lr 1e-4 --seed 0

Each step draws `batch` examples WITH replacement from the round's data, so training
compute per round is identical regardless of how many examples were selected (required
for R̂ to be comparable across rounds, design doc §3.3). Loss is on completion tokens only.
The optimizer state is reset every round (documented limitation).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time

import torch

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
END = "<|im_end|>"


def encode(tok, prompt: str, completion: str, max_len: int):
    from loop.sample import chat_prompt

    p_ids = tok(chat_prompt(tok, prompt), add_special_tokens=False)["input_ids"]
    c_ids = tok(completion + END, add_special_tokens=False)["input_ids"]
    ids = (p_ids + c_ids)[:max_len]
    labels = ([-100] * len(p_ids) + c_ids)[:max_len]
    return ids, labels


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--init-adapter", default=None)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--micro-batch", type=int, default=2)  # fp32 logits over a 151k vocab dominate memory
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=4)
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--max-len", type=int, default=3072)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).cuda()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    if a.init_adapter:
        model = PeftModel.from_pretrained(model, a.init_adapter, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.0,
                                                 target_modules=TARGETS, task_type="CAUSAL_LM"))
    model.train()

    rows = [json.loads(l) for l in open(a.data, encoding="utf-8")]
    if not rows:
        raise SystemExit("no training data for this round")
    enc = [encode(tok, r["prompt"], r["completion"], a.max_len) for r in rows]
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / a.warmup))
    rng = random.Random(a.seed)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    n_micro = math.ceil(a.batch / a.micro_batch)
    losses, t0 = [], time.time()

    for step in range(a.steps):
        batch = rng.choices(enc, k=a.batch)
        n_tok = sum(sum(l != -100 for l in lab) for _, lab in batch)
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for m in range(n_micro):
            mb = batch[m * a.micro_batch:(m + 1) * a.micro_batch]
            if not mb:
                continue
            L = max(len(i) for i, _ in mb)
            ids = torch.tensor([i + [pad] * (L - len(i)) for i, _ in mb]).cuda()
            lab = torch.tensor([l + [-100] * (L - len(l)) for _, l in mb]).cuda()
            att = torch.tensor([[1] * len(i) + [0] * (L - len(i)) for i, _ in mb]).cuda()
            logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
            # token-level mean over the whole batch (not per micro-batch)
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                                     lab[:, 1:].reshape(-1), ignore_index=-100,
                                                     reduction="sum") / n_tok
            loss.backward()
            step_loss += loss.item()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        losses.append(step_loss)

    model.save_pretrained(a.out)
    print(json.dumps({"phase": "train", "examples": len(rows), "steps": a.steps,
                      "loss_first": round(losses[0], 4), "loss_last": round(losses[-1], 4),
                      "loss_mean_last10": round(sum(losses[-10:]) / len(losses[-10:]), 4),
                      "seconds": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
