"""vLLM sampling worker (runs in its own process).

  python -m loop.sample --model M [--adapter DIR] --tasks tasks.jsonl --out samples.jsonl \
      --n 16 --max-tokens 2048 --seed 0

Output: one JSON line per task, same order as the input:
  {"uid", "texts": [...], "finish": [...], "ntok": [...], "lp": [mean logprob per sample]}
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

PROMPT_PAD = 1024  # room for the prompt in max_model_len


def chat_prompt(tok, prompt: str) -> str:
    return tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--lora-rank", type=int, default=64)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    a = ap.parse_args()

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    tasks = [json.loads(l) for l in open(a.tasks, encoding="utf-8")]
    llm = LLM(model=a.model, enable_prefix_caching=True, gpu_memory_utilization=a.gpu_mem,
              max_model_len=a.max_tokens + PROMPT_PAD, seed=a.seed,
              enable_lora=a.adapter is not None, max_lora_rank=a.lora_rank)
    tok = llm.get_tokenizer()
    prompts = [chat_prompt(tok, t["prompt"]) for t in tasks]
    sp = SamplingParams(n=a.n, temperature=a.temperature, top_p=a.top_p, max_tokens=a.max_tokens,
                        seed=a.seed, logprobs=0)
    lora = LoRARequest("cur", 1, a.adapter) if a.adapter else None
    t0 = time.time()
    res = llm.generate(prompts, sp, lora_request=lora)
    dt = time.time() - t0

    out = Path(a.out)
    tmp = out.with_suffix(".tmp")
    ntok_total = 0
    with tmp.open("w", encoding="utf-8") as f:
        for t, r in zip(tasks, res):
            ntok = [len(o.token_ids) for o in r.outputs]
            ntok_total += sum(ntok)
            lp = [(o.cumulative_logprob / max(1, len(o.token_ids))) if o.cumulative_logprob is not None else None
                  for o in r.outputs]
            f.write(json.dumps({"uid": t["uid"], "texts": [o.text for o in r.outputs],
                                "finish": [o.finish_reason for o in r.outputs],
                                "ntok": ntok, "lp": lp}, ensure_ascii=False) + "\n")
    os.replace(tmp, out)  # atomic: a partial file never looks finished
    print(json.dumps({"phase": "sample", "tasks": len(tasks), "n": a.n, "gen_tokens": ntok_total,
                      "seconds": round(dt, 1), "tok_per_s": round(ntok_total / dt)}))


if __name__ == "__main__":
    main()
