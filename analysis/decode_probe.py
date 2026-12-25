"""Decoding probe on the 304 MATH eval problems: is the 0.6B drop sharper sampling or lost ability?

  CUDA_VISIBLE_DEVICES=0 python -m analysis.decode_probe --gpu-mem 0.14
"""
import argparse, json, time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--gpu-mem", type=float, default=0.14); ap.add_argument("--n", type=int, default=8)
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    from loop.sample import chat_prompt
    from tasks import Task, verify
    H = Path.home(); model = str(H / "checkpoints/hf/Qwen3-0.6B")
    ts = [json.loads(l) for l in (H / "datasets/rsi-measurement/Qwen3-0.6B-star-fresh-s0-bench/eval_tasks.jsonl").open(encoding="utf-8")]
    ts = [t for t in ts if t["family"] == "math"]
    llm = LLM(model=model, gpu_memory_utilization=a.gpu_mem, max_model_len=3072, enable_lora=True, max_lora_rank=64,
              enable_prefix_caching=True, max_num_seqs=96, seed=0)
    tok = llm.get_tokenizer(); prompts = [chat_prompt(tok, t["prompt"]) for t in ts]; T = [Task.from_dict(t) for t in ts]
    out = Path("results/decode_probe.jsonl")
    done = {(r["who"], r["T"]) for r in map(json.loads, out.open())} if out.exists() else set()
    plan = [("base", 0.0), ("s0r8", 0.0), ("s1r8", 0.0), ("s1r8", 1.2), ("base", 0.3), ("s0r8", 1.2), ("s1r8", 1.6), ("s1r8", 0.8), ("s0r8", 1.6)]
    for who, temp in plan:
        if (who, temp) in done: continue
        lora = None if who == "base" else LoRARequest(who, int(who[1]) + 1, str(H / f"checkpoints/rsi-measurement/Qwen3-0.6B-star-fresh-{who[:2]}-bench/r08"))
        n = 1 if temp == 0 else a.n
        t0 = time.time()
        res = llm.generate(prompts, SamplingParams(n=n, temperature=temp, top_p=0.95 if temp else 1.0, max_tokens=2048, seed=777, logprobs=0), lora_request=lora)
        S = [(verify(t, o.text)["correct"], o.finish_reason != "stop", o.cumulative_logprob / max(1, len(o.token_ids))) for t, r in zip(T, res) for o in r.outputs]
        ok = [s for s in S if not s[1]]
        rec = dict(who=who, T=temp, n=n, acc=sum(s[0] for s in S) / len(S), trunc=sum(s[1] for s in S) / len(S), acc_finished=sum(s[0] for s in ok) / len(ok),
                   lp=sum(s[2] for s in ok) / len(ok), per_problem=[sum(verify(t, o.text)["correct"] for o in r.outputs) / n for t, r in zip(T, res)], sec=round(time.time() - t0))
        with out.open("a") as f: f.write(json.dumps(rec) + "\n")
        print({k: v for k, v in rec.items() if k != "per_problem"}, flush=True)
    print("PROBE_DONE", flush=True)


if __name__ == "__main__":
    main()
