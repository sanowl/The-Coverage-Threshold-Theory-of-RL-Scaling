"""Step 2 (and checkpoint evaluation): sample K rollouts per prompt with vLLM and record
per-prompt success counts.

    # base model histogram (~40 GPU-h for 15k x 512 on an H100)
    python pilot/sample_base.py --model Qwen/Qwen3-1.7B-Base --prompts data/pool.jsonl \
        --n 512 --out data/base_counts.jsonl

    # per-prompt solve rates at an RL checkpoint (use a smaller n, e.g. 32-64)
    python pilot/sample_base.py --model ckpts/global_step_200/hf --prompts data/pool.jsonl \
        --n 64 --out runs/g8_s0/step200_counts.jsonl

Settings must match RL rollouts: temperature 1.0, max 2048 new tokens, same template,
FP16 (Section 13). Output rows: {"id", "k", "n"}. Writes incrementally and resumes.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import is_correct, read_jsonl, render_prompt  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--chunk", type=int, default=256, help="prompts per vLLM call")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="only first N prompts (smoke test)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from vllm import LLM, SamplingParams

    rows = read_jsonl(args.prompts)
    if args.limit:
        rows = rows[: args.limit]
    out = Path(args.out)
    done = set()
    if out.exists():
        done = {json.loads(l)["id"] for l in out.open() if l.strip()}
    rows = [r for r in rows if r["id"] not in done]
    print(f"{len(done)} already done, {len(rows)} to go")

    llm = LLM(model=args.model, dtype=args.dtype, tensor_parallel_size=args.tp, seed=args.seed,
              enable_prefix_caching=True)
    tok = llm.get_tokenizer()
    sp = SamplingParams(n=args.n, temperature=args.temperature, top_p=1.0,
                        max_tokens=args.max_tokens, seed=args.seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as f:
        for s in range(0, len(rows), args.chunk):
            batch = rows[s:s + args.chunk]
            prompts = [render_prompt(tok, r["question"]) for r in batch]
            res = llm.generate(prompts, sp)
            for r, o in zip(batch, res):
                k = sum(is_correct(c.text, r["answer"]) for c in o.outputs)
                lens = [len(c.token_ids) for c in o.outputs]
                f.write(json.dumps(dict(id=r["id"], k=int(k), n=len(o.outputs),
                                        mean_len=sum(lens) / len(lens))) + "\n")
            f.flush()
            print(f"{min(s + args.chunk, len(rows))}/{len(rows)}", flush=True)


if __name__ == "__main__":
    main()
