"""Compare base and LoRA outputs on a small fictional held-out set."""
import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def run(model, tokenizer, rows):
    results = []
    model.eval()
    for row in rows:
        prompt = tokenizer.apply_chat_template([{"role": "user", "content": row["prompt"]}], tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt")
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=48, do_sample=False, pad_token_id=tokenizer.eos_token_id)
        text = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        results.append({"prompt": row["prompt"], "output": text, "keyword_present": row["keyword"].lower() in text.lower(), "citation_present": "[resume-1]" in text})
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--heldout", default="finetune/heldout-demo.jsonl")
    parser.add_argument("--output", default="finetune/comparison-results.json")
    args = parser.parse_args()
    rows = [json.loads(line) for line in Path(args.heldout).read_text(encoding="utf-8").splitlines() if line.strip()]
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model)
    baseline = run(model, tokenizer, rows)
    adapted = run(PeftModel.from_pretrained(model, args.adapter), tokenizer, rows)
    result = {"note": "Synthetic smoke test only; keyword and citation presence do not measure factual correctness.", "base": baseline, "adapter": adapted}
    Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
    for name in ("base", "adapter"):
        items = result[name]
        print(f"{name}: keyword {sum(x['keyword_present'] for x in items)}/{len(items)}, citation {sum(x['citation_present'] for x in items)}/{len(items)}")
    print(f"Saved outputs to {args.output}")


if __name__ == "__main__":
    main()
