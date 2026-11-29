"""Fine-tune a small instruction model on user-supplied JSONL examples."""
import argparse
import json
from pathlib import Path

from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="JSONL with prompt and response fields")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--output", default="finetune/output")
    args = parser.parse_args()
    rows = [json.loads(line) for line in Path(args.data).read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) < 2 or any(not row.get("prompt") or not row.get("response") for row in rows):
        raise ValueError("Provide at least two examples with prompt and response fields.")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model)
    model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))

    def encode(row):
        prompt = tokenizer.apply_chat_template([{"role": "user", "content": row["prompt"]}], tokenize=False, add_generation_prompt=True)
        answer = row["response"] + tokenizer.eos_token
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
        input_ids = (prompt_ids + answer_ids)[:512]
        labels = ([-100] * len(prompt_ids) + answer_ids)[:512]
        if not any(label != -100 for label in labels):
            raise ValueError("An example is too long: its response was truncated.")
        padding = 512 - len(input_ids)
        return {"input_ids": input_ids + [tokenizer.pad_token_id] * padding, "attention_mask": [1] * len(input_ids) + [0] * padding, "labels": labels + [-100] * padding}

    dataset = Dataset.from_list(rows).map(encode, remove_columns=list(rows[0]))
    trainer = Trainer(model=model, args=TrainingArguments(output_dir=args.output, num_train_epochs=2, per_device_train_batch_size=1, report_to="none", save_strategy="no"), train_dataset=dataset)
    trainer.train()
    trainer.model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    print(f"Saved LoRA adapter to {args.output}")


if __name__ == "__main__":
    main()
