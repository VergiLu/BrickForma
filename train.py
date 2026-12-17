"""Reconstructed LoRA recipe for preformatted caption and placement pairs."""

import argparse
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "algorithms"))
from bricks import instruction, parse, DIMS


def split(path, seed):
    groups = {}
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            model_id = str(row["model_id"]).strip()
            if not model_id or not row["caption"].strip():
                raise ValueError("Missing model ID or caption")
            groups.setdefault(model_id, []).append(row)
    ids = sorted(groups)
    if len(ids) < 2:
        raise ValueError("At least two distinct models are required")
    random.Random(seed).shuffle(ids)
    cut = min(len(ids) - 1, max(1, round(len(ids) * 0.9)))
    return groups, ids[:cut], ids[cut:]


def encode(row, tokenizer, limit):
    target = row["placements"].strip()
    parts, report = parse(target)
    if not report["geometry_valid"] or any((b["h"], b["w"]) not in DIMS for b in parts):
        raise ValueError(f"Invalid target for {row['model_id']}")
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": instruction(row["caption"])},
    ]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, enable_thinking=False
    )
    answer = tokenizer.encode(target, add_special_tokens=False) + [
        tokenizer.eos_token_id
    ]
    if len(prompt) + len(answer) > limit:
        raise ValueError(f"Sequence exceeds {limit} tokens for {row['model_id']}")
    return {
        "input_ids": prompt + answer,
        "attention_mask": [1] * (len(prompt) + len(answer)),
        "labels": [-100] * len(prompt) + answer,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--out", required=True)
    p.add_argument("--base", default="Qwen/Qwen3-1.7B")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--accumulate", type=int, default=8)
    p.add_argument("--max-length", type=int, default=8192)
    p.add_argument("--epochs", type=float, default=3)
    args = p.parse_args()
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        Trainer,
        TrainingArguments,
        set_seed,
    )
    import torch

    set_seed(args.seed)
    groups, train_ids, eval_ids = split(args.input, args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    def examples(ids):
        for key in ids:
            for row in groups[key]:
                yield encode(row, tokenizer, args.max_length)

    config = TrainingArguments(
        output_dir=args.out,
        seed=args.seed,
        bf16=True,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.accumulate,
        num_train_epochs=args.epochs,
        learning_rate=1e-4,
        lr_scheduler_type="cosine",
        warmup_steps=100,
        optim="adamw_torch",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="steps",
        eval_steps=500,
        save_steps=500,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        ddp_find_unused_parameters=False,
        report_to="none",
    )
    with config.main_process_first():
        train, valid = [
            Dataset.from_generator(examples, gen_kwargs={"ids": ids})
            for ids in (train_ids, eval_ids)
        ]
    model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.bfloat16)
    model.config.use_cache = False
    model = get_peft_model(
        model,
        LoraConfig(
            task_type="CAUSAL_LM",
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        ),
    )
    trainer = Trainer(
        model=model,
        args=config,
        train_dataset=train,
        eval_dataset=valid,
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True),
    )
    trainer.train()
    trainer.save_model(args.out)
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(args.out)


if __name__ == "__main__":
    main()
