"""Generate a draft or refine a saved sequence in the original YX convention."""

from pathlib import Path
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "algorithms"))
import bricks
import refine


def generate(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    set_seed(args.seed)
    revision = bricks.REVISION if args.model == bricks.REPOSITORY else None
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        revision=revision,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": bricks.instruction(args.caption)},
    ]
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)
    sampling = (
        dict(do_sample=False)
        if args.greedy
        else dict(do_sample=True, temperature=0.7, top_p=0.9)
    )
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=8192, **sampling)
    return tokenizer.decode(
        output[0, inputs.input_ids.shape[1] :], skip_special_tokens=True
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--caption")
    source.add_argument("--sequence", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model")
    p.add_argument("--adapter")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--refine", action="store_true")
    p.add_argument("--seconds", type=float, default=60)
    args = p.parse_args()
    args.model = args.model or (
        "Qwen/Qwen3-1.7B" if args.adapter else bricks.REPOSITORY
    )
    text = (
        args.sequence.read_text(encoding="utf-8-sig")
        if args.sequence
        else generate(args)
    )
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "sequence.txt").write_text(text, encoding="utf-8")
    parts, report = bricks.parse(text)
    bricks.dump(args.out / "audit.json", report)
    if (
        not parts
        or report["format_errors"]
        or any((b["h"], b["w"]) not in bricks.DIMS for b in parts)
    ):
        raise SystemExit("Invalid placement syntax or dimensions. Inspect audit.json")
    if not report["out_of_bounds_bricks"]:
        bricks.export(args.out, "draft", parts)
    if args.refine:
        cells, normalization = refine.normalize(parts)
        bricks.dump(args.out / "normalization.json", normalization)
        if not cells:
            raise SystemExit("No cells inside the grid")
        if refine.independent_audit(parts, cells)["passed"]:
            result, info = parts, {"method": "retained"}
        else:
            result, info = refine.solve(cells, args.seconds)
        bricks.dump(args.out / "solver.json", info)
        if not result:
            raise SystemExit("No audited solution within the search budget")
        bricks.export(args.out, "refined", result)


if __name__ == "__main__":
    main()
