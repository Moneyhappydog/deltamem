from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
from tqdm.auto import tqdm

from deltamem.chat_templates import apply_chat_template as apply_project_chat_template
from deltamem.eval.common import load_base_model_and_tokenizer, set_all_seeds
from deltamem.tools.longbench_delta import (
    DATASET2MAXLEN,
    DEFAULT_DATA_ROOT,
    DEFAULT_DATASETS,
    build_prompt,
    load_jsonl,
    score_prediction,
    truncate_prompt,
    write_jsonl,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate base Qwen3 on six LongBench datasets with the same prompt protocol as longbench_delta."
    )
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS), choices=list(DEFAULT_DATASETS))
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-length", type=int, default=32768)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--attn-implementation", default="flash_attention_2")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true", help="Overwrite existing prediction files.")
    return parser.parse_args()


def _supports_model_kwarg(model, name: str) -> bool:
    import inspect

    try:
        parameters = inspect.signature(model.forward).parameters.values()
    except (TypeError, ValueError):
        return False
    for parameter in parameters:
        if parameter.name == name or parameter.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    return False


def _last_logit_forward_kwargs(model) -> dict[str, int]:
    if _supports_model_kwarg(model, "logits_to_keep"):
        return {"logits_to_keep": 1}
    return {}


def render_chat_prompt(tokenizer, prompt: str) -> str:
    messages = [{"role": "user", "content": prompt}]
    return apply_project_chat_template(
        tokenizer,
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def greedy_generate(
    model,
    tokenizer,
    *,
    prompt: str,
    device: str,
    max_new_tokens: int,
) -> tuple[str, dict[str, object]]:
    started_at = time.perf_counter()
    rendered_prompt = render_chat_prompt(tokenizer, prompt)
    encoded = tokenizer(rendered_prompt, truncation=False, return_tensors="pt").to(device)
    prompt_tokens = int(encoded.input_ids.size(1))

    prefill_started_at = time.perf_counter()
    with torch.inference_mode():
        outputs = model(
            input_ids=encoded.input_ids,
            attention_mask=encoded.attention_mask,
            use_cache=True,
            return_dict=True,
            **_last_logit_forward_kwargs(model),
        )
    prefill_elapsed_ms = round((time.perf_counter() - prefill_started_at) * 1000.0, 3)

    past_key_values = outputs.past_key_values
    next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    generated: list[torch.Tensor] = []
    eos_id = tokenizer.eos_token_id

    decode_started_at = time.perf_counter()
    for _ in range(max_new_tokens):
        if eos_id is not None and int(next_token.item()) == int(eos_id):
            break
        generated.append(next_token.detach().cpu())
        with torch.inference_mode():
            outputs = model(
                input_ids=next_token,
                past_key_values=past_key_values,
                use_cache=True,
                return_dict=True,
                **_last_logit_forward_kwargs(model),
            )
        past_key_values = outputs.past_key_values
        next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)

    if generated:
        generated_ids = torch.cat(generated, dim=1)
    else:
        generated_ids = torch.empty((1, 0), dtype=torch.long)
    text = tokenizer.decode(generated_ids[0], skip_special_tokens=True).strip()
    decode_elapsed_ms = round((time.perf_counter() - decode_started_at) * 1000.0, 3)

    stats = {
        "rendered_prompt_tokens": prompt_tokens,
        "generated_tokens": int(generated_ids.size(1)),
        "prefill_elapsed_ms": prefill_elapsed_ms,
        "decode_elapsed_ms": decode_elapsed_ms,
        "elapsed_ms": round((time.perf_counter() - started_at) * 1000.0, 3),
    }
    return text, stats


def evaluate_dataset(
    *,
    dataset: str,
    records: list[dict[str, object]],
    model,
    tokenizer,
    args: argparse.Namespace,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    max_gen = DATASET2MAXLEN[dataset]
    if args.max_samples is not None:
        records = records[: args.max_samples]

    output_records: list[dict[str, object]] = []
    started_at = time.perf_counter()
    for index, item in enumerate(tqdm(records, desc=dataset)):
        prompt = build_prompt(dataset, item)
        prompt, before_tokens, after_tokens, truncated = truncate_prompt(
            prompt,
            tokenizer=tokenizer,
            max_length=args.max_length,
            max_gen=max_gen,
        )
        pred, generation_stats = greedy_generate(
            model,
            tokenizer,
            prompt=prompt,
            device=args.device,
            max_new_tokens=max_gen,
        )
        answers = item.get("answers", item.get("answer", []))
        all_classes = item.get("all_classes")
        score = score_prediction(dataset, pred, answers, all_classes=all_classes)
        output_records.append(
            {
                "dataset": dataset,
                "index": index,
                "_id": item.get("_id"),
                "pred": pred,
                "answers": answers,
                "all_classes": all_classes,
                "length": item.get("length"),
                "prompt_tokens_before_truncation": before_tokens,
                "prompt_tokens_after_truncation": after_tokens,
                "truncated": truncated,
                "max_gen": max_gen,
                "score": score,
                "generation_stats": generation_stats,
            }
        )

    mean_score = 0.0
    if output_records:
        mean_score = sum(float(record["score"]) for record in output_records) / len(output_records)
    summary = {
        "score": round(100 * mean_score, 2),
        "num_samples": len(output_records),
        "max_gen": max_gen,
        "elapsed_seconds": round(time.perf_counter() - started_at, 3),
        "prompting": "chat_template_all_datasets_matched_to_delta_session",
        "decode": "greedy",
        "do_sample": False,
    }
    return output_records, summary


def main() -> None:
    args = parse_args()
    set_all_seeds(args.seed)
    random.seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("loading base model", flush=True)
    model, tokenizer = load_base_model_and_tokenizer(
        model_path=args.model_path,
        device=args.device,
        dtype=args.dtype,
        attn_implementation=args.attn_implementation,
    )

    result: dict[str, object] = {
        "config": {
            "model_path": args.model_path,
            "data_root": str(args.data_root),
            "datasets": args.datasets,
            "max_samples": args.max_samples,
            "max_length": args.max_length,
            "device": args.device,
            "dtype": args.dtype,
            "attn_implementation": args.attn_implementation,
            "seed": args.seed,
            "protocol": "direct_prompt",
            "prompting": "chat_template_all_datasets_matched_to_delta_session",
            "decode": "greedy",
            "do_sample": False,
            "comparison_note": (
                "Base-only evaluator intentionally chat-templates all datasets to match "
                "the delta-Mem direct_prompt evaluator, including triviaqa."
            ),
        },
        "scores": {},
    }

    for dataset in args.datasets:
        input_path = args.data_root / f"{dataset}.jsonl"
        if not input_path.is_file():
            raise FileNotFoundError(f"Missing LongBench jsonl: {input_path}")
        output_path = args.output_dir / f"{dataset}.jsonl"
        if output_path.exists() and not args.force:
            raise FileExistsError(f"Output exists: {output_path}. Pass --force to overwrite.")
        print(f"loading dataset {dataset} from {input_path}", flush=True)
        records = load_jsonl(input_path)
        output_records, summary = evaluate_dataset(
            dataset=dataset,
            records=records,
            model=model,
            tokenizer=tokenizer,
            args=args,
        )
        write_jsonl(output_path, output_records)
        result["scores"][dataset] = summary
        (args.output_dir / "result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"{dataset}: {summary}", flush=True)

    print(json.dumps(result["scores"], ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
