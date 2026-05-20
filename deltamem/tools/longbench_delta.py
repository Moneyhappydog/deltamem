from __future__ import annotations

import argparse
import json
import random
import re
import string
import time
from collections import Counter
from pathlib import Path
from typing import Callable

import torch
from rouge import Rouge
from tqdm.auto import tqdm

try:
    import jieba
except ImportError as exc:  # pragma: no cover
    raise ImportError("LongBench Chinese metrics require jieba. Install with: pip install jieba") from exc

from deltamem.eval.common import load_delta_model_and_tokenizer, set_all_seeds
from deltamem.runtime.session import DeltaMemChatSession


DEFAULT_DATA_ROOT = Path("/data/qianle/datasets_cache/LongBench_raw/data")
DEFAULT_DATASETS = ("dureader", "hotpotqa", "musique", "narrativeqa", "qmsum", "triviaqa")

DATASET2PROMPT = {
    "narrativeqa": (
        "You are given a story, which can be either a novel or a movie script, and a question. "
        "Answer the question asconcisely as you can, using a single phrase if possible. "
        "Do not provide any explanation.\n\nStory: {context}\n\nNow, answer the question based on "
        "the story asconcisely as you can, using a single phrase if possible. Do not provide any "
        "explanation.\n\nQuestion: {input}\n\nAnswer:"
    ),
    "hotpotqa": (
        "Answer the question based on the given passages. Only give me the answer and do not output "
        "any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question "
        "based on the given passages. Only give me the answer and do not output any other words.\n\n"
        "Question: {input}\nAnswer:"
    ),
    "musique": (
        "Answer the question based on the given passages. Only give me the answer and do not output "
        "any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question "
        "based on the given passages. Only give me the answer and do not output any other words.\n\n"
        "Question: {input}\nAnswer:"
    ),
    "dureader": (
        "\u8bf7\u57fa\u4e8e\u7ed9\u5b9a\u7684\u6587\u7ae0\u56de\u7b54\u4e0b\u8ff0\u95ee\u9898\u3002"
        "\n\n\u6587\u7ae0\uff1a{context}\n\n"
        "\u8bf7\u57fa\u4e8e\u4e0a\u8ff0\u6587\u7ae0\u56de\u7b54\u4e0b\u9762\u7684\u95ee\u9898\u3002"
        "\n\n\u95ee\u9898\uff1a{input}\n\u56de\u7b54\uff1a"
    ),
    "qmsum": (
        "You are given a meeting transcript and a query containing a question or instruction. "
        "Answer the query in one or more sentences.\n\nTranscript:\n{context}\n\nNow, answer the "
        "query based on the above meeting transcript in one or more sentences.\n\nQuery: {input}\nAnswer:"
    ),
    "triviaqa": (
        "Answer the question based on the given passage. Only give me the answer and do not output "
        "any other words. The following are some examples.\n\n{context}\n\n{input}"
    ),
}

DATASET2MAXLEN = {
    "narrativeqa": 128,
    "hotpotqa": 32,
    "musique": 32,
    "dureader": 128,
    "qmsum": 500,
    "triviaqa": 32,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Qwen3 + released delta-Mem adapter on six LongBench datasets."
    )
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--adapter-dir", type=Path, required=True)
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
    parser.add_argument(
        "--disable-delta-writes",
        action="store_true",
        help="Run direct_prompt without writing prompt/generated tokens into delta-Mem state.",
    )
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                item = json.loads(line)
                if not isinstance(item, dict):
                    raise ValueError(f"Expected JSON object in {path}, got {type(item)!r}")
                records.append(item)
    return records


def normalize_answer(text: str) -> str:
    def remove_articles(value: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", value)

    def white_space_fix(value: str) -> str:
        return " ".join(value.split())

    def remove_punc(value: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in value if ch not in exclude)

    return white_space_fix(remove_articles(remove_punc(text.lower())))


def f1_score(prediction_tokens: list[str], ground_truth_tokens: list[str]) -> float:
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(prediction_tokens)
    recall = num_same / len(ground_truth_tokens)
    return (2 * precision * recall) / (precision + recall)


def qa_f1_score(prediction: str, ground_truth: str, **_: object) -> float:
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()
    if not prediction_tokens or not ground_truth_tokens:
        return float(prediction_tokens == ground_truth_tokens)
    return f1_score(prediction_tokens, ground_truth_tokens)


def rouge_score(prediction: str, ground_truth: str, **_: object) -> float:
    rouge = Rouge()
    try:
        scores = rouge.get_scores([prediction], [ground_truth], avg=True)
    except Exception:
        return 0.0
    return float(scores["rouge-l"]["f"])


def rouge_zh_score(prediction: str, ground_truth: str, **kwargs: object) -> float:
    prediction = " ".join(jieba.cut(prediction, cut_all=False))
    ground_truth = " ".join(jieba.cut(ground_truth, cut_all=False))
    return rouge_score(prediction, ground_truth, **kwargs)


DATASET2METRIC: dict[str, Callable[..., float]] = {
    "narrativeqa": qa_f1_score,
    "hotpotqa": qa_f1_score,
    "musique": qa_f1_score,
    "dureader": rouge_zh_score,
    "qmsum": rouge_score,
    "triviaqa": qa_f1_score,
}


def clean_prediction(dataset: str, prediction: str) -> str:
    cleaned = (
        prediction.split(".assistant")[0]
        .split("\n\nQuestion")[0]
        .split("</s>")[0]
        .split("(Document")[0]
        .split("\n\nAnswer")[0]
        .split("(Passage")[0]
        .strip()
    )
    if dataset == "triviaqa":
        cleaned = cleaned.lstrip("\n").split("\n")[0]
    if dataset == "dureader":
        cleaned = cleaned.split("\u95ee\u9898\uff1a")[0].strip()
    return cleaned


def score_prediction(dataset: str, prediction: str, answers: object, all_classes: object = None) -> float:
    if isinstance(answers, str):
        ground_truths = [answers]
    else:
        ground_truths = [str(answer) for answer in answers or []]
    if not ground_truths:
        return 0.0
    metric = DATASET2METRIC[dataset]
    cleaned = clean_prediction(dataset, prediction)
    return max(metric(cleaned, ground_truth, all_classes=all_classes) for ground_truth in ground_truths)


def build_prompt(dataset: str, item: dict[str, object]) -> str:
    return DATASET2PROMPT[dataset].format(**item)


def truncate_prompt(prompt: str, *, tokenizer, max_length: int, max_gen: int) -> tuple[str, int, int, bool]:
    tokenized_prompt = tokenizer(prompt, truncation=False, return_tensors="pt").input_ids[0]
    before = int(tokenized_prompt.numel())
    if max_length > 0 and before > max_length:
        keep_tokens = max(1, max_length - max_gen)
        prompt = tokenizer.decode(tokenized_prompt[-keep_tokens:], skip_special_tokens=True)
        after = len(tokenizer(prompt, truncation=False, return_tensors="pt").input_ids[0])
        return prompt, before, int(after), True
    return prompt, before, before, False


def evaluate_dataset(
    *,
    dataset: str,
    records: list[dict[str, object]],
    session: DeltaMemChatSession,
    tokenizer,
    args: argparse.Namespace,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    max_gen = DATASET2MAXLEN[dataset]
    if args.max_samples is not None:
        records = records[: args.max_samples]

    output_records: list[dict[str, object]] = []
    started_at = time.perf_counter()
    for index, item in enumerate(tqdm(records, desc=dataset)):
        session.reset()
        prompt = build_prompt(dataset, item)
        prompt, before_tokens, after_tokens, truncated = truncate_prompt(
            prompt,
            tokenizer=tokenizer,
            max_length=args.max_length,
            max_gen=max_gen,
        )
        result = session.generate_reply(
            prompt,
            max_new_tokens=max_gen,
            do_sample=False,
            write_enabled=not args.disable_delta_writes,
            include_debug=True,
        )
        pred = str(result["assistant_display"])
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
                "turn_stats": result.get("turn_stats"),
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
        "prompting": "delta_session_direct_prompt_all_datasets",
        "decode": "greedy",
        "do_sample": False,
    }
    return output_records, summary


def write_jsonl(path: Path, records: list[dict[str, object]]) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    tmp_path.replace(path)


def main() -> None:
    args = parse_args()
    set_all_seeds(args.seed)
    random.seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("loading delta-Mem model", flush=True)
    model, tokenizer, adapter_config = load_delta_model_and_tokenizer(
        model_path=args.model_path,
        adapter_dir=args.adapter_dir,
        device=args.device,
        dtype=args.dtype,
        attn_implementation=args.attn_implementation,
    )
    session = DeltaMemChatSession(model=model, tokenizer=tokenizer, device=args.device)

    result: dict[str, object] = {
        "config": {
            "model_path": args.model_path,
            "adapter_dir": str(args.adapter_dir),
            "adapter_config": adapter_config,
            "data_root": str(args.data_root),
            "datasets": args.datasets,
            "max_samples": args.max_samples,
            "max_length": args.max_length,
            "device": args.device,
            "dtype": args.dtype,
            "attn_implementation": args.attn_implementation,
            "seed": args.seed,
            "protocol": "direct_prompt",
            "prompting": "delta_session_direct_prompt_all_datasets",
            "triviaqa_note": (
                "AHN does not wrap triviaqa with a chat template; this evaluator uses "
                "DeltaMemChatSession.generate_reply for all datasets, so triviaqa is chat-templated."
            ),
            "disable_delta_writes": args.disable_delta_writes,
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
            session=session,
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
