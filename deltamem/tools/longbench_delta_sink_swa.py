from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from deltamem.eval.common import load_delta_model_and_tokenizer, set_all_seeds
from deltamem.runtime.session import DeltaMemChatSession
from deltamem.tools.longbench_delta import (
    DEFAULT_DATA_ROOT,
    DEFAULT_DATASETS,
    evaluate_dataset,
    load_jsonl,
    write_jsonl,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate Qwen3 + delta-Mem with an AHN-style Sinks+SWA lossless-memory mask "
            "on six LongBench datasets."
        )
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
    parser.add_argument(
        "--attn-implementation",
        default="eager",
        help="Use eager for strict Sinks+SWA masking. Other backends may not honor the custom mask.",
    )
    parser.add_argument("--attention-sink", type=int, default=128)
    parser.add_argument("--sliding-window", type=int, default=8064)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true", help="Overwrite existing prediction files.")
    parser.add_argument(
        "--disable-delta-writes",
        action="store_true",
        help="Run direct_prompt without writing prompt/generated tokens into delta-Mem state.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_all_seeds(args.seed)
    random.seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    lossless_memory = args.attention_sink + args.sliding_window
    print(
        "loading delta-Mem model with Sinks+SWA "
        f"(attention_sink={args.attention_sink}, sliding_window={args.sliding_window}, "
        f"lossless_memory={lossless_memory})",
        flush=True,
    )
    if args.attn_implementation != "eager":
        print(
            "warning: strict Sinks+SWA masking is intended for --attn-implementation eager",
            flush=True,
        )

    model, tokenizer, adapter_config = load_delta_model_and_tokenizer(
        model_path=args.model_path,
        adapter_dir=args.adapter_dir,
        device=args.device,
        dtype=args.dtype,
        attn_implementation=args.attn_implementation,
    )
    model.config.delta_mem_attention_sink = int(args.attention_sink)
    model.config.delta_mem_sink_swa_window = int(args.sliding_window)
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
            "attention_sink": args.attention_sink,
            "sliding_window": args.sliding_window,
            "lossless_memory": lossless_memory,
            "sink_swa_note": (
                "AHN-style lossless-memory mask: the first attention_sink tokens and the most "
                "recent sliding_window tokens are visible to base attention. delta-Mem remains active."
            ),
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
        summary["attention_sink"] = args.attention_sink
        summary["sliding_window"] = args.sliding_window
        summary["lossless_memory"] = lossless_memory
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
