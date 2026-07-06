"""
Token length distribution analysis for ViQuAD ChatML dataset.
Run after preprocess.py to choose max_seq_length before training.

Usage:
    python analyze_tokens.py
    python analyze_tokens.py --data_path data/processed/train_full.jsonl --sample_size 2000
"""

import argparse
import json
from pathlib import Path

import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer


DEFAULT_DATA_PATH = "data/processed/train_full.jsonl"
DEFAULT_OUTPUT_PATH = "data/analysis/token_length_report.json"
DEFAULT_TOKENIZER_ID = "Qwen/Qwen2.5-1.5B-Instruct"
TARGET_MODULES_NOTE = "Uses HuggingFace Qwen tokenizer (same vocab as Unsloth Qwen2.5)."


def parse_args():
    parser = argparse.ArgumentParser(description="Analyze token length distribution for training data.")
    parser.add_argument("--data_path", type=str, default=DEFAULT_DATA_PATH)
    parser.add_argument("--output_path", type=str, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument(
        "--tokenizer_id",
        type=str,
        default=DEFAULT_TOKENIZER_ID,
        help="HF model id for tokenizer + chat template (Qwen2.5 family).",
    )
    parser.add_argument(
        "--sample_size",
        type=int,
        default=-1,
        help="Number of examples to analyze (-1 = full dataset).",
    )
    parser.add_argument("--max_seq_length", type=int, default=2048, help="Threshold for overflow counts.")
    return parser.parse_args()


def percentile(values: np.ndarray, p: float) -> int:
    return int(np.percentile(values, p))


def recommend_max_seq_length(p99: int, hard_cap: int = 2048) -> int:
    if p99 <= 1536:
        return 1536
    if p99 <= 2048:
        return 2048
    return hard_cap


def main():
    args = parse_args()
    data_path = Path(args.data_path)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Data not found: {data_path}\nRun `python preprocess.py` first."
        )

    print(f"--- Loading dataset: {data_path} ---")
    dataset = load_dataset("json", data_files=str(data_path), split="train")
    if args.sample_size > 0 and args.sample_size < len(dataset):
        dataset = dataset.select(range(args.sample_size))
        print(f"--- Using sample of {len(dataset)} examples ---")
    else:
        print(f"--- Analyzing full dataset: {len(dataset)} examples ---")

    print(f"--- Loading tokenizer: {args.tokenizer_id} ---")
    print(f"    ({TARGET_MODULES_NOTE})")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_id, trust_remote_code=True)

    lengths = []
    overflow_1536 = 0
    overflow_2048 = 0
    overflow_max = 0

    for i, example in enumerate(dataset):
        messages = example["messages"]
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
        token_count = len(tokenizer.encode(text, add_special_tokens=False))
        lengths.append(token_count)

        if token_count > 1536:
            overflow_1536 += 1
        if token_count > 2048:
            overflow_2048 += 1
        if token_count > args.max_seq_length:
            overflow_max += 1

        if (i + 1) % 5000 == 0:
            print(f"    Processed {i + 1}/{len(dataset)} examples...")

    arr = np.array(lengths)
    p99 = percentile(arr, 99)
    suggested = recommend_max_seq_length(p99)

    report = {
        "data_path": str(data_path),
        "tokenizer_id": args.tokenizer_id,
        "num_examples": len(dataset),
        "statistics": {
            "min": int(arr.min()),
            "max": int(arr.max()),
            "mean": round(float(arr.mean()), 2),
            "median_p50": percentile(arr, 50),
            "p75": percentile(arr, 75),
            "p90": percentile(arr, 90),
            "p95": percentile(arr, 95),
            "p99": p99,
        },
        "overflow_counts": {
            "over_1536": overflow_1536,
            "over_2048": overflow_2048,
            f"over_{args.max_seq_length}": overflow_max,
        },
        "overflow_percent": {
            "over_1536": round(100 * overflow_1536 / len(dataset), 2),
            "over_2048": round(100 * overflow_2048 / len(dataset), 2),
            f"over_{args.max_seq_length}": round(100 * overflow_max / len(dataset), 2),
        },
        "recommendation": {
            "suggested_max_seq_length": suggested,
            "note": (
                "For RTX 5060 Ti 15GB with LoRA bf16: use 2048 for 1.5B/3B if p99 <= 2048; "
                "otherwise truncate or filter long samples."
            ),
        },
    }

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    stats = report["statistics"]
    print("\n=== Token Length Report ===")
    print(f"  Examples analyzed : {report['num_examples']}")
    print(f"  p50 / p90 / p99   : {stats['median_p50']} / {stats['p90']} / {stats['p99']}")
    print(f"  min / max / mean  : {stats['min']} / {stats['max']} / {stats['mean']}")
    print(f"  Over 2048 tokens  : {report['overflow_counts']['over_2048']} ({report['overflow_percent']['over_2048']}%)")
    print(f"  Suggested max_seq : {suggested}")
    print(f"\n--- Saved to {output_path} ---")


if __name__ == "__main__":
    main()
