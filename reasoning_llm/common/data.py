"""
GSM8K loading. GSM8K = 8.5K grade-school math word problems whose answers are a single number.

Each raw `answer` field holds a worked solution ending in "#### <number>"; we keep only that number
as the gold answer. Every method evaluates on the SAME fixed random subset (same seed), so
accuracies are directly comparable across methods.
"""

import random

from datasets import load_dataset


def parse_gold(answer_field: str) -> str:
    """'... so she has 8 left.\n#### 8'  ->  '8'  (commas removed: '1,000' -> '1000')."""
    return answer_field.split("####")[-1].strip().replace(",", "")


def load_gsm8k(split: str = "test", n: int = 200, seed: int = 42) -> list[dict]:
    """
    Return `n` problems as dicts: {"idx", "question", "gold", "solution"}.
    `idx` is the row index in the original split, so any result can be traced back to the dataset.
    """
    ds = load_dataset("openai/gsm8k", "main", split=split)
    # Sample row indices with a fixed seed -> the same subset every run, on every machine.
    indices = random.Random(seed).sample(range(len(ds)), min(n, len(ds)))
    return [
        {
            "idx": i,
            "question": ds[i]["question"],
            "gold": parse_gold(ds[i]["answer"]),
            "solution": ds[i]["answer"],
        }
        for i in indices
    ]
