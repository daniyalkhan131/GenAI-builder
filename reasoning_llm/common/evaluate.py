"""
Answer extraction, scoring and saving results. Shared by every method.
"""

import csv
import json
import re
import time
from collections import Counter
from pathlib import Path

# A number such as -12, 1,000, 3.5 (commas allowed as thousands separators, no trailing dot).
NUMBER = r"-?\d[\d,]*(?:\.\d+)?"

# Places where a model typically states its final answer, tried in this order.
# If none match, we fall back to the last number in the text.
ANSWER_PATTERNS = [
    rf"answer is[:\s]*\$?\s*\**\s*({NUMBER})",  # "The answer is $18."  /  "the answer is: **18**"
    rf"\\boxed\{{\s*\$?\s*({NUMBER})",           # LaTeX: \boxed{18}
    rf"####\s*\$?\s*({NUMBER})",                 # GSM8K style: #### 18
    rf"finish\[\s*\$?\s*({NUMBER})",             # ReAct style: finish[18]
]


def extract_answer(text: str) -> str | None:
    """Pull the final numeric answer out of a model's free-text output (None if no number at all)."""
    if not text:
        return None
    for pattern in ANSWER_PATTERNS:
        matches = re.findall(pattern, text, flags=re.IGNORECASE)
        if matches:
            return matches[-1]  # the last stated answer wins
    numbers = re.findall(NUMBER, text)
    return numbers[-1] if numbers else None


def to_float(num: str | None) -> float | None:
    """'1,000' -> 1000.0 ; None or garbage -> None."""
    if num is None:
        return None
    try:
        return float(str(num).replace(",", "").strip())
    except ValueError:
        return None


def is_correct(pred: str | None, gold: str) -> bool:
    """Numeric comparison, so '18', '18.0' and '18.00' all count as equal."""
    p, g = to_float(pred), to_float(gold)
    return p is not None and g is not None and abs(p - g) < 1e-6


def majority_vote(answers: list[str | None]) -> str | None:
    """Most common answer among samples (compared numerically). None if no sample had a number."""
    values = [to_float(a) for a in answers]
    values = [v for v in values if v is not None]
    if not values:
        return None
    best = Counter(values).most_common(1)[0][0]
    return str(int(best)) if best.is_integer() else str(best)


def save_results(
    out_dir: Path,
    technique: str,
    problems: list[dict],
    outputs: list[dict],
    model_name: str,
    seconds: float,
    tokens_generated: int,
) -> float:
    """
    Score `outputs` against `problems` and write two files in `out_dir`:
      <technique>.jsonl : one line per question (question, gold, prediction, full model output, ...)
      summary.csv       : one row per run (technique, accuracy, cost), appended to keep history
    Returns the accuracy.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    n_correct = 0
    with open(out_dir / f"{technique}.jsonl", "w") as f:
        for prob, out in zip(problems, outputs):
            correct = is_correct(out["pred"], prob["gold"])
            n_correct += correct
            record = {"idx": prob["idx"], "question": prob["question"], "gold": prob["gold"], "correct": correct, **out}
            f.write(json.dumps(record) + "\n")

    n = len(problems)
    accuracy = n_correct / n
    summary_path = out_dir / "summary.csv"
    is_new = not summary_path.exists()
    with open(summary_path, "a", newline="") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(["timestamp", "technique", "model", "n", "accuracy", "tokens_per_question", "seconds"])
        writer.writerow(
            [time.strftime("%Y-%m-%d %H:%M"), technique, model_name, n, f"{accuracy:.3f}", round(tokens_generated / n), round(seconds)]
        )

    print(f"[{technique}] accuracy = {n_correct}/{n} = {accuracy:.1%} | "
          f"{tokens_generated / n:.0f} tokens/question | {seconds:.0f}s")
    return accuracy
