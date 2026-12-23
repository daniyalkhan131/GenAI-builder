"""
Run one (or all) prompting techniques on the fixed GSM8K evaluation subset.

Examples (run from inside 01_prompting/):
    python run.py --technique direct
    python run.py --technique zero_shot_cot --limit 10       # quick check on 10 questions
    python run.py --technique all                             # everything, one after another

Results go to results/<technique>.jsonl (per question) and results/summary.csv (one row per run).
"""

import argparse
import os
import sys
import time
from pathlib import Path

# PAL starts a subprocess per answer; this silences the tokenizer's "process was forked" warning.
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Make the shared `common/` package (one folder up) importable from this sub-folder.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.data import load_gsm8k  # noqa: E402
from common.evaluate import save_results  # noqa: E402
from common.model import DEFAULT_MODEL, LLM  # noqa: E402
from techniques import TECHNIQUES  # noqa: E402

RESULTS_DIR = Path(__file__).parent / "results"


def parse_args():
    p = argparse.ArgumentParser(description="Method 1: prompting techniques on GSM8K")
    p.add_argument("--technique", required=True, choices=[*TECHNIQUES, "all"])
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--n", type=int, default=200, help="size of the fixed GSM8K test subset")
    p.add_argument("--limit", type=int, default=None, help="only use the first N questions of the subset (quick tests)")
    p.add_argument("--batch-size", type=int, default=16, help="sequences generated in parallel (16 is fast and safe on an 8 GB Mac)")
    p.add_argument("--max-new-tokens", type=int, default=512, help="cap on tokens per generated answer")
    # Technique-specific settings
    p.add_argument("--temperature", type=float, default=0.7, help="sampling temperature (self-consistency, ToT proposals)")
    p.add_argument("--num-samples", type=int, default=5, help="self-consistency: reasoning chains per question")
    p.add_argument("--refine-iters", type=int, default=1, help="self-refine: feedback + rewrite rounds")
    p.add_argument("--tot-k", type=int, default=3, help="ToT: candidate next steps sampled per state")
    p.add_argument("--tot-breadth", type=int, default=2, help="ToT: states kept after each depth")
    p.add_argument("--tot-depth", type=int, default=8, help="ToT: maximum number of reasoning steps")
    p.add_argument("--tot-step-tokens", type=int, default=80, help="ToT/ReAct: max tokens for one step")
    p.add_argument("--react-max-steps", type=int, default=8, help="ReAct: maximum Thought/Action rounds")
    return p.parse_args()


def main():
    cfg = parse_args()
    problems = load_gsm8k(split="test", n=cfg.n)
    if cfg.limit:
        problems = problems[: cfg.limit]
    questions = [p["question"] for p in problems]

    llm = LLM(cfg.model)
    print(f"Model {cfg.model} on {llm.device} | {len(questions)} questions")

    # Results of quick --limit runs go to a separate folder so they don't mix with full runs.
    out_dir = RESULTS_DIR if not cfg.limit else RESULTS_DIR / f"limit_{cfg.limit}"
    # Keep results of a different model apart too (e.g. results/Qwen2.5-1.5B-Instruct/).
    if cfg.model != DEFAULT_MODEL:
        out_dir = out_dir / cfg.model.split("/")[-1]

    names = list(TECHNIQUES) if cfg.technique == "all" else [cfg.technique]
    for name in names:
        print(f"\n=== {name} ===")
        llm.tokens_generated = 0
        start = time.time()
        outputs = TECHNIQUES[name](llm, questions, cfg)
        save_results(out_dir, name, problems, outputs, cfg.model, time.time() - start, llm.tokens_generated)


if __name__ == "__main__":
    main()
