# Method 1: Prompting-only reasoning (no training)

We give a small, normal chat model (**Qwen2.5-0.5B-Instruct**) reasoning ability **only by changing the prompt
and how we use its outputs**. The weights are never touched. These numbers are the **baseline** that every
later method (SFT, GRPO, ...) has to beat. See the main [README](../README.md#1-prompting-only-methods-no-training) for the theory.

## Setup

| | |
|---|---|
| Model | `Qwen/Qwen2.5-0.5B-Instruct` (bfloat16, ~1 GB, runs on the Mac GPU via `mps`) |
| Data | GSM8K test split, a **fixed random subset of 200** questions (seed 42), same subset for every method |
| Metric | accuracy = final number equals the gold number |
| Cost metric | generated tokens per question (more thinking = more compute) |

Environment: conda env `genAI` + `pip install -r ../requirements.txt`.

## How to run

```bash
conda activate genAI
cd reasoning_llm/01_prompting

python run.py --technique direct                    # one technique on the 200 questions
python run.py --technique react --limit 10          # quick check on 10 questions (saved in results/limit_10/)
python run.py --technique all                       # every technique, one after another
python run.py --technique few_shot_cot --model Qwen/Qwen2.5-1.5B-Instruct   # bigger model, saved separately
```

Outputs:
- `results/<technique>.jsonl`: one line per question: question, gold, prediction, correct, and the **full model output** (read these to see *how* the model reasons and fails)
- `results/summary.csv`: one row per run: accuracy, tokens/question, seconds

Approximate time on an M2 / 8 GB for 200 questions: direct ≈ 1 min, zero-shot / few-shot / plan-and-solve / PAL / ReAct ≈ 5–15 min each,
self-refine ≈ 20 min, self-consistency ≈ 45 min, Tree-of-Thoughts ≈ 1.5 h.

## Files

| File | What it contains |
|---|---|
| `run.py` | Command line entry point: loads data + model, runs techniques, saves results |
| `techniques.py` | One function per technique (all share the signature `technique(llm, questions, cfg)`) |
| `prompts.py` | Every prompt template and few-shot exemplar |
| `tools.py` | Safe calculator (ReAct) and a sandboxed Python runner (PAL) |
| `../common/model.py` | Model loading, chat formatting, batched generation, Yes/No probability scoring |
| `../common/data.py` | Fixed GSM8K subset loader |
| `../common/evaluate.py` | Final-answer extraction, majority vote, scoring, saving results |

## The techniques and how each one is implemented

| # | `--technique` | Idea | How the code does it |
|---|---|---|---|
| 0 | `direct` | **Baseline**: no reasoning allowed | System prompt "answer with only the number", max 16 new tokens |
| 1 | `zero_shot_cot` | "Let's think step by step" makes the model write a scratchpad | Suffix appended to the question; greedy decoding |
| 2 | `few_shot_cot` | Imitate 8 worked examples | The 8 exemplars of Wei et al. (2022) given as previous chat turns |
| 3 | `self_consistency` | Sample several chains, majority-vote the answer | 5 samples at temperature 0.7, vote over extracted numbers |
| 4 | `plan_and_solve` | Make a plan first, then execute it | The "PS+" trigger sentence of Wang et al. (2023) |
| 5 | `pal` | Model writes Python, Python does the math | 3 code exemplars; the code runs in a separate process with a 5 s timeout |
| 6 | `self_refine` | Model critiques and fixes its own answer | CoT answer, then a feedback prompt; rewrite only if the feedback is not "ALL CORRECT" |
| 7 | `tree_of_thought` | Search over reasoning steps instead of one path | Breadth-first search (see below) |
| 8 | `react` | Interleave reasoning with tool calls | Thought / Action / Observation loop with a calculator (see below) |

### Tree-of-Thoughts in detail

Normal CoT commits to one chain: one wrong early step ruins everything after it. ToT keeps several partial solutions:

```
frontier = [""]                                  # partial solutions (one reasoning step per line)
for depth in 1..tot_depth:
    PROPOSE : for each state, sample tot_k possible next lines (generation stops at "\n")
    EVALUATE: ask the model "are the steps so far correct? Yes/No" and read P(Yes) from
              its next-token probabilities (one forward pass, no generation): this is the score
    SELECT  : states whose last line says "The answer is N" are finished;
              keep the tot_breadth best unfinished states as the new frontier
answer = finished state with the highest score
```
Settings: `--tot-k 3 --tot-breadth 2 --tot-depth 8` (defaults). Each question explores up to 6 candidates per depth.

**Why it's expected to struggle at 0.5B:** the search is only as good as the evaluator, and here the evaluator is
the same tiny model. In a quick test it gave "Is 2+2=4?" only P(Yes)=0.38. Method 2 will replace this self-judge
with proper verifiers / reward models.

### ReAct in detail

```
Thought: First find how much the bagels cost in total.
Action: calculate[5 * 3]          <- generation is STOPPED here ("Observation:" is a stop string)
Observation: 15                   <- written by OUR code (safe calculator), not by the model
Thought: ...
Action: finish[8]                 <- final answer, loop ends
```
All questions advance one Thought/Action step per loop (batched). Max `--react-max-steps 8` rounds.
The calculator parses the expression into a syntax tree (`ast`) and only allows numbers and `+ - * / // % **`,
so model text can never run arbitrary code. **No API keys or extra config needed.** Method 10 will revisit tool use with training.

## Notes on answer extraction

`common/evaluate.py:extract_answer` takes, in order: "the answer is N", `\boxed{N}`, `#### N`, `finish[N]`,
otherwise the **last number** in the text. Every prompt asks the model to end with "The answer is N.".
Some "wrong" answers may be extraction misses: check the `output` field in the `.jsonl` files.

## Results (Qwen2.5-0.5B-Instruct, 200 GSM8K test questions)

Run on 2026-12-20, Apple M2 / 8 GB, default settings. Tree-of-Thoughts and ReAct were not run on the full set yet.

| Technique | Accuracy | Tokens / question | Run time | Notes |
|---|---|---|---|---|
| direct | 3.5% | 6 | 26 s | Baseline: no room to reason |
| zero_shot_cot | 44.5% | 276 | 13 min | +41 points just from "Let's think step by step" |
| **few_shot_cot** | **47.0%** | 136 | 17 min | Best result, and with half the tokens of zero-shot |
| self_consistency | 46.5% | 1420 | 2 h 25 min | 5 samples at T=0.7; ~5× tokens for +2 points over zero-shot |
| plan_and_solve | 45.5% | 312 | 15 min | Asking for a plan barely changes anything |
| pal | 29.5% | 129 | 15 min | 43/200 programs crashed or printed nothing |
| self_refine | 44.5% | 280 | 14 min | Identical to zero-shot: the model never found a mistake |
| tree_of_thought | – | – | – | Not run yet (≈ 1.5 h) |
| react | – | – | – | Not run yet |

### What the numbers tell us

1. **Reasoning in text is the single biggest win.** Going from "just the number" (3.5%) to any step-by-step
   prompt (44–47%) is a ~13× improvement. This is the scratchpad effect from Section 0 of the main README.
2. **The style of the prompt barely matters at 0.5B.** Zero-shot, few-shot and plan-and-solve all land within
   2.5 points of each other. The limit is the model's own reasoning ability, not the instruction.
   This is the main motivation for the training methods that follow.
3. **Self-consistency: the right answer is often there, but not in the majority.**
   - A single sampled chain (T=0.7) is right only **33.9%** of the time, lower than the greedy 44.5%, because random sampling adds mistakes.
   - Voting raises that back to 46.5%.
   - At least one of the 5 samples was correct for **125/200 = 62.5%** of questions. The model *can* produce the
     right answer, it just can't produce it *consistently*. A good verifier choosing among samples (Method 2)
     or RL that makes the correct path more likely (Method 5) are exactly the tools for this gap.
4. **PAL hurt** (29.5%). 21.5% of programs failed to run (missing `solution()`, syntax errors, using an undefined
   variable). Of the programs that did run, 59/157 = 37.6% were right, still below CoT: when Python does the arithmetic, the remaining
   errors are *logic* errors, and the 0.5B model makes plenty of them.
5. **Self-refine did nothing.** The model reviewed all 200 of its own solutions and answered "ALL CORRECT"
   every time, including all 111 wrong ones. So zero solutions were rewritten. A 0.5B model cannot
   find its own mistakes without an external signal, which matches the research (Huang et al., 2023, *LLMs cannot self-correct reasoning yet*).

### Takeaway for the next methods
Best prompting baseline to beat: **few-shot CoT, 47.0%**. The 62.5% "at least one of 5 samples is right" ceiling shows
there is a lot of headroom that **better selection (verifiers, Method 2)** and **training (SFT / GRPO, Methods 3–5)** can unlock.
