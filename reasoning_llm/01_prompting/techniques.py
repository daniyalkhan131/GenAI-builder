"""
The prompting techniques of Method 1. None of them change the model's weights; they only change
WHAT we ask the model and HOW we use its outputs.

Every technique has the same signature:
    technique(llm, questions: list[str], cfg) -> list[dict]
and returns, for each question, a dict with at least:
    "pred":   the extracted final answer (string) or None
    "output": the full text the model produced (for inspection in results/<technique>.jsonl)
"""

import re

import prompts as P
from tools import calculate, extract_code, run_python

from common.evaluate import extract_answer, majority_vote


def _user(content: str) -> list[dict]:
    """A chat with a single user message."""
    return [{"role": "user", "content": content}]


# ---------------------------------------------------------------------------------------------
# 0. Direct answer: baseline with no reasoning at all
# ---------------------------------------------------------------------------------------------
def direct(llm, questions, cfg):
    """
    Ask for only the number. Tells us how well the model does WITHOUT a scratchpad.
    The small model tends to ignore "do not explain" and starts reasoning anyway, so we pre-write
    the start of its reply ("The answer is") to force it to commit to a number immediately.
    """
    prefix = P.DIRECT_PREFIX
    prompts = [llm.chat_prompt([{"role": "system", "content": P.DIRECT_SYSTEM}, *_user(q)], assistant_prefix=prefix)
               for q in questions]
    outs = llm.generate(prompts, max_new_tokens=16, batch_size=cfg.batch_size, show_progress=True)
    return [{"pred": extract_answer(prefix + o), "output": prefix + o} for o in outs]


# ---------------------------------------------------------------------------------------------
# 1. Zero-shot chain of thought
# ---------------------------------------------------------------------------------------------
def zero_shot_cot(llm, questions, cfg):
    """Append 'Let's think step by step.' so the model writes out its reasoning before answering."""
    prompts = [llm.chat_prompt(_user(q + P.ZERO_SHOT_COT_SUFFIX)) for q in questions]
    outs = llm.generate(prompts, max_new_tokens=cfg.max_new_tokens, batch_size=cfg.batch_size, show_progress=True)
    return [{"pred": extract_answer(o), "output": o} for o in outs]


# ---------------------------------------------------------------------------------------------
# 2. Few-shot chain of thought
# ---------------------------------------------------------------------------------------------
def few_shot_cot(llm, questions, cfg):
    """Show 8 worked examples first; the model imitates their step-by-step style."""
    prompts = [llm.chat_prompt(P.few_shot_messages(P.COT_EXEMPLARS, q)) for q in questions]
    outs = llm.generate(prompts, max_new_tokens=cfg.max_new_tokens, batch_size=cfg.batch_size, show_progress=True)
    return [{"pred": extract_answer(o), "output": o} for o in outs]


# ---------------------------------------------------------------------------------------------
# 3. Self-consistency
# ---------------------------------------------------------------------------------------------
def self_consistency(llm, questions, cfg):
    """
    Sample `cfg.num_samples` different reasoning chains (temperature > 0 makes them differ),
    then return the most common final answer. Wrong chains scatter, right chains agree.
    """
    prompts = [llm.chat_prompt(_user(q + P.ZERO_SHOT_COT_SUFFIX)) for q in questions]
    # Each batch holds batch_size * num_samples sequences, so shrink the prompt batch to keep memory flat.
    prompt_batch = max(1, cfg.batch_size // cfg.num_samples)
    samples = llm.generate(
        prompts, max_new_tokens=cfg.max_new_tokens, temperature=cfg.temperature,
        num_samples=cfg.num_samples, batch_size=prompt_batch, show_progress=True,
    )
    results = []
    for chains in samples:
        answers = [extract_answer(c) for c in chains]
        results.append({"pred": majority_vote(answers), "sample_answers": answers, "output": chains})
    return results


# ---------------------------------------------------------------------------------------------
# 4. Plan-and-Solve
# ---------------------------------------------------------------------------------------------
def plan_and_solve(llm, questions, cfg):
    """Ask the model to first extract variables and make a plan, then execute the plan step by step."""
    prompts = [llm.chat_prompt(_user(q + P.PLAN_AND_SOLVE_SUFFIX)) for q in questions]
    outs = llm.generate(prompts, max_new_tokens=cfg.max_new_tokens, batch_size=cfg.batch_size, show_progress=True)
    return [{"pred": extract_answer(o), "output": o} for o in outs]


# ---------------------------------------------------------------------------------------------
# 5. Program-of-Thought / PAL
# ---------------------------------------------------------------------------------------------
def pal(llm, questions, cfg):
    """
    The model writes a Python program instead of prose; Python computes the answer.
    The model only has to get the LOGIC right, the arithmetic is exact.
    """
    prompts = [llm.chat_prompt(P.few_shot_messages(P.PAL_EXEMPLARS, q, system=P.PAL_SYSTEM)) for q in questions]
    outs = llm.generate(prompts, max_new_tokens=cfg.max_new_tokens, batch_size=cfg.batch_size, show_progress=True)
    results = []
    for o in outs:
        code = extract_code(o)
        executed = run_python(code)  # None if the code crashed, timed out, or printed nothing
        results.append({"pred": extract_answer(executed) if executed else None, "code": code,
                        "executed_output": executed, "output": o})
    return results


# ---------------------------------------------------------------------------------------------
# 6. Self-Refine
# ---------------------------------------------------------------------------------------------
def self_refine(llm, questions, cfg):
    """
    Loop: (1) answer with zero-shot CoT, (2) the SAME model critiques its answer,
    (3) if it found a problem, it rewrites the answer using its own critique.
    Repeated up to cfg.refine_iters times. We also store the initial answer to see whether
    refining helped or hurt.
    """
    first = zero_shot_cot(llm, questions, cfg)
    solutions = [r["output"] for r in first]
    history = [[{"step": "initial", "text": s}] for s in solutions]
    active = list(range(len(questions)))  # questions whose solution may still change

    for it in range(cfg.refine_iters):
        if not active:
            break
        print(f"  refine iteration {it + 1}: getting feedback for {len(active)} solutions")
        fb_prompts = [llm.chat_prompt(_user(P.REFINE_FEEDBACK.format(question=questions[i], solution=solutions[i])))
                      for i in active]
        feedbacks = llm.generate(fb_prompts, max_new_tokens=cfg.max_new_tokens, batch_size=cfg.batch_size)

        # Only rewrite the solutions where the model reported a problem.
        to_fix = []
        for i, fb in zip(active, feedbacks):
            history[i].append({"step": f"feedback_{it + 1}", "text": fb})
            if P.REFINE_STOP_MARKER not in fb.upper():
                to_fix.append((i, fb))
        print(f"  refine iteration {it + 1}: rewriting {len(to_fix)} solutions")

        rw_prompts = [llm.chat_prompt(_user(P.REFINE_REWRITE.format(question=questions[i], solution=solutions[i], feedback=fb)))
                      for i, fb in to_fix]
        rewrites = llm.generate(rw_prompts, max_new_tokens=cfg.max_new_tokens, batch_size=cfg.batch_size)
        for (i, _), new in zip(to_fix, rewrites):
            solutions[i] = new
            history[i].append({"step": f"rewrite_{it + 1}", "text": new})
        active = [i for i, _ in to_fix]

    return [
        {"pred": extract_answer(s), "initial_pred": r["pred"], "output": h}
        for s, r, h in zip(solutions, first, history)
    ]


# ---------------------------------------------------------------------------------------------
# 7. Tree-of-Thoughts (breadth-first search over reasoning steps)
# ---------------------------------------------------------------------------------------------
def tree_of_thought(llm, questions, cfg):
    """
    Plain CoT follows ONE path; if an early step is wrong, everything after it is wrong.
    ToT instead keeps several partial solutions alive and expands the best ones:

      frontier = [empty solution]
      repeat up to tot_depth times:
          for every partial solution in the frontier, sample tot_k candidate NEXT steps (one line each)
          score every new partial solution with the model itself: P("Yes" | "are these steps correct?")
          partial solutions whose last line states "The answer is N" are finished -> set aside
          keep only the tot_breadth best unfinished ones as the new frontier
      return the finished solution with the highest score

    Questions are processed one at a time (the tree differs per question); within a question,
    all candidate steps of one depth are generated and scored in one batch.
    """
    results = []
    for qi, question in enumerate(questions):
        print(f"  question {qi + 1}/{len(questions)}", flush=True)
        messages = [{"role": "system", "content": P.TOT_SYSTEM}, *_user(question)]
        frontier = [""]  # each state = the reasoning lines written so far
        finished = []    # (score, state) for states that reached "The answer is ..."
        tree_log = []    # what was explored, for inspection

        for depth in range(cfg.tot_depth):
            # 1) PROPOSE: k different next steps for every state. assistant_prefix makes the model continue the state.
            prompts = [llm.chat_prompt(messages, assistant_prefix=state) for state in frontier]
            proposals = llm.generate(prompts, max_new_tokens=cfg.tot_step_tokens, temperature=cfg.temperature,
                                     num_samples=cfg.tot_k, stop=["\n"], batch_size=cfg.batch_size)
            # dict.fromkeys removes duplicate candidates while keeping their order.
            candidates = list(dict.fromkeys(
                state + step.strip() + "\n"
                for state, steps in zip(frontier, proposals)
                for step in steps if step.strip()
            ))
            if not candidates:
                break

            # 2) EVALUATE: the model judges each partial solution; P(Yes) is the score.
            value_prompts = [llm.chat_prompt(_user(P.TOT_VALUE.format(question=question, partial=c))) for c in candidates]
            scores = [p["Yes"] for p in llm.next_token_probs(value_prompts, ["Yes", "No"], batch_size=cfg.batch_size)]
            tree_log.append([{"state": c, "score": round(s, 3)} for c, s in zip(candidates, scores)])

            # 3) SELECT: finished states go aside; keep the best `tot_breadth` unfinished ones.
            unfinished = []
            for c, s in zip(candidates, scores):
                if re.search(r"answer is", c.strip().splitlines()[-1], flags=re.IGNORECASE):
                    finished.append((s, c))
                else:
                    unfinished.append((s, c))
            unfinished.sort(key=lambda x: x[0], reverse=True)
            frontier = [c for _, c in unfinished[: cfg.tot_breadth]]
            if not frontier:
                break

        # Best finished solution; if none finished within the depth limit, fall back to the best partial one.
        pool = finished or [(0.0, c) for c in frontier]
        best_score, best = max(pool, key=lambda x: x[0]) if pool else (0.0, "")
        results.append({"pred": extract_answer(best), "score": best_score, "output": best, "tree": tree_log})
    return results


# ---------------------------------------------------------------------------------------------
# 8. ReAct (Reason + Act with a calculator tool)
# ---------------------------------------------------------------------------------------------
ACTION_RE = re.compile(r"Action:\s*(\w+)\[(.*?)\]")


def react(llm, questions, cfg):
    """
    The model writes 'Thought: ...' then 'Action: calculate[expr]'. We STOP generation there,
    run the calculator ourselves, append 'Observation: <result>' to the transcript and let the
    model continue. This repeats until the model calls finish[N] (or runs out of steps).
    All questions advance together, one step per loop, so generation stays batched.
    """
    transcripts = [""] * len(questions)
    preds = [None] * len(questions)
    active = list(range(len(questions)))

    for step in range(cfg.react_max_steps):
        if not active:
            break
        print(f"  step {step + 1}: {len(active)} questions still running", flush=True)
        prompts = [
            llm.chat_prompt(P.few_shot_messages(P.REACT_EXEMPLARS, questions[i], system=P.REACT_SYSTEM),
                            assistant_prefix=transcripts[i])
            for i in active
        ]
        # Stop before the model invents its own Observation: observations must come from the real tool.
        outs = llm.generate(prompts, max_new_tokens=cfg.tot_step_tokens * 2, stop=["Observation:"],
                            batch_size=cfg.batch_size)

        still_active = []
        for i, out in zip(active, outs):
            match = ACTION_RE.search(out)
            if not match:  # no action written: the model is done (or confused); keep what it said
                transcripts[i] += out
                preds[i] = extract_answer(out)
                continue
            # Keep text only up to the end of the first action (ignore anything the model wrote after it).
            transcripts[i] += out[: match.end()] + "\n"
            action, arg = match.group(1).lower(), match.group(2)
            if action == "finish":
                preds[i] = extract_answer(arg)
            else:
                observation = calculate(arg) if action == "calculate" else f"Error: unknown action '{action}'"
                transcripts[i] += f"Observation: {observation}\n"
                still_active.append(i)
        active = still_active

    # Questions that never called finish[]: use the last number they produced.
    for i in active:
        preds[i] = extract_answer(transcripts[i])
    return [{"pred": p, "num_tool_calls": t.count("Observation:"), "output": t} for p, t in zip(preds, transcripts)]


# Name -> function, in the order they are run by `--technique all`.
TECHNIQUES = {
    "direct": direct,
    "zero_shot_cot": zero_shot_cot,
    "few_shot_cot": few_shot_cot,
    "self_consistency": self_consistency,
    "plan_and_solve": plan_and_solve,
    "pal": pal,
    "self_refine": self_refine,
    "tree_of_thought": tree_of_thought,
    "react": react,
}
