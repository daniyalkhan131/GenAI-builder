"""
All prompt text used by the prompting techniques, kept in one place so it is easy to read and tweak.

Every technique asks the model to finish with "The answer is <number>." so that
common/evaluate.py:extract_answer can reliably find the final answer.
"""

ANSWER_FORMAT = "End your response with 'The answer is <number>.'"

# ---------------------------------------------------------------------------------------------
# 0. Direct answer (baseline: NO reasoning allowed)
# ---------------------------------------------------------------------------------------------
DIRECT_SYSTEM = "Answer the math question with only the final number. Do not explain."
# Pre-written start of the reply, so the model must output the number right away.
DIRECT_PREFIX = "The answer is"

# ---------------------------------------------------------------------------------------------
# 1. Zero-shot CoT (Kojima et al., 2022): the magic phrase is "Let's think step by step."
# ---------------------------------------------------------------------------------------------
ZERO_SHOT_COT_SUFFIX = f"\nLet's think step by step. {ANSWER_FORMAT}"

# ---------------------------------------------------------------------------------------------
# 2. Few-shot CoT (Wei et al., 2022): the 8 hand-written exemplars from the original paper's
#    GSM8K prompt. Each solution shows its work and ends with "The answer is N."
# ---------------------------------------------------------------------------------------------
COT_EXEMPLARS = [
    (
        "There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done, there will be 21 trees. How many trees did the grove workers plant today?",
        "There are 15 trees originally. Then there were 21 trees after some more were planted. So there must have been 21 - 15 = 6. The answer is 6.",
    ),
    (
        "If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?",
        "There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5. The answer is 5.",
    ),
    (
        "Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?",
        "Originally, Leah had 32 chocolates. Her sister had 42. So in total they had 32 + 42 = 74. After eating 35, they had 74 - 35 = 39. The answer is 39.",
    ),
    (
        "Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. How many lollipops did Jason give to Denny?",
        "Jason started with 20 lollipops. Then he had 12 after giving some to Denny. So he gave Denny 20 - 12 = 8. The answer is 8.",
    ),
    (
        "Shawn has five toys. For Christmas, he got two toys each from his mom and dad. How many toys does he have now?",
        "Shawn started with 5 toys. If he got 2 toys each from his mom and dad, then that is 4 more toys. 5 + 4 = 9. The answer is 9.",
    ),
    (
        "There were nine computers in the server room. Five more computers were installed each day, from monday to thursday. How many computers are now in the server room?",
        "There were originally 9 computers. For each of 4 days, 5 more computers were added. So 5 * 4 = 20 computers were added. 9 + 20 is 29. The answer is 29.",
    ),
    (
        "Michael had 58 golf balls. On tuesday, he lost 23 golf balls. On wednesday, he lost 2 more. How many golf balls did he have at the end of wednesday?",
        "Michael started with 58 golf balls. After losing 23 on tuesday, he had 58 - 23 = 35. After losing 2 more, he had 35 - 2 = 33 golf balls. The answer is 33.",
    ),
    (
        "Olivia has $23. She bought five bagels for $3 each. How much money does she have left?",
        "Olivia had 23 dollars. 5 bagels for 3 dollars each will be 5 x 3 = 15 dollars. So she has 23 - 15 dollars left. 23 - 15 is 8. The answer is 8.",
    ),
]

# ---------------------------------------------------------------------------------------------
# 4. Plan-and-Solve (Wang et al., 2023, the "PS+" trigger sentence)
# ---------------------------------------------------------------------------------------------
PLAN_AND_SOLVE_SUFFIX = (
    "\nLet's first understand the problem, extract relevant variables and their corresponding numerals, "
    "and devise a plan. Then, let's carry out the plan, calculate intermediate variables "
    "(pay attention to correct numerical calculation and commonsense), solve the problem step by step, "
    f"and show the answer. {ANSWER_FORMAT}"
)

# ---------------------------------------------------------------------------------------------
# 5. Program-of-Thought / PAL (Gao et al., 2022): the model writes Python, Python does the math.
# ---------------------------------------------------------------------------------------------
PAL_SYSTEM = (
    "Solve the math problem by writing a Python function named solution() that returns the final "
    "numeric answer. Use variables with meaningful names. Output only the code in a ```python block."
)

PAL_EXEMPLARS = [
    (
        "Olivia has $23. She bought five bagels for $3 each. How much money does she have left?",
        "```python\ndef solution():\n    money_initial = 23\n    bagels = 5\n    bagel_cost = 3\n"
        "    money_spent = bagels * bagel_cost\n    money_left = money_initial - money_spent\n    return money_left\n```",
    ),
    (
        "Michael had 58 golf balls. On tuesday, he lost 23 golf balls. On wednesday, he lost 2 more. How many golf balls did he have at the end of wednesday?",
        "```python\ndef solution():\n    golf_balls_initial = 58\n    golf_balls_lost_tuesday = 23\n"
        "    golf_balls_lost_wednesday = 2\n"
        "    golf_balls_left = golf_balls_initial - golf_balls_lost_tuesday - golf_balls_lost_wednesday\n"
        "    return golf_balls_left\n```",
    ),
    (
        "There were nine computers in the server room. Five more computers were installed each day, from monday to thursday. How many computers are now in the server room?",
        "```python\ndef solution():\n    computers_initial = 9\n    computers_per_day = 5\n    num_days = 4  # monday to thursday\n"
        "    computers_added = computers_per_day * num_days\n    computers_total = computers_initial + computers_added\n"
        "    return computers_total\n```",
    ),
]

# ---------------------------------------------------------------------------------------------
# 6. Self-Refine (Madaan et al., 2023): answer -> self-feedback -> refined answer
# ---------------------------------------------------------------------------------------------
REFINE_FEEDBACK = (
    "Question: {question}\n\nProposed solution:\n{solution}\n\n"
    "Check every step and every calculation of the proposed solution carefully. "
    "If you find a mistake, explain exactly what is wrong. "
    "If the solution is completely correct, reply with exactly: ALL CORRECT"
)
REFINE_REWRITE = (
    "Question: {question}\n\nPrevious solution:\n{solution}\n\nFeedback on the previous solution:\n{feedback}\n\n"
    f"Using the feedback, write a corrected solution. Let's think step by step. {ANSWER_FORMAT}"
)
# The feedback is considered "no problems found" if it contains this marker.
REFINE_STOP_MARKER = "ALL CORRECT"

# ---------------------------------------------------------------------------------------------
# 7. Tree-of-Thoughts (Yao et al., 2023): reasoning = search over steps, model judges each step
# ---------------------------------------------------------------------------------------------
TOT_SYSTEM = (
    "Solve the math problem step by step. Write exactly one short reasoning step per line, "
    "with no blank lines. When you know the result, write a final line: The answer is <number>."
)
# The model is asked to judge a partial solution; we read P("Yes") from its next-token probabilities.
TOT_VALUE = (
    "Question: {question}\n\nPartial solution so far:\n{partial}\n"
    "Are all the steps so far correct and useful for solving the question? Answer Yes or No."
)

# ---------------------------------------------------------------------------------------------
# 8. ReAct (Yao et al., 2022): interleave Thought / Action / Observation with a calculator tool
# ---------------------------------------------------------------------------------------------
REACT_SYSTEM = (
    "Solve the math problem by interleaving Thought, Action and Observation lines.\n"
    "Available actions:\n"
    "  calculate[<arithmetic expression>]  - computes the expression, e.g. calculate[(23 - 5) * 3]\n"
    "  finish[<number>]                    - gives the final answer and ends the task\n"
    "After each calculate action you will receive an Observation with the result. "
    "Use only numbers and + - * / ( ) inside calculate."
)
REACT_EXEMPLARS = [
    (
        "Olivia has $23. She bought five bagels for $3 each. How much money does she have left?",
        "Thought: First find how much the bagels cost in total.\n"
        "Action: calculate[5 * 3]\n"
        "Observation: 15\n"
        "Thought: Subtract the cost from the money she had.\n"
        "Action: calculate[23 - 15]\n"
        "Observation: 8\n"
        "Thought: She has 8 dollars left.\n"
        "Action: finish[8]",
    ),
    (
        "There were nine computers in the server room. Five more computers were installed each day, from monday to thursday. How many computers are now in the server room?",
        "Thought: Monday to thursday is 4 days, so find how many computers were added.\n"
        "Action: calculate[5 * 4]\n"
        "Observation: 20\n"
        "Thought: Add them to the original 9 computers.\n"
        "Action: calculate[9 + 20]\n"
        "Observation: 29\n"
        "Thought: There are 29 computers now.\n"
        "Action: finish[29]",
    ),
]


def few_shot_messages(exemplars: list[tuple[str, str]], question: str, system: str | None = None) -> list[dict]:
    """
    Build a chat where each exemplar is a past (user question, assistant answer) turn,
    followed by the real question. Multi-turn exemplars match how instruct models were trained.
    """
    messages = [{"role": "system", "content": system}] if system else []
    for q, a in exemplars:
        messages += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    messages.append({"role": "user", "content": question})
    return messages
