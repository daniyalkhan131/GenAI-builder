# Reasoning LLM: Turning a Normal Small LLM into a Reasoning Model

Goal of this project: take a small open-source LLM (e.g. Qwen2.5-0.5B/1.5B, Qwen3-0.6B, Llama-3.2-1B, SmolLM2, Gemma-3-1B) and give it the ability to **reason**: to produce a step-by-step "thinking" process before answering, and to get better answers because of it.

This document surveys **every major family of methods** researchers use to do this, with a first-principles explanation of each, so we can pick one (or a combination) to implement.

---

## Table of Contents

0. [First principles: what is "reasoning" in an LLM?](#0-first-principles-what-is-reasoning-in-an-llm)
1. [Prompting-only methods (no training)](#1-prompting-only-methods-no-training)
2. [Test-time compute scaling (search + verifiers, no weight changes)](#2-test-time-compute-scaling-search--verifiers)
3. [Supervised Fine-Tuning on reasoning traces (SFT / Distillation)](#3-supervised-fine-tuning-on-reasoning-traces)
4. [Self-improvement / bootstrapping (STaR family)](#4-self-improvement--bootstrapping-star-family)
5. [Reinforcement Learning with Verifiable Rewards (RLVR): the R1 approach](#5-reinforcement-learning-with-verifiable-rewards-rlvr)
6. [Reward models for reasoning: Outcome vs Process rewards](#6-reward-models-for-reasoning-orm-vs-prm)
7. [Preference optimization for reasoning (DPO family)](#7-preference-optimization-for-reasoning-dpo-family)
8. [RL without external labels (self-rewarding, self-play)](#8-rl-without-external-labels)
9. [On-policy distillation (teacher grades student's own samples)](#9-on-policy-distillation)
10. [Tool-integrated reasoning](#10-tool-integrated-reasoning)
11. [Latent / continuous reasoning (thinking without words)](#11-latent--continuous-reasoning)
12. [Controlling reasoning length & efficiency](#12-controlling-reasoning-length--efficiency)
13. [Full pipelines: how real reasoning models are built](#13-full-pipelines-how-real-models-combine-these)
14. [Comparison table](#14-comparison-table)
15. [What actually works for SMALL models (practical notes)](#15-what-works-for-small-models)
16. [Tools, datasets, and references](#16-tools-datasets-and-references)

---

## 0. First principles: what is "reasoning" in an LLM?

An LLM generates one token at a time. Each token gets a **fixed amount of compute**: one forward pass through all the layers. So if a question needs more computation than one forward pass can do (multi-step arithmetic, logic, planning), the model **cannot** reliably jump straight to the answer.

**Key insight:** if the model writes out intermediate steps, each written token becomes part of the input for the next token. The generated text acts as a **scratchpad / working memory**, and the model gets more forward passes (more compute) before committing to an answer. So:

```
More tokens of thinking  =  more serial computation  =  can solve harder problems
```

A "reasoning model" (OpenAI o1/o3, DeepSeek-R1, Qwen3-thinking, etc.) is a model that has **learned to use this scratchpad well**:
- it breaks problems into steps,
- it checks its own work ("wait, let me verify..."),
- it backtracks when a path fails,
- it spends more tokens on harder problems.

Typical output format:
```
<think>
 ... long step-by-step reasoning, self-checks, backtracking ...
</think>
<answer> final answer </answer>
```

All the methods below are different ways of either:
- **(a) eliciting** this behaviour without changing weights (prompting, search), or
- **(b) teaching** it by changing weights (SFT, RL, preference optimization, distillation), or
- **(c) changing where the thinking happens** (latent reasoning in hidden states instead of tokens).

An important research finding to keep in mind: much evidence suggests RL mostly **sharpens and surfaces reasoning abilities the base model already has** (it increases the probability of good reasoning paths that were already possible) rather than creating brand-new abilities. This is still debated; see [Yue et al., 2025](https://arxiv.org/pdf/2504.13837). The practical consequence: **the base model's quality matters a lot**, especially for small models.

---

## 1. Prompting-only methods (no training)

These change only the **input**, not the weights. Cheap, instant, and a must-have **baseline** to compare against later.

### 1.1 Chain-of-Thought (CoT) prompting: few-shot
**What:** put a few example problems with worked step-by-step solutions in the prompt; the model imitates the format.
**First principle:** LLMs are pattern completers. If the examples "show their work", the model continues the pattern, and the written steps act as a scratchpad (see Section 0).
**Paper:** Wei et al., 2022, *Chain-of-Thought Prompting Elicits Reasoning in LLMs*.

### 1.2 Zero-shot CoT
**What:** just append *"Let's think step by step."*
**First principle:** this phrase shifts the model's next-token distribution toward explanatory text it saw in pretraining (textbooks, tutorials), which naturally contains intermediate steps.
**Paper:** Kojima et al., 2022.

### 1.3 Self-Consistency (majority voting)
**What:** sample N different reasoning chains (temperature > 0), take the **most common final answer**.
**First principle:** there are many wrong ways to reason but correct paths tend to **converge** on the same answer. Errors are scattered; truth clusters. Voting marginalizes over reasoning paths.
**Paper:** Wang et al., 2022.

### 1.4 Decomposition prompting: Least-to-Most, Plan-and-Solve
**What:** first ask the model to break the problem into sub-problems / a plan, then solve each in order.
**First principle:** small sub-problems each fit within what one "chunk" of reasoning can handle; explicit planning reduces skipped steps.

### 1.5 Tree-of-Thoughts (ToT) / Graph-of-Thoughts
**What:** generate several candidate "thoughts" at each step, have the model evaluate them, and explore a tree (BFS/DFS) with backtracking.
**First principle:** turns reasoning into **search**. Plain CoT is a single greedy path; ToT lets you recover from a bad early step.
**Paper:** Yao et al., 2023.

### 1.6 Program-of-Thought / PAL (Program-Aided LM)
**What:** model writes Python code for the reasoning; an interpreter executes it to get the answer.
**First principle:** LLMs are bad at exact arithmetic but good at writing code. Offload computation to a tool that never makes arithmetic mistakes.

### 1.7 Self-Refine / Reflexion / Self-Critique
**What:** model answers, then critiques its own answer, then revises (loop).
**First principle:** verifying is often easier than generating. *Caveat:* without an external signal, small models often fail to find their own mistakes, or "fix" correct answers into wrong ones.

### 1.8 ReAct (Reason + Act)
**What:** interleave "Thought:" lines with "Action:" (tool calls, search) and "Observation:" lines.
**First principle:** reasoning grounded in real external feedback, not just the model's own beliefs.

> **Limit of prompting:** small models (< 3B) benefit much less from CoT prompting than big ones. CoT was originally observed as an "emergent" ability of large models. This is the main reason to *train* reasoning into small models.

---

## 2. Test-time compute scaling (search + verifiers)

Still **no change to the policy model's weights**, but we spend more compute at inference time, often with a separate scorer.

### 2.1 Best-of-N with a verifier / reward model
**What:** sample N solutions; a verifier (reward model, or a rule-based checker, or unit tests) scores each; return the best.
**First principle:** generation is noisy; if P(correct) per sample is p, then the probability at least one of N is correct is `1 - (1-p)^N`, which grows fast. You just need a good way to **pick** the correct one.

### 2.2 Beam search / step-level search guided by a Process Reward Model
**What:** expand reasoning step by step; a **PRM** scores each partial solution; keep only the top-k beams.
**First principle:** prune bad paths early instead of wasting tokens on full wrong solutions.

### 2.3 Monte-Carlo Tree Search (MCTS)
**What:** treat each reasoning step as a move in a game; use rollouts to estimate the value of each step (AlphaGo-style). Examples: rStar / rStar-Math (Microsoft), which made small 1.5B–7B models strong at math with MCTS + self-evolved PRM.
**First principle:** estimate "how good is this partial reasoning" by simulating many completions from it.

### 2.4 Sequential revision & budget forcing (s1)
**What:** control how long the model thinks. **s1** (Muennighoff et al., 2025): if the model tries to stop thinking too early, append **"Wait"** to force it to keep reasoning (it often then catches its own error); to cap cost, force-insert the end-of-thinking token.
**First principle:** more thinking tokens = more compute; "Wait" is a cheap trigger for self-verification.

> **Key result (Snell et al., 2024, *Scaling LLM Test-Time Compute Optimally*):** with smart test-time search, a small model can sometimes match a model ~14× larger on problems of easy/medium difficulty.

---

## 3. Supervised Fine-Tuning on reasoning traces

Now we **change the weights**. Simplest training method: show the model examples of `question → <think>long reasoning</think> answer` and train with normal next-token cross-entropy loss.

### 3.1 Distillation from a stronger reasoning model (most popular for small models)
**What:** take a big reasoning model (DeepSeek-R1, QwQ, Qwen3, etc.), have it generate reasoning traces for many problems, **filter for correct answers**, then SFT the small model on those traces.
**First principle:** the small model learns to **imitate the reasoning process** (the *thinking style*: decomposition, self-checking, backtracking), not just the final answers. This is "knowledge distillation" at the sequence level.
**Evidence:** DeepSeek-R1 paper: their **R1-Distill-Qwen-1.5B** (trained only with SFT on 800K R1 samples) beat much larger non-reasoning models on math. They explicitly found **distillation into small models beats running RL directly on small models** ([R1 paper discussion](https://arxiv.org/pdf/2505.14216)).
**Datasets:** OpenR1-Math, OpenThoughts, Bespoke-Stratos-17k, NuminaMath-CoT, LIMO, s1K.

### 3.2 "Less is more": tiny high-quality SFT (s1, LIMO)
**What:** **s1** used just **1,000** carefully chosen hard problems with traces; **LIMO** used ~800. Both got huge reasoning gains on a 32B model.
**First principle:** the base model already "knows" the math from pretraining; SFT just needs to **unlock the format and habit** of long, careful thinking. Quality and difficulty of examples matter more than quantity.
**Caveat:** works best on strong base models; tiny models usually need more data.

### 3.3 Regular CoT fine-tuning (pre-o1 style)
**What:** SFT on short step-by-step solutions (e.g. GSM8K human-written solutions, MetaMath, NuminaMath).
**First principle:** same imitation idea, but with short "textbook" solutions instead of long self-verifying traces. Cheaper, less powerful.

**Pros of SFT:** simple, stable, cheap, works great for small models.
**Cons:** needs a teacher or data; the student only imitates, so it may copy surface patterns (e.g. says "wait" without actually verifying) and can't easily exceed the teacher.

---

## 4. Self-improvement / bootstrapping (STaR family)

Middle ground between SFT and RL: the model **generates its own training data**, filtered by correctness.

### 4.1 STaR: Self-Taught Reasoner (Zelikman et al., 2022)
**Loop:**
1. Model generates reasoning + answer for each training question.
2. Keep only the ones that got the **correct answer**.
3. For wrong ones, give the model the correct answer as a hint and ask it to produce a rationale ("rationalization").
4. Fine-tune on the kept rationales. Repeat.

**First principle:** "if a reasoning chain led to the right answer, it's probably decent reasoning; learn from it." This is equivalent to a simple form of policy-gradient RL with a 0/1 reward.

### 4.2 Rejection Sampling Fine-Tuning (RFT) / ReST / ReST-EM / Expert Iteration
**What:** same idea at scale: sample many solutions per question, keep correct ones, SFT, repeat. ReST-EM (Google) showed this as an EM algorithm.
**First principle:** E-step = generate and filter by reward; M-step = maximize likelihood of the good samples.

### 4.3 Quiet-STaR
**What:** model learns to generate hidden "thoughts" after **every token** of general text, trained by whether the thought helps predict future text.
**First principle:** reasoning as a general skill learned from unstructured text, not only Q&A datasets.

---

## 5. Reinforcement Learning with Verifiable Rewards (RLVR)

This is **the method behind DeepSeek-R1 and most modern reasoning models**. It's the most exciting one and the core of "reasoning LLM" research since 2025.

### 5.1 The core idea
**What:** give the model problems whose answers can be **automatically checked** (math with a known number, code with unit tests, puzzles like Countdown/Sudoku). The model generates reasoning + answer; a **rule-based reward function** gives:
- **accuracy reward:** +1 if the final answer is correct, 0 otherwise,
- **format reward:** small bonus if it uses `<think>...</think><answer>...</answer>` correctly.

Then use a policy-gradient RL algorithm to increase the probability of the token sequences that got high reward.

**First principle:**
- Nobody tells the model *how* to reason. We only reward *outcomes*.
- RL pushes up the probability of whatever reasoning led to correct answers, and pushes down whatever led to wrong ones.
- Over training, behaviours that *help* get the right answer (longer thinking, self-verification, backtracking) get reinforced automatically. DeepSeek called the spontaneous appearance of "wait, let me re-check" the **"aha moment"**.
- Using **rule-based** rewards (not a learned reward model) avoids **reward hacking**: the model can't fool an exact-match checker.

### 5.2 R1-Zero: pure RL straight from the base model
**What:** DeepSeek-R1-Zero applied RL directly to the **base** (not instruction-tuned) model, with no SFT at all. It learned to reason on its own; response length grew naturally over training.
**Downside:** messy output, language mixing, poor readability.
**Small-scale reproductions:** **TinyZero** (Countdown game on Qwen2.5-3B, ~$30 of compute), **SimpleRL-Zoo**, **Open-R1**, **Open-Reasoner-Zero**. These showed the "aha moment" appears in models ≥ ~1.5–3B; very small models (0.5B) often learn format but not much real reasoning.

### 5.3 The RL algorithms (how the weights are updated)

All of these are **policy-gradient** methods. Basic formula:

```
gradient ∝ Σ  advantage(response) × ∇ log P(response | prompt)
```

*Advantage* = "how much better was this response than expected?" The algorithms differ mainly in **how they estimate the advantage**:

| Algorithm | How advantage is computed | Notes |
|---|---|---|
| **PPO** (Proximal Policy Optimization) | Trains a separate **critic / value network** to predict expected reward | Classic RLHF algorithm. Needs 4 models in memory (policy, reference, critic, reward). Heavy. |
| **GRPO** (Group Relative Policy Optimization, from DeepSeekMath) | Sample a **group of G answers** for the same question; advantage = `(reward − group mean) / group std` | **No critic needed** → much less memory. The default for reasoning RL. |
| **RLOO** (REINFORCE Leave-One-Out) | Baseline = average reward of the *other* samples in the group | Simple, unbiased, similar to GRPO. |
| **REINFORCE++** | REINFORCE with PPO-style tricks and global batch normalization | Stable, no critic. |
| **Dr. GRPO** | GRPO with length and std normalization removed | Fixes a bias in GRPO that makes wrong answers get longer. |
| **DAPO** (ByteDance) | GRPO + asymmetric clipping ("clip-higher"), dynamic sampling (drop groups that are all-correct/all-wrong), token-level loss, overlong penalty | Fixes entropy collapse and wasted batches. |
| **GSPO** (Qwen) | Importance ratios and clipping at the **sequence** level instead of per token | More stable, especially for MoE models. |
| **VAPO / VinePPO** | Value-based variants with better critics / Monte-Carlo value estimates | Better credit assignment, more complex. |

**GRPO from first principles (the one you'll most likely implement):**
1. Take one question. Sample, say, 8 answers from the current model.
2. Score each: e.g. rewards = `[1, 0, 0, 1, 0, 0, 0, 1]`.
3. Mean = 0.375. Answers with reward 1 get **positive** advantage, those with 0 get **negative** advantage.
4. Increase log-probability of every token in the positive answers, decrease it in the negative ones.
5. A **clipping** term (from PPO) stops any single update from changing the model too much, and an optional **KL penalty** keeps it close to the original model so it doesn't forget language.
6. Repeat on many questions.

Note: if all 8 answers are correct (or all wrong), the advantage is zero and the question gives **no learning signal**. So the task difficulty must match the model: too hard means nothing to learn from. This is the main reason RL is hard on tiny models.

### 5.4 Evolution Strategies (ES) alternative
**What:** instead of gradients through tokens, perturb the **weights** with random noise, measure reward, and move toward perturbations that scored higher. Recent work suggests ES can be competitive with GRPO and may explore more broadly ([2026 paper](https://arxiv.org/pdf/2608.27351)).
**First principle:** black-box optimization; no backprop through the sampled text needed.
**Status:** newer and less proven; mainly a research curiosity for now.

---

## 6. Reward models for reasoning: ORM vs PRM

When answers can't be checked by a rule, or when we want denser feedback, we **learn** a reward model.

### 6.1 Outcome Reward Model (ORM)
**What:** a model trained to predict "is this final solution correct?" Gives one score per full solution.
**First principle:** learned approximation of the rule-based checker. Risk: the policy can learn to fool it (**reward hacking**).

### 6.2 Process Reward Model (PRM)
**What:** scores **each reasoning step**: "is step 3 correct?" Trained on step-level labels.
- **PRM800K** / *Let's Verify Step by Step* (OpenAI, Lightman et al., 2023): human-labeled steps; PRM beat ORM for best-of-N selection.
- **Math-Shepherd**: automatic step labels; a step's label = "how often do completions starting from this step reach the correct answer?" (Monte-Carlo estimation, no humans).

**First principle:** **credit assignment**. With outcome-only rewards, a solution with 9 good steps and 1 bad step just gets 0, and the model doesn't know which step was wrong. A PRM tells it exactly where it went wrong.
**Uses:** guide search (Section 2), or as dense rewards in RL.
**Caveat:** DeepSeek-R1 reported PRMs were hard to scale and prone to reward hacking, so they used rule-based outcome rewards instead.

### 6.3 Generative verifiers / LLM-as-judge
**What:** an LLM writes its own CoT critique of a solution and then outputs a verdict. Used for domains with no exact answer.

---

## 7. Preference optimization for reasoning (DPO family)

**What:** instead of RL with a reward, build **pairs**: for the same question, a correct reasoning chain (chosen) vs. an incorrect one (rejected). Train with **DPO** (Direct Preference Optimization), which increases the likelihood ratio of chosen over rejected, with no RL loop and no reward model.

**First principle:** DPO is mathematically derived from the RLHF objective; it's a closed-form "shortcut" that turns RL into a classification-like loss on pairs.

Variants for reasoning:
- **Iterative RPO** (Pang et al., 2024): DPO + an NLL term on the chosen chain, repeated over iterations with freshly sampled pairs from the model.
- **Step-DPO**: pairs differ at the **first wrong step**, giving step-level preference.
- **KTO / ORPO / SimPO**: variants that need only good/bad labels, no reference model, etc.

**Pros:** simpler and cheaper than online RL. **Cons:** offline (learns from fixed data), so it usually gains less than online RL like GRPO on reasoning.

---

## 8. RL without external labels

What if you have questions but **no answers**? Research from 2025–2026:

### 8.1 TTRL: Test-Time Reinforcement Learning
**What:** sample many answers, take the **majority vote** as a pseudo-label, reward answers that agree with it.
**First principle:** self-consistency (1.3) turned into a training signal. It works because the majority answer is right more often than a random sample.

### 8.2 Intuitor / self-certainty rewards (RLIF)
**What:** reward = the model's own **confidence** (how peaked its output distribution is). Plugs into GRPO in place of the verifier ([Zhao et al., 2025](https://huggingface.co/papers/2505.19590)).
**First principle:** confident, low-entropy reasoning correlates with correct reasoning.
**Caveat:** later work ([PRISM, 2026](https://arxiv.org/html/2601.04700v2)) found these intrinsic signals correlate only weakly with accuracy and become unreliable over long training. Related: **entropy minimization**, which has the same idea and the same risks.

### 8.3 Absolute Zero (self-play)
**What:** the model **proposes its own tasks** (coding problems) and solves them; a code executor verifies. No human data at all ([paper](https://arxiv.org/abs/2505.03335)).
**First principle:** like AlphaZero for reasoning. A proposer is rewarded for tasks that are "learnable" (neither trivial nor impossible); a solver is rewarded for solving them.

### 8.4 One-shot / few-shot RLVR
**What:** findings that RLVR on even **1 training example** (repeated) can significantly improve math reasoning.
**First principle:** supports the "RL elicits latent abilities" view: the model already had the skill, and RL just surfaces the reasoning mode.

### 8.5 SPIN (Self-Play Fine-Tuning)
**What:** the model learns to distinguish its own outputs from human/gold outputs, iteratively, like a GAN with itself.

---

## 9. On-policy distillation

**What:** a hybrid of SFT-distillation (3.1) and RL (5). The **student** generates its own reasoning; the **teacher** scores every token (via KL divergence between teacher and student distributions on the student's own samples). Examples: GKD, MiniLLM, Thinking Machines' "on-policy distillation", Qwen3's small-model training, and **CoDistill-GRPO** for small models ([survey](https://arxiv.org/html/2604.00626v3)).

**First principle:**
- Plain SFT distillation trains on the **teacher's** text, but at inference the student sees **its own** (imperfect) text, a mismatch called **exposure bias**. The student never learns how to recover from its own mistakes.
- On-policy distillation trains on the **student's own samples**, with the teacher giving a **dense per-token signal** (much richer than RL's single 0/1 reward).
- Result: RL-like robustness at a much lower cost. Very promising for small models.

**Requirement:** teacher and student need compatible tokenizers (or extra alignment), and you must run the teacher during training.

---

## 10. Tool-integrated reasoning

**What:** train the model (via SFT or RL) to call tools **inside** its reasoning: a Python interpreter, a calculator, a search engine.
- **ToRA**: SFT on interleaved reasoning + code traces.
- **ReTool, ToRL**: RL where the model can execute code mid-reasoning.
- **Search-R1, R1-Searcher**: RL where the model learns when to search the web.

**First principle:** small models have limited knowledge and weak arithmetic. Let them **delegate** to tools and focus on planning. The rollouts include tool outputs, and only model-generated tokens get gradient.

---

## 11. Latent / continuous reasoning

**What:** the model reasons in its **hidden states** instead of writing tokens ([survey 1](https://arxiv.org/html/2507.06203v2), [survey 2](https://arxiv.org/html/2505.16782v2)).

### 11.1 Coconut: Chain of Continuous Thought (Meta, 2024)
Instead of decoding the last hidden state into a token and feeding that token back, feed the **hidden-state vector itself** back as the next input embedding. Trained with a curriculum that gradually replaces written CoT steps with continuous "thoughts".
**First principle:** a token is a lossy bottleneck (one choice out of the vocabulary). A continuous vector can hold **several possible reasoning paths at once** (like a superposition), enabling breadth-first-style reasoning.

### 11.2 Pause / filler tokens
Add learnable `<pause>` tokens that give the model extra forward passes before answering, without writing meaningful text.

### 11.3 Recurrent depth / looped transformers (e.g. Huginn)
Loop a block of layers many times at inference. Thinking happens in **depth** (more layer passes) instead of **length** (more tokens).

### 11.4 Implicit CoT / internalized CoT
Train with full CoT, then progressively remove steps so the model learns to do them internally.

**Pros:** fewer tokens, so it's faster. **Cons:** reasoning is no longer readable; mostly research-stage; typically needs architecture or training changes, and evidence is mainly on toy/logic tasks.

---

## 12. Controlling reasoning length & efficiency

Reasoning models often **overthink** (thousands of tokens for "2+3"). Methods:
- **Length penalties in RL reward** (e.g. Kimi k1.5 long-to-short, L1 with target length in the prompt).
- **Budget forcing** (s1, Section 2.4).
- **Hybrid thinking modes**: one model with `/think` and `/no_think` switches (Qwen3), trained on a mix of both kinds of data.
- **Model merging**: merge weights of a long-CoT model and a short-answer model.
- **Short-trace SFT / pruned traces**: distill from compressed reasoning.

**First principle:** compute should match difficulty. Reward correctness *per token* rather than correctness alone.

---

## 13. Full pipelines: how real models combine these

**DeepSeek-R1 (the reference recipe):**
1. **Cold-start SFT** on a few thousand clean long-CoT examples (fixes readability).
2. **Reasoning RL** with GRPO + rule-based rewards (+ a language-consistency reward).
3. **Rejection sampling** from the RL model to build ~600K reasoning + ~200K general SFT samples, then **SFT** again.
4. **Final RL** for all scenarios (helpfulness + harmlessness + reasoning).
5. **Distill** into small models (Qwen/Llama 1.5B–70B) with SFT only.

**Typical small-model recipe (2025–2026):**
```
Instruct/base small model
   → SFT on distilled long-CoT traces (cold start)
   → GRPO/DAPO RLVR on verifiable problems matched to model's difficulty
   → (optional) on-policy distillation from a bigger teacher
   → (optional) length control
```

**Qwen3 small models:** trained mostly with **strong-to-weak distillation** (off-policy, then on-policy) from big Qwen3 models, which they reported to be better and far cheaper than running RL on each small model.

---

## 14. Comparison table

| # | Method | Changes weights? | Needs teacher model? | Needs answer labels? | Compute cost | Difficulty to implement | Good for small models? |
|---|---|---|---|---|---|---|---|
| 1 | CoT / prompting | ❌ | ❌ | ❌ | Very low | Very easy | Weak gains |
| 2 | Test-time search (Best-of-N, PRM beam, MCTS, budget forcing) | ❌ | ❌ (needs verifier) | ❌ | High at inference | Easy–Medium | ✅ with a good verifier |
| 3 | SFT / distillation | ✅ | ✅ | ✅ (to filter) | Low–Medium | Easy | ✅✅ **Best ROI** |
| 4 | STaR / rejection sampling FT | ✅ | ❌ | ✅ | Medium | Easy–Medium | ✅ |
| 5 | RLVR (GRPO, DAPO, ...) | ✅ | ❌ | ✅ (verifiable) | Medium–High | Medium | ✅ for ≥1.5B on matched-difficulty tasks |
| 6 | PRM / ORM-guided | ✅ or ❌ | ❌ | ✅ step labels | High | Hard | ⚠️ |
| 7 | DPO-family | ✅ | ❌ | ✅ | Low–Medium | Easy | ✅ moderate gains |
| 8 | Label-free RL (TTRL, Intuitor, Absolute Zero) | ✅ | ❌ | ❌ | Medium–High | Medium–Hard | ⚠️ experimental |
| 9 | On-policy distillation | ✅ | ✅ | ❌ | Medium | Medium | ✅✅ |
| 10 | Tool-integrated reasoning | ✅ | optional | ✅ | Medium | Medium–Hard | ✅ |
| 11 | Latent reasoning (Coconut etc.) | ✅ (+ arch) | ❌ | ✅ (CoT data) | Medium | Hard | ⚠️ research-stage |
| 12 | Length control | ✅ | ❌ | ✅ | Low (add-on) | Easy (add-on) | ✅ |

---

## 15. What works for small models

Practical notes gathered from papers and reproductions:

1. **Distillation (SFT on traces) is the most reliable win** for models ≤ 1.5B. DeepSeek found it better than RL directly on small models.
2. **GRPO on tiny models works only if the task difficulty is right.** If the model gets 0/8 correct on most questions, there's no signal. Start with **GSM8K** (grade-school math) or **Countdown**, not competition math. Recent work notes GRPO "often fails on small models" due to sparse rewards ([survey](https://arxiv.org/html/2604.00626v3)).
3. **Instruct models** follow the `<think>` format faster than base models; **base models** give a more "pure" R1-Zero experiment.
4. **Distillation vs RL results vary by setup.** One small-scale experiment found GRPO-only slightly beat SFT-on-traces ([repo](https://github.com/MaxiRuess/reasoning-distillation-grpo)). Measure both if you can.
5. **Use LoRA** to fit RL training on a single consumer GPU / Colab (TRL and Unsloth both support GRPO + LoRA).
6. **Always measure a baseline first** (zero-shot + CoT prompting accuracy on a held-out test set) so you can tell whether training actually helped.
7. **Watch for reward hacking:** e.g. the model outputs multiple answers to game a lenient parser. Make the answer-extraction strict.

**Suggested learning path for this repo (each step builds on the last):**
1. **Baseline:** prompting (CoT, self-consistency) on Qwen2.5-0.5B/1.5B-Instruct with GSM8K. *(Section 1)*
2. **SFT distillation** on a small set of reasoning traces. *(Section 3)*
3. **GRPO from scratch** (implement the loss yourself, then compare with TRL's `GRPOTrainer`). *(Section 5)*
4. Optional extras: budget forcing, STaR, DPO, on-policy distillation.

---

## 16. Tools, datasets, and references

**Candidate small models:** Qwen2.5-0.5B/1.5B (-Instruct, -Math), Qwen3-0.6B/1.7B, Llama-3.2-1B, SmolLM2-360M/1.7B, Gemma-3-1B.

**Libraries:**
- **TRL** (Hugging Face): `SFTTrainer`, `GRPOTrainer`, `DPOTrainer`, `GKDTrainer` (on-policy distillation)
- **Unsloth**: memory-efficient GRPO / SFT with LoRA, Colab-friendly
- **verl**, **OpenRLHF**: large-scale RL frameworks
- **vLLM**: fast sampling (crucial for RL rollouts and best-of-N)
- **Open-R1**, **TinyZero**, **SimpleRL-Zoo**: open reproductions to read

**Datasets:**
- Verifiable for RL: GSM8K, MATH / MATH-500, Countdown, AIME, NuminaMath, DeepScaleR, ORZ-Math
- Reasoning traces for SFT: OpenR1-Math-220k, OpenThoughts, Bespoke-Stratos-17k, s1K, LIMO
- Step labels: PRM800K, Math-Shepherd

**Key papers (in rough reading order):**
1. Wei et al. 2022: *Chain-of-Thought Prompting*
2. Wang et al. 2022: *Self-Consistency*
3. Zelikman et al. 2022: *STaR*
4. Lightman et al. 2023: *Let's Verify Step by Step* (PRMs)
5. Shao et al. 2024: *DeepSeekMath* (introduced GRPO)
6. Snell et al. 2024: *Scaling LLM Test-Time Compute Optimally*
7. Hao et al. 2024: *Coconut*
8. DeepSeek-AI 2025: *DeepSeek-R1*
9. Muennighoff et al. 2025: *s1: Simple test-time scaling*
10. Yu et al. 2025: *DAPO*; Liu et al. 2025: *Dr. GRPO (Understanding R1-Zero-like training)*
11. Yue et al. 2025: [*Does RL Really Incentivize Reasoning Capacity Beyond the Base Model?*](https://arxiv.org/pdf/2504.13837)
12. Zhao et al. 2025: [*Learning to Reason without External Rewards*](https://huggingface.co/papers/2505.19590); [*Absolute Zero*](https://arxiv.org/abs/2505.03335)
13. [*A Survey of On-Policy Distillation for LLMs*](https://arxiv.org/html/2604.00626v3) (2026)
14. [*A Survey on Latent Reasoning*](https://arxiv.org/html/2507.06203v2) (2025)
15. Sebastian Raschka: [*The State of RL for LLM Reasoning*](https://magazine.sebastianraschka.com/p/the-state-of-llm-reasoning-model-training) (readable overview)
16. [*Small Language Models Can Still Pack a Punch: A Survey*](https://arxiv.org/pdf/2501.05465) (updated 2026)

---

## Implementations in this repo

Model: `Qwen/Qwen2.5-0.5B-Instruct` · Data: fixed 200-question GSM8K test subset · Hardware: Apple M2, 8 GB.
Shared code (model loading, data, scoring) lives in [`common/`](common/); each method has its own folder with a README and results.

| Method | Folder | Status |
|---|---|---|
| 1. Prompting-only | [`01_prompting/`](01_prompting/) | Done for 7 techniques, best = few-shot CoT 47.0% (ToT and ReAct full runs pending) |
