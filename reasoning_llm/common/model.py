"""
Shared model wrapper used by every method in this repo.

It hides three things so that technique code stays short and readable:
  1. picking the device (Apple GPU "mps" on a Mac, CUDA if available, else CPU),
  2. turning chat messages into the exact prompt string the model was trained on,
  3. batched text generation (greedy or sampled, optionally stopping at given strings).
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def pick_device() -> str:
    """Use the fastest device available on this machine."""
    if torch.backends.mps.is_available():  # Apple Silicon GPU
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def truncate_at_stop(text: str, stop: list[str]) -> str:
    """Cut `text` at the earliest occurrence of any stop string (the stop string itself is removed)."""
    cut = len(text)
    for s in stop:
        pos = text.find(s)
        if pos != -1:
            cut = min(cut, pos)
    return text[:cut]


class LLM:
    """A small wrapper around a Hugging Face causal LM + tokenizer."""

    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name
        self.device = pick_device()

        # padding_side="left": in a batch, shorter prompts get padding on the LEFT so that
        # every prompt ends at the same position and generation continues right after it.
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")

        # bfloat16 halves memory vs float32 (0.5B params -> ~1 GB) and is supported on M-series GPUs.
        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16)
        self.model.to(self.device).eval()

        # Running total of generated tokens, used to compare the inference cost of techniques.
        self.tokens_generated = 0

    def chat_prompt(self, messages: list[dict], assistant_prefix: str = "") -> str:
        """
        Turn a list of {"role": ..., "content": ...} messages into one prompt string.

        `apply_chat_template` inserts the model's special tokens (for Qwen: <|im_start|>user ... <|im_end|>)
        and, with add_generation_prompt=True, ends with the header of a new assistant turn.
        `assistant_prefix` lets us pre-write the start of the assistant's reply, so the model continues
        it. Tree-of-Thoughts and ReAct use this to build a reasoning trace step by step.
        """
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return text + assistant_prefix

    @torch.no_grad()
    def generate(
        self,
        prompts: list[str],
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        num_samples: int = 1,
        stop: list[str] | None = None,
        batch_size: int = 8,
        show_progress: bool = False,
    ) -> list:
        """
        Generate a continuation for every prompt.

        temperature == 0 -> greedy decoding (deterministic: always pick the most likely token).
        temperature  > 0 -> random sampling (needed when we want several *different* answers).
        num_samples  > 1 -> returns a list of `num_samples` strings per prompt instead of one string.
        stop             -> generation stops once any of these strings is produced; it is cut off.
        """
        outputs = []
        n_batches = (len(prompts) + batch_size - 1) // batch_size

        for b, start in enumerate(range(0, len(prompts), batch_size)):
            batch = prompts[start : start + batch_size]
            if show_progress:
                print(f"    batch {b + 1}/{n_batches}", flush=True)

            # add_special_tokens=False: the chat template already contains every special token needed.
            enc = self.tokenizer(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)

            kwargs = dict(
                max_new_tokens=max_new_tokens,
                num_return_sequences=num_samples,
                pad_token_id=self.tokenizer.pad_token_id,
            )
            if temperature > 0:
                kwargs.update(do_sample=True, temperature=temperature, top_p=0.95)
            else:
                # Setting the sampling params to None overrides the model's default (sampling) config.
                kwargs.update(do_sample=False, temperature=None, top_p=None, top_k=None)
            if stop:
                # Built-in stopping criterion: it needs the tokenizer to match strings across token boundaries.
                kwargs.update(stop_strings=stop, tokenizer=self.tokenizer)

            out = self.model.generate(**enc, **kwargs)

            # `out` = prompt tokens + new tokens. Keep only the new part.
            new_tokens = out[:, enc["input_ids"].shape[1] :]
            self.tokens_generated += int((new_tokens != self.tokenizer.pad_token_id).sum())

            texts = self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
            if stop:
                texts = [truncate_at_stop(t, stop) for t in texts]
            outputs.extend(texts)

        if num_samples > 1:
            # Outputs come back flat: [p0_s0, p0_s1, ..., p1_s0, ...]. Group them per prompt.
            return [outputs[i : i + num_samples] for i in range(0, len(outputs), num_samples)]
        return outputs

    @torch.no_grad()
    def next_token_probs(self, prompts: list[str], candidates: list[str], batch_size: int = 8) -> list[dict]:
        """
        For each prompt, return the probability that the very next token is each candidate word,
        renormalised over the candidates only (e.g. {"Yes": 0.8, "No": 0.2}).

        This is a cheap way to make the model act as a judge: one forward pass, no text generation.
        Each candidate must be a single token (true for "Yes"/"No" in Qwen's vocabulary).
        """
        cand_ids = [self.tokenizer.encode(c, add_special_tokens=False)[0] for c in candidates]
        results = []
        for start in range(0, len(prompts), batch_size):
            batch = prompts[start : start + batch_size]
            enc = self.tokenizer(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
            # logits[:, -1, :] = scores for the token that would come right after each prompt
            # (works because of left padding: the last position is always the real last token).
            logits = self.model(**enc).logits[:, -1, :].float()
            chosen = torch.softmax(logits[:, cand_ids], dim=-1)  # softmax over the candidate tokens only
            for row in chosen.tolist():
                results.append(dict(zip(candidates, row)))
        return results
