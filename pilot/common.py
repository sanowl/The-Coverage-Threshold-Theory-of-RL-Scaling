"""Shared pieces of the GPU pilot: prompt template, answer extraction, grading, I/O.

The *same* template and grader are used for base-model sampling (Step 2) and for the
verl reward (Step 5): Section 13 requires the histogram to be measured under the policy
that is trained.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."


def build_messages(question: str):
    return [{"role": "user", "content": f"{question}\n{INSTRUCTION}"}]


def render_prompt(tokenizer, question: str) -> str:
    """Exactly what verl does with a chat-format prompt column."""
    return tokenizer.apply_chat_template(build_messages(question), tokenize=False,
                                         add_generation_prompt=True)


# ---------------------------------------------------------------------------
# answer extraction / grading
# ---------------------------------------------------------------------------

def last_boxed(text: str):
    i = text.rfind("\\boxed")
    if i < 0:
        i = text.rfind("\\fbox")
        if i < 0:
            return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1:k]
    return None


_STRIP = [r"\\left", r"\\right", r"\\!", r"\\,", r"\\;", r"\\ ", r"\$", r"\\%", "%",
          r"\\text\{\s*\}", r"^\s*\\text\{(.*)\}\s*$"]


def normalize(ans: str) -> str:
    s = ans.strip()
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    for pat in _STRIP[:-2]:
        s = re.sub(pat, "", s)
    s = s.replace("dfrac", "frac").replace("tfrac", "frac").replace("^\\circ", "").replace("^{\\circ}", "")
    s = s.replace(" ", "").rstrip(".")
    # thousands separators: 1,000,000 -> 1000000 (lookarounds, so every comma is removed)
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
    if re.fullmatch(r"-?\d+\.0+", s):
        s = s.split(".")[0]
    return s


def _math_verify(pred: str, gt: str):
    try:
        from math_verify import parse, verify  # type: ignore
    except ImportError:
        return None
    try:
        return bool(verify(parse(f"${gt}$"), parse(f"${pred}$")))
    except Exception:
        return None


def is_correct(response: str, ground_truth: str) -> bool:
    pred = last_boxed(response)
    if pred is None:
        return False
    if normalize(pred) == normalize(ground_truth):
        return True
    mv = _math_verify(pred, ground_truth)
    return bool(mv)


# verl custom reward entry point: custom_reward_function.path=pilot/common.py
#                                 custom_reward_function.name=compute_score
def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    return 1.0 if is_correct(solution_str, ground_truth) else 0.0


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(rows, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
