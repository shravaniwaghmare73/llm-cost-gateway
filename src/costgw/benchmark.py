"""A benchmark with machine-checkable answers, for measuring routing.

GSM8K grade-school maths (numeric answers) and MMLU-Pro (ten-option multiple choice across
14 subjects, harder than MMLU). Every question is answered once by each tier; the router is
then judged on how much of the accuracy gap between the tiers it recovers per expensive call.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

LETTERS = "ABCDEFGHIJ"

MATH_PROMPT = (
    "Solve the following problem. Keep the working short, then give the final answer on the last line "
    "in the form 'Answer: <number>'.\n\n{question}"
)
MCQ_PROMPT = (
    "Answer the following multiple-choice question. Think briefly if needed, then give the final answer on the last "
    "line in the form 'Answer: <letter>'.\n\n{question}\n\n{options}"
)


def build(n_math: int = 80, n_mcq: int = 120, seed: int = 13) -> list[dict]:
    from datasets import load_dataset

    rng = random.Random(seed)
    items = []
    gsm = load_dataset("openai/gsm8k", "main", split="test")
    for i in sorted(rng.sample(range(len(gsm)), n_math)):
        row = gsm[i]
        gold = row["answer"].split("####")[-1].strip().replace(",", "")
        items.append(
            {
                "id": f"gsm8k-{i}",
                "source": "gsm8k",
                "category": "math",
                "prompt": MATH_PROMPT.format(question=row["question"]),
                "gold": gold,
            }
        )

    mmlu = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    by_cat: dict[str, list[int]] = {}
    for i, c in enumerate(mmlu["category"]):
        by_cat.setdefault(c, []).append(i)
    cats = sorted(by_cat)
    quota = {c: n_mcq // len(cats) + (1 if k < n_mcq % len(cats) else 0) for k, c in enumerate(cats)}  # stratified by subject
    for c in cats:
        for i in sorted(rng.sample(by_cat[c], quota[c])):
            row = mmlu[i]
            opts = "\n".join(f"{LETTERS[j]}. {o}" for j, o in enumerate(row["options"]))
            items.append({
                "id": f"mmlupro-{row['question_id']}", "source": "mmlu_pro", "category": c,
                "prompt": MCQ_PROMPT.format(question=row["question"].strip(), options=opts), "gold": row["answer"],
            })  # fmt: skip
    return items


_ANSWER = re.compile(r"answer\s*(?:is)?\s*[:：]?\s*(.+)", re.I)
_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_LETTER = re.compile(r"\(?\b([A-J])\b\)?")


def _tail(text: str) -> str | None:
    hits = _ANSWER.findall(text.replace("**", ""))
    return hits[-1].strip() if hits else None


def extract_number(text: str) -> float | None:
    tail = _tail(text)
    for source in [tail, text] if tail else [text]:
        nums = _NUMBER.findall(source.replace("$", ""))
        if nums:
            raw = (nums[0] if source is tail else nums[-1]).replace(",", "")
            try:
                return float(raw)
            except ValueError:
                return None
    return None


def extract_letter(text: str) -> str | None:
    tail = _tail(text)
    if tail:
        m = _LETTER.search(tail)
        if m:
            return m.group(1)
    m = re.findall(r"^\s*\(?([A-J])\)?[.)]?\s*$", text, re.M)  # a bare letter on its own line
    return m[-1] if m else None


def grade(item: dict, text: str) -> bool:
    if item["source"] == "gsm8k":
        got = extract_number(text)
        return got is not None and abs(got - float(item["gold"])) < 1e-6
    return extract_letter(text) == item["gold"]


def save(items: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items))


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
