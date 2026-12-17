"""Synthetic long texts with one detail to find.

Each text is a log of storage lockers, each with its own access code. One locker, the target, is placed at a chosen
depth; the question asks for its code. Every other line has the same shape with a different locker and code, so the
model has to find the one line that matches, word for word, among many that look alike. Nothing is time-based.
"""

from __future__ import annotations

import random
import re
import string
from dataclasses import dataclass

ROOMS = ("north hall", "south hall", "east wing", "west wing", "basement", "loading dock", "upper floor", "annex")
ITEMS = ("spare cables", "paper files", "cleaning supplies", "lab glassware", "tool kits", "printer toner",
         "safety vests", "archive boxes", "first aid kits", "batteries", "folding chairs", "label rolls")
CODE_SHAPE = re.compile(r"[A-Z][1-9][A-Z]-[0-9]{4}")
CHARS_PER_TOKEN = 3.0  # these log lines (numbers and codes) run about 3 characters a token; sizes the texts only;
# the prompt size each model actually saw is read back from Ollama and reported


def code(rng: random.Random) -> str:
    """An access code such as "K7Q-4821": letters and digits a model cannot guess from the context."""
    return (f"{rng.choice(string.ascii_uppercase)}{rng.randint(1, 9)}{rng.choice(string.ascii_uppercase)}-"
            f"{rng.randint(1000, 9999)}")


def line(locker: int, room: str, item: str, access: str) -> str:
    return f"Locker {locker} in the {room} holds {item}; its access code is {access}."


@dataclass(frozen=True)
class Case:
    case_id: str
    text: str
    question: str
    answer: str
    target_tokens: int
    depth: float  # where the target line sits, 0.0 = start, 1.0 = end
    lines: int


def make_case(rng: random.Random, target_tokens: int, depth: float, case_id: str) -> Case:
    """A text of about `target_tokens` tokens with the target locker's line at `depth`."""
    if not 0.0 <= depth <= 1.0:
        raise ValueError(f"depth must be between 0 and 1, not {depth}")
    sample = line(1000, ROOMS[0], ITEMS[0], "A1B-1000")
    per_line = (len(sample) + 1) / CHARS_PER_TOKEN
    count = max(3, round(target_tokens / per_line))
    lockers = rng.sample(range(1000, 1000 + count * 10), count)
    codes: set[str] = set()
    rows = []
    for locker in lockers:
        access = code(rng)
        while access in codes:
            access = code(rng)
        codes.add(access)
        rows.append((locker, rng.choice(ROOMS), rng.choice(ITEMS), access))
    position = min(count - 1, round(depth * (count - 1)))
    target = rows[position]
    text = "\n".join(line(*r) for r in rows)
    question = f"What is the access code for locker {target[0]}? Reply with the code only."
    return Case(case_id, text, question, target[3], target_tokens, depth, count)


def make_cases(seed: int, lengths: list[int], depths: list[float], per_cell: int) -> list[Case]:
    rng = random.Random(seed)
    return [make_case(rng, n, d, f"L{n}-D{int(d * 100):03d}-{i:03d}")
            for n in lengths for d in depths for i in range(per_cell)]
