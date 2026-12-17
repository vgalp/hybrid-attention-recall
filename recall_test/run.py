"""Ask each model for the hidden detail and score the answers.

    python -m recall_test run --models qwen3:4b-instruct-2507-q4_K_M gemma3:4b
    python -m recall_test report --results results/results.csv

Models are called through a local Ollama server (http://localhost:11434), at temperature 0, with the context window
set to fit each text. Scoring is exact: the answer is right only if it contains the target code.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path

from recall_test.chart import svg_chart
from recall_test.haystack import Case, make_cases

OLLAMA = "http://localhost:11434"
PROMPT = "Read the log below, then answer the question.\n\n{text}\n\nQuestion: {question}"

Ask = Callable[[str, str, int], dict]


def context_for(prompt: str) -> int:
    """A context window that fits the prompt with room to spare: 2.5 characters a token is more than these texts use,
    plus room for the reply. Whether the prompt fit is checked afterwards from the count Ollama reports."""
    return math.ceil(len(prompt) / 2.5) + 512


def ollama(base: str = OLLAMA, timeout: float = 900.0) -> Ask:
    """A function that sends one prompt to one model and returns its reply and the prompt tokens it read."""

    def ask(model: str, prompt: str, num_ctx: int) -> dict:
        body = {"model": model, "stream": False, "messages": [{"role": "user", "content": prompt}],
                "options": {"temperature": 0, "num_ctx": num_ctx, "num_predict": 128}}
        if thinks(model):
            body["think"] = False  # Qwen3 thinks by default; /no_think in the prompt (below) as well, for older Ollama
        req = urllib.request.Request(f"{base}/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read())
        return {"reply": data["message"]["content"], "prompt_tokens": int(data.get("prompt_eval_count") or 0)}

    return ask


def thinks(model: str) -> bool:
    """Qwen3 models other than the instruct builds think before answering unless told not to."""
    return model.startswith("qwen3") and "instruct" not in model


def prompt_for(model: str, case: Case) -> str:
    text = PROMPT.format(text=case.text, question=case.question)
    return text + " /no_think" if thinks(model) else text


THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


def codes_in(reply: str) -> set[str]:
    return set(re.findall(r"[A-Z][0-9][A-Z]-[0-9]{4}", THINK.sub("", reply).upper()))


def correct(reply: str, answer: str) -> bool:
    """Right only if the reply names the target code, and no other code."""
    return codes_in(reply) == {answer}


def run(cases: Sequence[Case], models: Sequence[str], ask: Ask, out: Path, log: Callable[[str], None] = print) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    path = out / "results.csv"
    done = set()
    if path.exists():
        with path.open() as f:
            done = {(r["model"], r["case_id"]) for r in csv.DictReader(f)}
    fields = ["model", "case_id", "target_tokens", "prompt_tokens", "num_ctx", "cut", "no_code", "depth", "lines", "answer", "reply",
              "correct", "seconds"]
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        for model in models:
            for c in cases:
                if (model, c.case_id) in done:
                    continue
                started = time.time()
                prompt = prompt_for(model, c)
                num_ctx = context_for(prompt)
                try:
                    got = ask(model, prompt, num_ctx)
                except (urllib.error.URLError, ConnectionError, TimeoutError, KeyError) as e:
                    log(f"{model} {c.case_id}: error {e}; stopping, run again to continue")
                    return path
                # Ollama keeps only the end of a prompt longer than the window; a prompt that filled it was cut.
                cut = got["prompt_tokens"] >= num_ctx - 8
                ok = correct(got["reply"], c.answer) and not cut
                # A reply with no code at all is usually a model reasoning out loud, not a recall miss: check the setup.
                no_code = not codes_in(got["reply"])
                w.writerow({"model": model, "case_id": c.case_id, "target_tokens": c.target_tokens,
                            "prompt_tokens": got["prompt_tokens"], "num_ctx": num_ctx, "cut": int(cut),
                            "no_code": int(no_code),
                            "depth": c.depth, "lines": c.lines, "answer": c.answer,
                            "reply": got["reply"].strip()[:200], "correct": int(ok),
                            "seconds": round(time.time() - started, 1)})
                f.flush()
                log(f"{model} {c.case_id}: {'CUT PROMPT' if cut else 'NO CODE' if no_code else 'right' if ok else 'wrong'}"
                    f" ({got['prompt_tokens']} prompt tokens)")
    return path


def summarize(path: Path) -> dict[str, dict[int, tuple[int, int]]]:
    """model -> text length -> (right, total)."""
    table: dict[str, dict[int, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    with path.open() as f:
        for r in csv.DictReader(f):
            cell = table[r["model"]][int(r["target_tokens"])]
            cell[0] += int(r["correct"])
            cell[1] += 1
    return {m: {n: (v[0], v[1]) for n, v in sorted(cells.items())} for m, cells in table.items()}


def by_depth(path: Path) -> dict[str, dict[tuple[int, float], tuple[int, int]]]:
    table: dict[str, dict[tuple[int, float], list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    with path.open() as f:
        for r in csv.DictReader(f):
            cell = table[r["model"]][(int(r["target_tokens"]), float(r["depth"]))]
            cell[0] += int(r["correct"])
            cell[1] += 1
    return {m: {k: (v[0], v[1]) for k, v in sorted(cells.items())} for m, cells in table.items()}


def measured(path: Path) -> dict[str, dict[int, tuple[float, int, int]]]:
    """model -> text length -> (mean prompt tokens read, prompts cut, replies with no code)."""
    table: dict[str, dict[int, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0, 0, 0]))
    with path.open() as f:
        for r in csv.DictReader(f):
            cell = table[r["model"]][int(r["target_tokens"])]
            cell[0] += int(r.get("prompt_tokens") or 0)
            cell[1] += 1
            cell[2] += int(r.get("cut") or 0)
            cell[3] += int(r.get("no_code") or 0)
    return {m: {n: (v[0] / v[1], v[2], v[3]) for n, v in sorted(cells.items())} for m, cells in table.items()}


def wrong_kinds(path: Path, cases: Sequence[Case]) -> dict[str, dict[str, int]]:
    """model -> how its wrong answers break down: another locker's code from the same text, a code that is nowhere in
    the text, or no code."""
    by_id = {c.case_id: c for c in cases}
    table: dict[str, dict[str, int]] = defaultdict(lambda: {"other locker": 0, "not in text": 0, "no code": 0})
    with path.open() as f:
        for r in csv.DictReader(f):
            case = by_id.get(r["case_id"])
            if r["correct"] == "1" or int(r.get("cut") or 0) or case is None or case.answer != r["answer"]:
                continue
            found = codes_in(r["reply"])
            kind = "no code" if not found else "other locker" if all(x in case.text for x in found) else "not in text"
            table[r["model"]][kind] += 1
    return dict(table)


def cases_for(path: Path) -> list[Case]:
    """The questions a results file was run on, rebuilt from the settings.json written beside it."""
    settings = path.parent / "settings.json"
    if not settings.exists():
        return []
    s = json.loads(settings.read_text())
    return make_cases(s["seed"], s["lengths"], s["depths"], s["per_cell"])


def markdown(path: Path) -> str:
    summary = summarize(path)
    lengths = sorted({n for cells in summary.values() for n in cells})
    head = "| Model | " + " | ".join(f"~{n:,} tokens" for n in lengths) + " |"
    rows = [head, "| --- |" + " --- |" * len(lengths)]
    for model, cells in summary.items():
        rows.append(f"| {model} | " + " | ".join(
            f"{cells[n][0]}/{cells[n][1]} ({100 * cells[n][0] / cells[n][1]:.0f}%)" if n in cells else "-"
            for n in lengths) + " |")
    rows += ["", ("Checks: prompt tokens each model actually read (mean), prompts cut short, and replies with no code"
                  " (both counted wrong; both should be 0):"), ""]
    for model, cells in measured(path).items():
        rows.append(f"- {model}: " + "; ".join(f"~{n:,}: {mean:,.0f} tokens, {cut} cut, {none} no code"
                                               for n, (mean, cut, none) in cells.items()))
    rows += ["", "By depth of the target line (0 = start of the text, 1 = end):", ""]
    for model, cells in by_depth(path).items():
        rows.append(f"- {model}: " + "; ".join(f"~{n:,} at {d:.1f}: {r}/{t}" for (n, d), (r, t) in cells.items()))
    kinds = wrong_kinds(path, cases_for(path))
    if kinds:
        rows += ["", "Wrong answers: another locker's code from the same text, a code not in the text, or no code:", ""]
        for model, k in kinds.items():
            rows.append(f"- {model}: " + ", ".join(f"{n} {kind}" for kind, n in k.items()))
    return "\n".join(rows)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m recall_test")
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="ask the models; re-running skips what is done")
    r.add_argument("--models", nargs="+", default=["qwen3:4b-instruct-2507-q4_K_M", "gemma3:4b"])
    r.add_argument("--lengths", nargs="+", type=int, default=[2000, 8000, 16000])
    r.add_argument("--depths", nargs="+", type=float, default=[0.1, 0.5, 0.9])
    r.add_argument("--per-cell", type=int, default=10)
    r.add_argument("--seed", type=int, default=7)
    r.add_argument("--out", type=Path, default=Path("results"))
    r.add_argument("--ollama", default=OLLAMA)
    rep = sub.add_parser("report", help="write the summary table and chart")
    rep.add_argument("--results", type=Path, default=Path("results/results.csv"))
    args = p.parse_args(argv)
    if args.command == "run":
        cases = make_cases(args.seed, args.lengths, args.depths, args.per_cell)
        (args.out).mkdir(parents=True, exist_ok=True)
        (args.out / "settings.json").write_text(json.dumps(
            {k: v for k, v in vars(args).items() if k != "out"} | {"cases": len(cases)}, default=str, indent=2))
        path = run(cases, args.models, ollama(args.ollama), args.out)
        print(f"\nresults: {path}\nnext: python -m recall_test report --results {path}")
        return 0
    text = markdown(args.results)
    (args.results.parent / "summary.md").write_text(text + "\n")
    (args.results.parent / "chart.svg").write_text(svg_chart(summarize(args.results)))
    print(text)
    print(f"\nwrote {args.results.parent / 'summary.md'} and {args.results.parent / 'chart.svg'}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

