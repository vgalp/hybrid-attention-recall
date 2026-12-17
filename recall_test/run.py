"""Ask each model for the hidden detail and score the answers.

    python -m recall_test run --models qwen3:4b gemma3:4b
    python -m recall_test report --results results/results.csv

Models are called through a local Ollama server (http://localhost:11434), at temperature 0, with the context window
set to fit each text. Scoring is exact: the answer is right only if it contains the target code.
"""

from __future__ import annotations

import argparse
import csv
import json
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

Ask = Callable[[str, str, int], str]


def ollama(base: str = OLLAMA, timeout: float = 900.0) -> Ask:
    """A function that sends one prompt to one model and returns its reply."""

    def ask(model: str, prompt: str, num_ctx: int) -> str:
        body = {"model": model, "stream": False, "messages": [{"role": "user", "content": prompt}],
                "options": {"temperature": 0, "num_ctx": num_ctx, "num_predict": 64}}
        if model.startswith("qwen3"):
            body["think"] = False  # Qwen3 thinks by default; the test asks for the code, not reasoning
        req = urllib.request.Request(f"{base}/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())["message"]["content"]

    return ask


def correct(reply: str, answer: str) -> bool:
    """Right only if the reply names the target code, and no other code."""
    found = set(re.findall(r"[A-Z][0-9][A-Z]-[0-9]{4}", reply.upper()))
    return found == {answer}


def run(cases: Sequence[Case], models: Sequence[str], ask: Ask, out: Path, log: Callable[[str], None] = print) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    path = out / "results.csv"
    done = set()
    if path.exists():
        with path.open() as f:
            done = {(r["model"], r["case_id"]) for r in csv.DictReader(f)}
    fields = ["model", "case_id", "target_tokens", "depth", "lines", "answer", "reply", "correct", "seconds"]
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
                try:
                    reply = ask(model, PROMPT.format(text=c.text, question=c.question), c.target_tokens + 1024)
                except (urllib.error.URLError, TimeoutError, KeyError) as e:
                    log(f"{model} {c.case_id}: error {e}; stopping, run again to continue")
                    return path
                ok = correct(reply, c.answer)
                w.writerow({"model": model, "case_id": c.case_id, "target_tokens": c.target_tokens,
                            "depth": c.depth, "lines": c.lines, "answer": c.answer,
                            "reply": reply.strip()[:200], "correct": int(ok),
                            "seconds": round(time.time() - started, 1)})
                f.flush()
                log(f"{model} {c.case_id}: {'right' if ok else 'wrong'}")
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


def markdown(path: Path) -> str:
    summary = summarize(path)
    lengths = sorted({n for cells in summary.values() for n in cells})
    head = "| Model | " + " | ".join(f"~{n:,} tokens" for n in lengths) + " |"
    rows = [head, "| --- |" + " --- |" * len(lengths)]
    for model, cells in summary.items():
        rows.append(f"| {model} | " + " | ".join(
            f"{cells[n][0]}/{cells[n][1]} ({100 * cells[n][0] / cells[n][1]:.0f}%)" if n in cells else "-"
            for n in lengths) + " |")
    rows += ["", "By depth of the target line (0 = start of the text, 1 = end):", ""]
    for model, cells in by_depth(path).items():
        rows.append(f"- {model}: " + "; ".join(f"~{n:,} at {d:.1f}: {r}/{t}" for (n, d), (r, t) in cells.items()))
    return "\n".join(rows)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m recall_test")
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="ask the models; re-running skips what is done")
    r.add_argument("--models", nargs="+", default=["qwen3:4b", "gemma3:4b"])
    r.add_argument("--lengths", nargs="+", type=int, default=[2000, 8000, 24000])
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

