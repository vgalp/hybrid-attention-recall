import csv
import random
from pathlib import Path

import pytest

from recall_test import run as runner
from recall_test.chart import svg_chart
from recall_test.haystack import CODE_SHAPE, make_case, make_cases


def test_case_has_one_matching_line_at_its_depth():
    rng = random.Random(1)
    c = make_case(rng, 2000, 0.5, "x")
    lines = c.text.splitlines()
    hits = [i for i, ln in enumerate(lines) if ln.endswith(f"is {c.answer}.")]
    assert len(hits) == 1
    assert abs(hits[0] - (len(lines) - 1) / 2) <= 1
    locker = c.question.split("locker ")[1].split("?")[0]
    assert lines[hits[0]].startswith(f"Locker {locker} ")
    assert CODE_SHAPE.fullmatch(c.answer)


@pytest.mark.parametrize("tokens", [2000, 8000, 16000])
def test_size_is_about_the_target(tokens):
    c = make_case(random.Random(2), tokens, 0.1, "x")
    assert 0.9 * tokens * 3.0 <= len(c.text) <= 1.1 * tokens * 3.0
    prompt = runner.prompt_for("gemma3:4b", c)
    assert runner.context_for(prompt) > len(prompt) / 3.0 + 512   # room above the expected token count


def test_ends_and_bad_depth():
    rng = random.Random(3)
    first = make_case(rng, 2000, 0.0, "a")
    assert first.text.splitlines()[0].endswith(f"is {first.answer}.")
    last = make_case(rng, 2000, 1.0, "b")
    assert last.text.splitlines()[-1].endswith(f"is {last.answer}.")
    with pytest.raises(ValueError, match="between 0 and 1"):
        make_case(rng, 2000, 1.5, "c")


def test_cases_are_reproducible_and_codes_unique():
    a = make_cases(7, [2000], [0.1, 0.9], 3)
    b = make_cases(7, [2000], [0.1, 0.9], 3)
    assert a == b and len(a) == 6 and len({c.case_id for c in a}) == 6
    codes = [ln.rsplit(" ", 1)[1] for ln in a[0].text.splitlines()]
    assert len(codes) == len(set(codes))


def test_scoring_is_exact():
    assert runner.correct("K7Q-4821", "K7Q-4821")
    assert runner.correct("The code is k7q-4821.", "K7Q-4821")
    assert not runner.correct("K7Q-4822", "K7Q-4821")
    assert not runner.correct("K7Q-4821 or B2C-1000", "K7Q-4821")
    assert not runner.correct("I don't know", "K7Q-4821")
    assert runner.correct("<think>maybe B2C-1000</think>\nK7Q-4821", "K7Q-4821")


def test_qwen3_is_told_not_to_think():
    c = make_case(random.Random(4), 2000, 0.5, "x")
    assert runner.prompt_for("qwen3:4b", c).endswith(" /no_think")
    assert not runner.prompt_for("qwen3:4b-instruct-2507-q4_K_M", c).endswith("/no_think")
    assert not runner.prompt_for("gemma3:4b", c).endswith("/no_think")


def test_run_resumes_and_reports(tmp_path: Path):
    cases = make_cases(5, [2000, 8000], [0.5], 2)
    calls = []

    def fake(model, prompt, num_ctx):
        calls.append((model, num_ctx))
        case = next(c for c in cases if c.question in prompt)
        return {"reply": case.answer if model == "good" else "X0X-0000", "prompt_tokens": num_ctx // 2}

    path = runner.run(cases, ["good", "bad"], fake, tmp_path, log=lambda _: None)
    assert len(calls) == 8 and calls[0][1] == runner.context_for(runner.prompt_for("good", cases[0]))
    runner.run(cases, ["good", "bad"], fake, tmp_path, log=lambda _: None)
    assert len(calls) == 8                                   # nothing asked twice
    rows = list(csv.DictReader(path.open()))
    assert len(rows) == 8
    summary = runner.summarize(path)
    assert summary["good"] == {2000: (2, 2), 8000: (2, 2)} and summary["bad"][2000] == (0, 2)
    text = runner.markdown(path)
    assert "| good | 2/2 (100%) | 2/2 (100%) |" in text
    assert "0 cut, 0 no code" in text
    assert svg_chart(summary).startswith("<svg")


def test_run_stops_cleanly_on_server_error(tmp_path: Path):
    cases = make_cases(5, [2000], [0.5], 2)
    seen = []

    def down(model, prompt, num_ctx):
        raise runner.urllib.error.URLError("connection refused")

    runner.run(cases, ["m"], down, tmp_path, log=seen.append)
    assert "stopping" in seen[0]


def test_report_command_writes_files(tmp_path: Path, capsys):
    cases = make_cases(5, [2000], [0.5], 1)
    path = runner.run(cases, ["m"], lambda m, p, n: {"reply": cases[0].answer, "prompt_tokens": 10}, tmp_path,
                      log=lambda _: None)
    assert runner.main(["report", "--results", str(path)]) == 0
    assert (tmp_path / "summary.md").exists() and (tmp_path / "chart.svg").exists()
    assert "| m | 1/1 (100%) |" in capsys.readouterr().out


def test_chart_needs_results():
    with pytest.raises(ValueError, match="no results"):
        svg_chart({})


def test_a_cut_prompt_is_never_counted_right(tmp_path: Path):
    cases = make_cases(6, [2000], [0.9], 2)
    seen = []

    def cut(model, prompt, num_ctx):
        case = next(c for c in cases if c.question in prompt)
        return {"reply": case.answer, "prompt_tokens": num_ctx}     # filled the window: the start was dropped

    path = runner.run(cases, ["m"], cut, tmp_path, log=seen.append)
    rows = list(csv.DictReader(path.open()))
    assert all(r["cut"] == "1" and r["correct"] == "0" for r in rows)
    assert "CUT PROMPT" in seen[0]
    assert "2 cut" in runner.markdown(path)


def test_a_reply_with_no_code_is_flagged(tmp_path: Path):
    cases = make_cases(7, [2000], [0.5], 1)
    seen = []
    path = runner.run(cases, ["m"], lambda m, p, n: {"reply": "First, I need to find", "prompt_tokens": 10}, tmp_path,
                      log=seen.append)
    assert "NO CODE" in seen[0]
    assert "1 no code" in runner.markdown(path)


def test_wrong_answers_are_sorted_by_kind(tmp_path: Path):
    cases = make_cases(8, [2000], [0.5], 3)
    other = next(code for code in runner.codes_in(cases[0].text) if code != cases[0].answer)
    replies = {cases[0].case_id: other, cases[1].case_id: "Z9Z-0000", cases[2].case_id: "not sure"}
    path = runner.run(cases, ["m"], lambda m, p, n: {"reply": replies[next(c.case_id for c in cases if c.question in p)],
                                                     "prompt_tokens": 10}, tmp_path, log=lambda _: None)
    assert runner.wrong_kinds(path, cases) == {"m": {"other locker": 1, "not in text": 1, "no code": 1}}
