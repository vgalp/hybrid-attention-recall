# Hybrid attention recall test

Most new open language models keep full attention (every word compared with every other word) in only some of their
layers, and use cheaper sliding-window, linear-attention or Mamba layers for the rest. This repository is a small,
reproducible test of one question that matters to anyone who relies on a model for exact facts:

**Does a model with fewer full-attention layers find one exact detail in a long text as well as a dense model does?**

It runs on your own computer through [Ollama](https://ollama.com), with synthetic text only.

## The test

- Each text is a log of storage lockers, one line each: `Locker 1275 in the south hall holds first aid kits; its access
  code is U3R-3961.` Every line looks alike; only the locker number and code differ.
- One target line is placed at a set depth (10%, 50% or 90% of the way through), in texts of about 2,000, 8,000 and
  16,000 tokens.
- The model is asked for the target locker's code. An answer is right only if it gives that code and no other.
- Temperature 0, the same prompts for every model (fixed seed). Qwen3 is the instruct build, which answers directly
  without a thinking step. A reply that contains no code at all is flagged (it usually means a model reasoned out
  loud instead of answering) and counted wrong.
- The context window is sized with room to spare, and the number of prompt tokens each model actually read is taken
  from Ollama. A prompt that filled the window may have lost its start, so it is reported as cut and counted wrong;
  the summary lists how many were cut (it should be 0).

The default pair is the same size and differs in its layer design:

| Model | Layers |
| --- | --- |
| `qwen3:4b-instruct-2507-q4_K_M` (Alibaba) | Full attention in every layer |
| `gemma3:4b` (Google) | 5 sliding-window layers (1,024 tokens) for every full-attention layer |

## Run it

Requires Python 3.10 or newer and Ollama running locally.

```bash
ollama pull qwen3:4b-instruct-2507-q4_K_M
ollama pull gemma3:4b
python -m recall_test run --per-cell 1 --out results-check   # a quick check first: 9 questions per model
python -m recall_test report --results results-check/results.csv
python -m recall_test run                      # 90 questions per model; re-run to continue after a stop
python -m recall_test report                   # results/summary.md and results/chart.svg
```

Options: `--models` (any Ollama models), `--lengths`, `--depths`, `--per-cell`, `--seed`. For a model whose context
window is shorter than the longest text, lower `--lengths`.

Tests (no Ollama needed): `pip install pytest && pytest`.

## Reading the result

The two models differ in their training as well as their layers, so a gap between them shows how these two models
behave, not a proof about layer design in general. Comparing more pairs, and both models at the same text lengths,
makes the picture firmer. Results depend on the quantized builds Ollama serves.

## Results

Run on 17 December 2026 on a MacBook Pro with the default settings: seed 7, 10 questions per cell, 90 per model,
`qwen3:4b-instruct-2507-q4_K_M` and `gemma3:4b`. The raw answers, settings, summary and chart are in
[`published/2026-12-17/`](published/2026-12-17/); `environment.txt` there records the Ollama version and the machine.

![Exact recall by text length](published/2026-12-17/chart.svg)

| Model | ~2,000 tokens | ~8,000 tokens | ~16,000 tokens |
| --- | --- | --- | --- |
| Qwen3 4B (full attention in every layer) | 30/30 (100%) | 30/30 (100%) | 26/30 (87%) |
| Gemma 3 4B (1 full-attention layer in 6) | 29/30 (97%) | 17/30 (57%) | 7/30 (23%) |

By where the target line sat (10%, 50% or 90% of the way through the text), out of 10 each:

| Model | Length | 10% | 50% | 90% |
| --- | --- | --- | --- | --- |
| Qwen3 4B | ~2,000 | 10 | 10 | 10 |
| Qwen3 4B | ~8,000 | 10 | 10 | 10 |
| Qwen3 4B | ~16,000 | 8 | 9 | 9 |
| Gemma 3 4B | ~2,000 | 9 | 10 | 10 |
| Gemma 3 4B | ~8,000 | 9 | 2 | 6 |
| Gemma 3 4B | ~16,000 | 5 | 2 | 0 |

- **Checks:** no prompt was cut short. One Gemma reply at ~16,000 tokens contained no code; it is counted wrong.
- **What the wrong answers were:** every wrong reply was a single, confident code; neither model said it could not find
  the line. Of Gemma's 37 wrong answers, 22 were the code of a different locker in the same text, 14 were codes that
  appear nowhere in the text, and 1 had no code. Of Qwen3's 4, 2 were another locker's code and 2 were not in the text.
- **Token counts:** the texts are identical for both models; Gemma's tokenizer counts about 7% more tokens for them
  (about 17,500 against 16,400 at the longest length).

On short texts both models are near perfect. As the text grows, Gemma 3 falls off much sooner than Qwen3, which
fits a design where only one layer in six compares every token with every other. The misses do not line up simply with
Gemma 3's 1,024-token window, though: at ~8,000 tokens with the target 90% of the way through, the line sits inside the
window and Gemma 3 still missed 4 of 10. This compares two models that were also trained differently, so it is one data
point, not a proof about layer design in general.

To reproduce the summary from the published answers: `python -m recall_test report --results
published/2026-12-17/results.csv`.

## License

Apache 2.0. Copyright 2026 Wladimir Galperin.
