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
  24,000 tokens.
- The model is asked for the target locker's code. An answer is right only if it gives that code and no other.
- Temperature 0, context window sized to the text, the same prompts for every model (fixed seed).

The default pair is the same size and differs in its layer design:

| Model | Layers |
| --- | --- |
| `qwen3:4b` (Alibaba) | Full attention in every layer |
| `gemma3:4b` (Google) | 5 sliding-window layers (1,024 tokens) for every full-attention layer |

## Run it

Requires Python 3.10 or newer and Ollama running locally.

```bash
ollama pull qwen3:4b
ollama pull gemma3:4b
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

Not yet run. Results will be added here with the date, the Ollama version and the exact model tags.

## License

Apache 2.0. Copyright 2026 Wladimir Galperin.
