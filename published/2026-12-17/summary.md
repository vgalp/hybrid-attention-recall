| Model | ~2,000 tokens | ~8,000 tokens | ~16,000 tokens |
| --- | --- | --- | --- |
| qwen3:4b-instruct-2507-q4_K_M | 30/30 (100%) | 30/30 (100%) | 26/30 (87%) |
| gemma3:4b | 29/30 (97%) | 17/30 (57%) | 7/30 (23%) |

Checks: prompt tokens each model actually read (mean), prompts cut short, and replies with no code (both counted wrong; both should be 0):

- qwen3:4b-instruct-2507-q4_K_M: ~2,000: 2,087 tokens, 0 cut, 0 no code; ~8,000: 8,226 tokens, 0 cut, 0 no code; ~16,000: 16,411 tokens, 0 cut, 0 no code
- gemma3:4b: ~2,000: 2,229 tokens, 0 cut, 0 no code; ~8,000: 8,784 tokens, 0 cut, 0 no code; ~16,000: 17,524 tokens, 0 cut, 1 no code

By depth of the target line (0 = start of the text, 1 = end):

- qwen3:4b-instruct-2507-q4_K_M: ~2,000 at 0.1: 10/10; ~2,000 at 0.5: 10/10; ~2,000 at 0.9: 10/10; ~8,000 at 0.1: 10/10; ~8,000 at 0.5: 10/10; ~8,000 at 0.9: 10/10; ~16,000 at 0.1: 8/10; ~16,000 at 0.5: 9/10; ~16,000 at 0.9: 9/10
- gemma3:4b: ~2,000 at 0.1: 9/10; ~2,000 at 0.5: 10/10; ~2,000 at 0.9: 10/10; ~8,000 at 0.1: 9/10; ~8,000 at 0.5: 2/10; ~8,000 at 0.9: 6/10; ~16,000 at 0.1: 5/10; ~16,000 at 0.5: 2/10; ~16,000 at 0.9: 0/10

Wrong answers: another locker's code from the same text, a code not in the text, or no code:

- qwen3:4b-instruct-2507-q4_K_M: 2 other locker, 2 not in text, 0 no code
- gemma3:4b: 22 other locker, 14 not in text, 1 no code
