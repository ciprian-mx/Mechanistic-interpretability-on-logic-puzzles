# Experiment 01: findings

Full run of 21 December 2026: `Qwen/Qwen3.5-4B`, plain logit lens, 408 puzzles from `train.jsonl`, code at commit `f7dd109`. The original tables were scored again on 22 December with the corrected code. Tables and figures: `results/01_logit_lens/2026-12-21/`.

All results are about **quick answers**: the prompt ends in `Answer:`, so the model has to say yes or no at once.

## What holds

| Finding | Numbers |
|---|---|
| Quick answers are at chance | 48.5% correct (95% interval 43.6 to 53.2), macro-F1 43.3% |
| They do not depend on the truth | "yes" in 17.7% of the yes puzzles and 19.1% of the no puzzles (p = 0.80) |
| The model leans to "no" | "yes" in only 18.4% of the puzzles |
| No layer shows the correct answer | best layer: L14, AUC 54%, p = 0.83 after accounting for all 32 layers |
| Its own answer forms between L17 and L27 | AUC 68% after L16, 79% after L17, 86% after L19, 97% after L23, 99.9% after L27 |
| Three layers add most of that | L17 (Gated DeltaNet), L19 and L23 (full attention) |

The last two rows agree with Zeng ([arXiv:2611.01909](https://arxiv.org/abs/2611.01909)), who finds in the same model that DeltaNet layers 16 to 18 prepare a lookup and that full-attention layers 19, 23 and 27 carry it out.

## Leads, not results yet

These were noticed while looking at the data, so they need a test on new data. Experiment 02 is that test.

- **Order matters more than logic.** "Yes" in 10.6% of the puzzles where the main witness speaks first and 26.5% of the shuffled ones (p = 0.00004). Irrelevant testimony also raises it, from 13.2% to 23.5% (p = 0.01).
- **A direct accusation may be noticed.** At depth 1 the model gives "no" 82% on average, at depths 2 and 3 only 63% (p = 0.005, but only 5 puzzles have depth 1).

## What does not hold

- **The answer does not "emerge around layer 30".** That number came from the sign of the yes/no gap. The gap of all puzzles swings together (average +9.7 at L24, −2.0 at L27, +5.2 at L28), so its sign says little about a single puzzle.
- **There is no "lost correct answer".** The flag marked 172 puzzles, which are exactly the 172 yes puzzles that the model missed. At L24 the gap is positive for all 408 puzzles, so every missed yes puzzle counted as "once correct".
- **DeltaNet layers do not change the answer more than attention layers.** The earlier comparison (an average change of 2.72 against 1.92 logits) included the jump from the embedding to L0. Without it, it is 1.77 against 1.92.
- **The accusation phrase has no clear effect** ("a saboteur" against "a trickster" and so on): p = 0.27 on all 41 phrases.

## Limits

- Only 28 of the 408 puzzles have a depth of 3 or less, and `train.jsonl` has no chains shorter than 4. So this run cannot say how far the model follows short chains.
- The model starts to reason in words when it is not forced to answer at once. Its quick answers may therefore underestimate what it can do.
- 16 puzzles had a gap of exactly zero, because the readout was rounded to bfloat16. They were counted as "yes". The new code reads in float32.
- The tuned lens has not been run on the real model yet.
