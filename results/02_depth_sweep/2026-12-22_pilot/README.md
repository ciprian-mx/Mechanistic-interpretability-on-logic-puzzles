# Experiment 02, pilot, 22 December 2026

`Qwen/Qwen3.5-4B` on a Colab L4, 12 families (936 prompts), code at commit `519f247`. A pilot checks that everything works. With 12 families, everything below is a lead and not a result.

> **Update, 23 December:** the [repeated pilot](../2026-12-23_pilot_with_control/README.md) has a control that was missing here. About two thirds of the main lead (in bold below) turned out to be a reaction to the main witness's name.

**It works.** Every prompt was read, both lenses loaded, and "yes" or "no" gets 99% of the probability at the answer position. The run took about 5 minutes.

## Leads

| What we saw | Numbers |
|---|---|
| The quick answer mostly says "no" | "yes" in 18% of the chains, right in 45% (always saying "yes" would give 57%) |
| The placebo is needed | An *irrelevant* accusation alone pushes the answer toward "no" by 0.19 logits (95% interval 0.12 to 0.28), in 12 of 12 families |
| From the second accuser on, every step pushes toward "yes", right or wrong | 0.04 logits (0.01 to 0.05), p = 0.014 |
| **An accusation against the main witness makes the story count less** | 49% of the story's own lean is left, against 81% after an irrelevant accusation (p = 0.012, corrected for six steps) |
| The model does not notice that the accuser is accused | the story counts as much as before (40% against 39%) |
| Inside the model, the first step leaves clear traces, the second does not | J++ lens, question mark to answer: 26 significant places for 0 → 1, 1 for 1 → 2 |
| The witness maps show an echo, not logic | stripes; no layer gets hops 2 and 3 right together |

## Fixed before the full run

1. **A control was missing.** An accusation against the main witness also repeats his name. The pilot cannot tell which of the two the model reacts to. In the full run, somebody also says something harmless about him ("Zoe is a chess player").
2. **Free replies were cut off.** 26 of 42 replies hit the limit of 500 tokens and were counted as wrong. Of the 16 finished ones, 11 are right, but these are mostly the short chains. The limit is now 1,500, and cut-off replies are not counted.
3. **The verdict rule could be fooled.** With the push toward "yes", one real step would have been reported as "multi-step". Details in [`notes/02_depth_sweep_plan.md`](../../../notes/02_depth_sweep_plan.md).

## Files

All files are the originals from Drive, except `story_weight.csv` and `story_weight.png`, which were made afterwards from `answers.csv` (`story_weight` in `src/sweep_analysis.py` and `plot_story_weight` in `src/viz_sweep.py`). The `verdict` in `run_info.json` ("habit") comes from the old rules; with the new ones, as far as they can be applied without the missing control, it is "discount". In `free_answers.csv`, ignore `correct` where `finished` is False. The raw readings (`readings.npz`, 13 MB) are only on Drive.
