# Experiment 02, pilot again with the new control, 23 December 2026

The same 12 families as in the [first pilot](../2026-12-22_pilot/README.md), on a Colab L4, code at commit `66f34ed`. New are the control with a *harmless remark* ("Zoe is a chess player") and free replies of up to 1,500 tokens. All quick answers are the same as the day before. With 12 families, everything below is a lead and not a result.

> **Update after the full run:** averaging over all prompts hides something. After the main witness has spoken, the accusation takes 0.21 off the story's weight and the harmless remark −0.10 (p = 0.03). Before he has spoken, both take away the same (0.38 and 0.37). The [full run](../2026-12-23_full/README.md) shows the same with 100 other stories.

## Leads

| What we saw | Numbers |
|---|---|
| **About two thirds of the first pilot's main lead are a reaction to the main witness's *name*** | An accusation against him takes 0.33 off the story's weight, a harmless remark about him 0.21. That leaves 0.11 for the accusation itself (95% interval 0.03 to 0.36, p = 0.06) |
| **The accusation itself seems to count from layer 23 on** ([figure](fig2b_accusation_by_layer.png)) | From layer 19 to 22, both sentences take away about the same share of the story's lean (25 to 33% and 23 to 29%). From layer 23 on, the accusation takes 29 to 37% and the remark 18 to 23%. All three lenses agree, but no layer is significant on its own (p > 0.4) |
| The model can solve most chains when it may write first | 29 of 36 finished replies are right (81%). The quick answers to the same 36 prompts are all "no", which is right 17 times |
| Long chains need long replies | 6 of 42 replies were still cut off, all of them on chains with two or more accusers |

The verdict is "mention": something changes when the main witness is accused, but not clearly more than after a harmless remark.

## What this means for the full run

The rules and the 100 families stay as they are. The predictions, written before the results of the full run were seen, are in [`notes/02_depth_sweep_plan.md`](../../../notes/02_depth_sweep_plan.md).

## Files

All files are the originals from Drive, except for three additions:

- `accusation_by_layer.csv` and `fig2b_accusation_by_layer.png` were made from the small file `readings_answer.npz` on Drive, with `load_answer_readings` in `src/sweep_run.py` and `accusation_by_layer` in `src/sweep_analysis.py`. They hold all prompts together. The notebook now shows only the prompts in which the new sentence comes after the testimony.
- `control_by_position.csv` separates "after" from "before" (function of the same name in `src/sweep_analysis.py`).
- The column `accuser` in `answers.csv` says whether the first accuser speaks before or after the main witness. It comes from building the 12 stories again with the same seed.
