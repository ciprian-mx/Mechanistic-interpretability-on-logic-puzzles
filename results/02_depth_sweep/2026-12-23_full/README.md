# Experiment 02, full run, 23 December 2026

`Qwen/Qwen3.5-4B` on a Colab L4: 100 stories that were not in the pilot, 90 prompts each (9,000 in all), and 210 free replies. Code at commit `66f34ed`.

**Result: discount.** Once the main witness is accused, his story counts less. But the model does not turn this into a "no", and there is no sign that it notices when the accuser is accused in turn. All numbers and what they mean: [`notes/02_depth_sweep_findings.md`](../../../notes/02_depth_sweep_findings.md).

## Where to look

| Question | Figure | Tables |
|---|---|---|
| Does the quick answer follow the chain? | [fig1](fig1_answers.png) | `answer_steps.csv` |
| Does the story count less once its witness is accused? | [fig2](fig2_story_weight.png) | `story_weight.csv`, `remark_control.csv`, `story_weight_by_layer.csv` |
| Does the accusation itself count, and from which layer on? | [fig2b](fig2b_accusation.png) | `control_by_position.csv`, `position_checks.csv`, `accusation_by_layer.csv` |
| At which layer does each step appear? | [fig3](fig3_steps_by_layer.png) | `steps_by_layer.csv`, `first_layers.csv` |
| At which token does it become readable? | [fig4](fig4_tail_maps.png) | `tail_maps.csv` |
| Does a new accusation travel down the chain? | [fig5](fig5_witness_maps.png) | `witness_steps.csv` |
| Can the model solve the chain when it may write first? | [fig6](fig6_quick_vs_free.png) | `free_answers.csv` |
| From which layer on can the lenses be trusted? | [fig0](fig0_lens_quality.png) | `lens_quality.csv` |

`answers.csv` holds the quick answer to every prompt, `families.csv` the stories, and `run_info.json` all settings and versions.

## What was added or needs care

All files are the originals from Drive, except for these points:

- **New files.** `control_by_position.csv`, `position_checks.csv`, `accusation_by_layer.csv` and `fig2b_accusation.png` were made after the run from `answers.csv` and `readings_answer.npz`, with the functions of the same names in `src/sweep_analysis.py` and `plot_accusation` in `src/viz_sweep.py`. The notebook now makes them itself.
- **New column.** `accuser` in `answers.csv` says whether the first accuser speaks before or after the main witness. It comes from building the 100 stories again with the same seed.
- **Two wrong lines in the old verdict.** In `run_info.json`, "Seen inside but not in the answer" and "hops 2 and 3 are both right at some layers" come from rules that were too generous. The findings explain why.
- **Model version.** `revision` is empty in `run_info.json` because of a bug that is now fixed. The run used commit `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, the newest one since 2 March 2026.

The raw readings (`readings.npz`, 125 MB, and `readings_answer.npz`, 3 MB) are only on Drive.
