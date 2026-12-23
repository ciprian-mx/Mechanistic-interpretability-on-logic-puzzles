# Experiment 02: plan

**Status:** done. The full run of 23 December 2026 is compared with the predictions below in [`02_depth_sweep_findings.md`](02_depth_sweep_findings.md).

**Question.** How many accusers in a row can the model follow in a quick answer, and at which layer does each one count?

**Why now.** Experiment 01 found no trace of the correct answer, but its puzzles were deep. If the model follows one or two accusers, only short chains can show it. The depth × layer hypothesis needs at least two steps that the model gets right.

## Design

- **Families.** Eight speakers with fixed names, one claim, one accusation phrase, a fixed place for every sentence. Depths 0 to 6.
- **A step changes one name.** One irrelevant accusation is aimed at the last accuser of the chain instead of at a stranger. The correct answer flips.
- **Placebo.** The same sentence is aimed at another speaker who has nothing to do with the claim. The answer stays.
- **Main comparison.** Depth d + 1 against the placebo of depth d. Same length, same words, same number of accusations, and a speaker's name in the same place.
- **Harmless remark** (added after the pilot). At depth 0, the first accuser says something harmless instead, about the main witness or about an irrelevant speaker ("Zoe is a chess player").

| What could fool us | How the design handles it |
|---|---|
| Longer prompts, more accusations | identical in every prompt |
| A repeated name | the placebo repeats a name as well |
| The *main witness's* name is repeated, not only accused | the harmless remark repeats it without accusing |
| Position of a sentence | fixed inside a family; three orders (main first, main last, shuffled) |
| "More accusers, more no", or any other one-way push | the right direction alternates, so a push is wrong at every second step |
| The word read last | both "yes or no" and "no or yes" |
| Accusation phrase, claim, names | balanced or random across families, equal inside a family |
| Testing many layers | permutation test over all steps and layers together |
| Prompts of one family are alike | one family counts as one observation |

## What we measure

1. The quick answer at each step: share of pairs that move the right way.
2. The *story weight* at each step: how much of the story's own lean is left in the answer (added after the pilot). For step 0 → 1, both scores are also compared with the harmless remark.
3. Both scores at every layer, with the plain, J and J++ lens. For step 0 → 1 also: from which layer on does an accusation do more than a harmless remark?
4. The first score at every token from the question mark to `Answer:`.
5. The status of each witness at the end of their own sentence (order "main last").
6. The free reply to some of the same prompts, to see whether the model can solve them at all.

## Decision rule for the full run

Fixed on 22 December 2026, after the pilot and before the full run. A step counts if it moves the right way with p < 0.05 after correction for all six steps. The *reach* is the number of steps in a row that count, starting from 0 → 1. "Clearly more than a harmless remark" means p < 0.05 for the difference between the two. Read the table from top to bottom: the first line that fits decides.

| What we find | Name | Next experiment |
|---|---|---|
| Reach of 3 or more | multi-step | does each step appear at a deeper layer? Patch each one there |
| Reach of 1 or 2, and step 0 → 1 does clearly more than a harmless remark | one hop, or *counting* if a step that should say "yes" pushes toward "no" | patch the layers where step 0 → 1 appears |
| The story counts less after 0 → 1, and an accusation does clearly more than a harmless remark | discount | patch step 0 → 1 in the stories with the strongest lean |
| Reach of 1 or 2, or the story counts less, but not clearly more than after a harmless remark | mention | as for habit |
| None of these | habit | compare with free replies, fine-tune on answers only, repeat |

If we fine-tune: on a similar task, Curth et al. ([arXiv:2604.12426](https://arxiv.org/abs/2604.12426)) saw answers to harder puzzles move to later layers after full fine-tuning, but hardly after LoRA.

## What the pilot changed

The pilot (12 families, 22 December 2026, [`results/02_depth_sweep/2026-12-22_pilot`](../results/02_depth_sweep/2026-12-22_pilot/README.md)) led to five changes:

1. **Two steps in a row no longer prove two hops.** From the second accuser on, every step pushed the answer a little toward "yes", right or wrong. Together with one real step this looks like a reach of 2. In 100 simulated full runs with the pilot's numbers and one real step, the old rule said "multi-step" 100 times and the new one never. A reach of 3 means that the answer turned around twice, which no push can do.
2. **A new test, the story weight.** Some stories lean toward "yes" and others toward "no" before anybody is accused. When the main witness is accused, the model may simply care less about the story. Then the first group moves toward "no" and the second toward "yes", and the average stands still. The pilot suggested this hypothesis (0.81 → 0.49 of the lean is left), so it cannot also prove it.
3. **A new control, the harmless remark.** An accusation against the main witness also repeats his name, and the pilot cannot tell the two apart. So somebody now also says something harmless about him.
4. **The full run uses other families** (another seed), so that it is an independent test of the hypothesis.
5. **Free replies may be 1,500 tokens long** instead of 500, and replies that are cut off are left out instead of being counted as wrong.

## The pilot again, with the control

On 23 December 2026 the pilot was repeated with the harmless remark, on the same 12 families ([`results/02_depth_sweep/2026-12-23_pilot_with_control`](../results/02_depth_sweep/2026-12-23_pilot_with_control/README.md)).

- An accusation against the main witness takes 0.33 off the story's weight, a harmless remark about him 0.21. So about two thirds of the effect come from his name, and 0.11 are left for the accusation itself (p = 0.06).
- The accusation takes away more than the remark only from layer 23 on, in all three lenses. This is not significant with 12 families.

This adds one question to the full run: **from which layer on does the accusation itself count?** The answer is the first layer at which it takes away clearly more than the remark, for three layers in a row, with p < 0.05 after correction for all layers of a lens. Everything else stays as it is.

**Predictions for the full run**, written on 23 December 2026 before its results were seen:

1. The story counts less after an accusation against the main witness *and* after a harmless remark about him.
2. The accusation takes away more than the remark, by about 0.1. Then the verdict is "discount". If not, it is "mention".
3. The story weight does not recover at 1 → 2.
4. The accusation itself starts to count between layers 23 and 27, in all three lenses, and not earlier.

**Are 100 families enough?** In simulations with the numbers of the repeated pilot, they find the gap in the answer in every run, and in 87% of the runs if it is only half as large. They find a gap that starts at layer 23 in every run as well, and in 62 to 70% if it is half as large. Without any gap, at most 2% of the runs report one.

For the steps themselves (corrected for six steps), 100 families find an effect of 0.4 standard deviations across families in 95% of the runs, and one of 0.3 in 60%. The pilot with its 12 families finds an effect of 0.4 in only 7% of the runs.

## Limits

- A harmless remark looks different from the six accusations around it, an accusation does not. The remark may therefore draw extra attention to the main witness, which would make this control too strict.
- The lenses only see what can be said in words such as yes and no. If they find nothing, a trained probe may still find it.
- J and J++ were fitted by others on Wikipedia text, not on chat prompts.
- A lens observes. Causes need patching.
