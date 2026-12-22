# Experiment 02: plan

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
3. Both scores at every layer, with the plain, J and J++ lens.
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

## What the pilot changed

The pilot (12 families, 22 December 2026, [`results/02_depth_sweep/2026-12-22_pilot`](../results/02_depth_sweep/2026-12-22_pilot/README.md)) led to five changes:

1. **Two steps in a row no longer prove two hops.** From the second accuser on, every step pushed the answer a little toward "yes", right or wrong. Together with one real step this looks like a reach of 2. In 100 simulated full runs with the pilot's numbers and one real step, the old rule said "multi-step" 100 times and the new one never. A reach of 3 means that the answer turned around twice, which no push can do.
2. **A new test, the story weight.** Some stories lean toward "yes" and others toward "no" before anybody is accused. When the main witness is accused, the model may simply care less about the story. Then the first group moves toward "no" and the second toward "yes", and the average stands still. The pilot suggested this hypothesis (0.81 → 0.49 of the lean is left), so it cannot also prove it.
3. **A new control, the harmless remark.** An accusation against the main witness also repeats his name, and the pilot cannot tell the two apart. In simulations with the pilot's numbers and 100 families, the control confirms a real effect in at least 99% of the runs, even if it is only half as large as in the pilot. If only the name matters, the effect passes in 2% of the runs.
4. **The full run uses other families** (another seed), so that it is an independent test of the hypothesis.
5. **Free replies may be 1,500 tokens long** instead of 500, and replies that are cut off are left out instead of being counted as wrong.

**Predictions for the full run**, if the pilot was right: the story weight falls at 0 → 1 and clearly more than after a harmless remark, it does *not* recover at 1 → 2, and the verdict is "discount" or "one hop".

If we fine-tune: on a similar task, Curth et al. ([arXiv:2604.12426](https://arxiv.org/abs/2604.12426)) saw answers to harder puzzles move to later layers after full fine-tuning, but hardly after LoRA.

**Size.** In simulations with 100 families, a step with an effect of 0.4 standard deviations across families is found in 95% of the runs, and one of 0.3 in 60% (corrected for six steps). The pilot (12 families) finds an effect of 0.4 in only 7% of the runs, so it checks that everything works and nothing more.

## Limits

- The harmless remark was not part of the pilot. So far it has only been tested on artificial models with a known mechanism.
- The lenses only see what can be said in words such as yes and no. If they find nothing, a trained probe may still find it.
- J and J++ were fitted by others on Wikipedia text, not on chat prompts.
- A lens observes. Causes need patching.
