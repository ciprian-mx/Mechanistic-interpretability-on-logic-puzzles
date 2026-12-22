# Experiment 02: plan

**Question.** How many accusers in a row can the model follow in a quick answer, and at which layer does each one count?

**Why now.** Experiment 01 found no trace of the correct answer, but its puzzles were deep. If the model follows one or two accusers, only short chains can show it. The depth × layer hypothesis needs at least two steps that the model gets right.

## Design

- **Families.** Eight speakers with fixed names, one claim, one accusation phrase, a fixed place for every sentence. Depths 0 to 6.
- **A step changes one name.** One irrelevant accusation is aimed at the last accuser of the chain instead of at a stranger. The correct answer flips.
- **Placebo.** The same sentence is aimed at another speaker who has nothing to do with the claim. The answer stays.
- **Main comparison.** Depth d + 1 against the placebo of depth d. Same length, same words, same number of accusations, and a speaker's name in the same place.

| What could fool us | How the design handles it |
|---|---|
| Longer prompts, more accusations | identical in every prompt |
| A repeated name | repeated in the placebo as well |
| Position of a sentence | fixed inside a family; three orders (main first, main last, shuffled) |
| "More accusers, more no" | the right direction alternates, so this habit is wrong at every second step |
| The word read last | both "yes or no" and "no or yes" |
| Accusation phrase, claim, names | balanced or random across families, equal inside a family |
| Testing many layers | permutation test over all steps and layers together |
| Prompts of one family are alike | one family counts as one observation |

## What we measure

1. The quick answer at each step: share of pairs that move the right way.
2. The same score at every layer, with the plain, J and J++ lens.
3. The same score at every token from the question mark to `Answer:`.
4. The status of each witness at the end of their own sentence (order "main last").
5. The free reply to some of the same prompts, to see whether the model can solve them at all.

## Decision rule, fixed before the run

A step counts if it moves the right way with p < 0.05 after correction for all six steps. The *reach* is the number of steps in a row that count, starting from 0 → 1.

| Reach | Name | Next experiment |
|---|---|---|
| 0 | habit | compare with free replies, fine-tune on answers only, repeat |
| 1, and later steps go the wrong way | counting | as for habit |
| 1 | one hop | patch the layers where step 0 → 1 appears |
| 2 or more | multi-step | does each step appear at a deeper layer? Patch each one there |

If we fine-tune: on a similar task, Curth et al. ([arXiv:2604.12426](https://arxiv.org/abs/2604.12426)) saw answers to harder puzzles move to later layers after full fine-tuning, but hardly after LoRA.

**Size.** In simulations with 100 families, a step with an effect of 0.4 standard deviations across families is found in 95% of the runs, and one of 0.3 in 60% (corrected for six steps). The pilot (12 families) finds an effect of 0.4 in only 7% of the runs, so it checks that everything works and nothing more.

## Limits

- The lenses only see what can be said in words such as yes and no. If they find nothing, a trained probe may still find it.
- J and J++ were fitted by others on Wikipedia text, not on chat prompts.
- A lens observes. Causes need patching.
