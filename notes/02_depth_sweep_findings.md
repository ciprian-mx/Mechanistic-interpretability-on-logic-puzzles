# Experiment 02: findings

Full run of 23 December 2026: `Qwen/Qwen3.5-4B`, 100 stories that were not in the pilot, 90 prompts each, code at commit `66f34ed`. Tables and figures: [`results/02_depth_sweep/2026-12-23_full/`](../results/02_depth_sweep/2026-12-23_full/README.md).

**In short.** In a quick answer the model takes one soft step. Once the main witness is accused, his story counts about a third less. But the model does not turn this into a "no", and there is no sign that it notices when the accuser is accused in turn. When it may write first, it solves most of the same chains.

**Two words used below.** The *story weight* says how much of a story's own lean toward "yes" or "no" is left in the answer (1 = all of it, 0 = nothing). A *harmless remark* ("Zoe is a chess player") names the main witness just like an accusation does ("Zoe is a liar"), but says nothing against him.

## What the planned tests show

The tests, the rules and the predictions were fixed before the results were seen ([plan](02_depth_sweep_plan.md)).

| Finding | Numbers |
|---|---|
| The quick answer does not follow the chain | "yes" in 21% of the chains, right in 48%. Always saying "yes" would be right in 57% |
| From the second accuser on, everybody just pushes toward "yes", right or wrong | 0.05 logits per accuser (95% interval 0.04 to 0.06, p = 0.0002). So the steps 2 → 3 and 4 → 5 go the wrong way |
| An accusation makes the main witness's story count less | story weight 0.50, against 0.75 if somebody else is accused (p = 0.0002) |
| On average, a harmless remark about him does almost as much | the accusation takes 0.25 off the story weight, the remark 0.19. Difference 0.05 (0.01 to 0.10), p = 0.02 |
| There is no second step | when the accuser is accused as well, the story weight stays the same (0.42 and 0.44, p = 0.60). At most 0.05 comes back, a fifth of what the first accusation took away |
| The model can solve most chains when it may write first | 159 of 196 finished replies are right (81%). Its quick answers to the same chains: 48% |

By the rules in the plan, this is a **discount**.

| Prediction | Did it hold? |
|---|---|
| 1. The story counts less after an accusation, and also after a harmless remark | yes |
| 2. The accusation takes away about 0.1 more than the remark | yes, but only 0.05 |
| 3. The story weight does not recover at step 1 → 2 | yes |
| 4. The accusation itself starts to count between layers 23 and 27, in all three lenses | no. With all prompts together, only single layers between 27 and 30 show it, never three in a row |

## Found in the data, not predicted

**It matters whether the new sentence comes before or after the main witness's own.**

![How much of the story's lean is lost](../results/02_depth_sweep/2026-12-23_full/fig2b_accusation.png)

| The new sentence comes | An accusation takes off | A harmless remark takes off | Difference |
|---|---|---|---|
| after his testimony | 0.25 | 0.05 | 0.20 (0.11 to 0.30), p = 0.0002 |
| before his testimony | 0.25 | 0.33 | −0.09 (−0.15 to −0.03), p = 0.002 |

After the testimony, the model tells an accusation from a harmless remark. Before it, anything that is said about the witness makes his story count less. The average over both hides this, which is why the planned comparison looks so weak.

After the testimony, the accusation itself counts from layer 19 (J++ lens), 21 (J) or 23 (plain) up to the last layer. Layers 19 and 23 are full-attention layers with which this model looks things up, according to Zeng ([arXiv:2611.01909](https://arxiv.org/abs/2611.01909)).

**How far can we trust this?**

- We saw it when we compared the orders "main first" and "main last". Then we predicted it for the shuffled prompts, where chance decides what comes first, and found it there as well: a difference of 0.12 after the testimony (p = 0.002) and −0.07 before it (p = 0.04).
- The 12 stories of the pilot agree: 0.21 against −0.10 after the testimony (p = 0.03), 0.38 against 0.37 before it (p = 0.94).
- It holds for both answer formats, and without the fifth of the stories that lean most (`position_checks.csv`).
- One doubt is left. "After the testimony" also means that the main witness speaks early. The shuffled prompts can only just separate the two (p = 0.045 for the remark, if we account for his place in the text). So this needs a test on new stories.

## What does not hold

- **The model does not work out the later steps and then forget them.** The verdict that the notebook printed said so ("Seen inside but not in the answer: 1 → 2, 2 → 3, …"), but its rule was too generous: each step only had to show up at *some* layer. In fact layers 16 to 19 push toward "no" with every accuser and layers 23 to 31 toward "yes", so each of the two pushes gets half of the steps right. From step 1 → 2 on, no lens gets two neighbouring steps right at the same layer.
- **The witness maps show no tracking either.** At layers 6 to 8 of the J lens (words true/false), hops 2 and 3 are both right, but hops 1, 4 and 6 are wrong. An echo that turns around once along the chain looks exactly like this. No layer gets hops 2, 3 and 4 right together.

Both rules are corrected, and fake models that fooled the old ones are now part of the tests.

## What this means for the main hypothesis

The hypothesis says that a witness deeper in the chain is decided at a deeper layer. Quick answers cannot test it, because the model takes only one step there. The skill itself exists, since the model solves most chains in writing. So there are two ways on: find out how the one step works, and look for more steps where the model really takes them.

## Leads, not results yet

- **Accusations also spread general distrust.** An accusation against somebody irrelevant costs the main witness's story 0.13 more than a harmless remark about the same person (p = 0.0002), and it pushes the answer toward "no" by 0.10 logits.
- **In writing, the model stumbles over the rule and not only over long chains.** All four wrong replies on chains with a single accuser make the same mistake: they do not believe the accuser because nobody confirms him. The rule says the opposite: everybody is believed unless accused.

## Limits

- One model, one task, sentences from one template.
- A harmless remark stands out among the accusations around it. It may draw extra attention to the main witness.
- The free replies come from only 10 stories. 14 of the 210 were cut off, 8 of them at depth 6.
- A lens shows what can be read at a layer, not what causes the answer.

## Next: Experiment 03, patching

1. **Where is the one step taken?** Use prompts in which the main witness speaks first, because there the accusation and the harmless remark differ most. Swap hidden states between twin prompts, layer by layer and sentence by sentence, and see when the story weight falls. Candidates are layers 19, 23 and 27.
2. **Use 100 new stories,** so that the same run also repeats the test above. Prediction, written before that run: after the testimony, an accusation takes at least 0.1 more off the story weight than a harmless remark. Before it, it does not.
3. **After that, more than one step:** read the lenses while the model writes its reasoning, or fine-tune it on answers only and repeat this sweep.
