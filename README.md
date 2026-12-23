# Mechanistic interpretability on logic puzzles

Can a small language model follow a chain of accusations in its head, and if so, in which layers?

We give `Qwen/Qwen3.5-4B` short witness puzzles ("Adam says that Zoe is a liar, Cora says that Adam is a liar, can we believe Zoe?") and look inside the model while it answers. The puzzles have one correct answer, which a simple solver computes exactly, so we always know what the model *should* be thinking.

**Main hypothesis.** The model works out who is believed layer by layer: a witness deeper in the chain is decided at a deeper layer.

## Results so far

**Experiment 01** (408 puzzles from the dataset, quick yes/no answers, 21 December 2026). Details: [`notes/01_logit_lens_findings.md`](notes/01_logit_lens_findings.md).

- **The quick answers are at chance:** 48.5% correct. The model says "yes" 17.7% of the time when "yes" is correct and 19.1% when "no" is.
- **No layer shows the correct answer.** The best of the 32 layers reaches an AUC of 54% (50% is a coin flip), which is what chance gives.
- **The model's own answer forms between layers 17 and 27**, with clear jumps at layers 17, 19 and 23.
- **Sentence order moves the answer more than logic does:** 26.5% "yes" when the sentences are shuffled, 10.6% when the main witness speaks first.

**Experiment 02** (100 stories, chains of 0 to 6 accusers, pairs of prompts that differ in a single name, 23 December 2026). Details: [`notes/02_depth_sweep_findings.md`](notes/02_depth_sweep_findings.md).

- **The quick answer takes one soft step and no second one.** Once the main witness is accused, his story counts about a third less. The model does not turn this into a "no", and there is no sign that it notices when the accuser is accused in turn.
- **It matters who speaks first.** After the main witness has spoken, an accusation makes his story count less, but a harmless remark about him ("Zoe is a chess player") hardly does. Before he has spoken, both do. We found this by looking at the data, so it still needs a test on new stories.
- **The accusation itself starts to count between layers 19 and 23,** depending on the lens (for sentences after the testimony).
- **When the model may write first, it solves most chains:** 81% of its finished replies are right, against 48% of its quick answers to the same chains.

![How much of the story's lean is lost](results/02_depth_sweep/2026-12-23_full/fig2b_accusation.png)

## Experiments

| | Notebook | Question | Status |
|---|---|---|---|
| 01 | [`notebooks/01_logit_lens.ipynb`](notebooks/01_logit_lens.ipynb) | At which layer does the answer appear? | plain lens done, tuned lens not run yet |
| 02 | [`notebooks/02_depth_sweep.ipynb`](notebooks/02_depth_sweep.ipynb) | How many accusers can the model follow, and in which layers? | done |
| 03 | planned | Which layers *cause* the one step that the model takes? (activation patching) | |

## Run an experiment on Google Colab

1. Push your latest changes: the notebook downloads the code from GitHub.
2. Open the notebook in Colab and choose an L4 GPU (*Runtime → Change runtime type*).
3. *Runtime → Run all*. The first run is a small pilot that checks that everything works.
4. Change `RUN_MODE` to `"full"` in the settings cell, then *Runtime → Restart session and run all*.

After every push, open the notebook again from GitHub and restart the session. Otherwise Colab may still use the old notebook or the old code. A freshly opened notebook always starts with `RUN_MODE = "pilot"`, so set it to `"full"` again.

Tables, figures and settings are saved in `results/<experiment>/<pilot or full>/` and copied to `MyDrive/argmech_results/`.

## Run the tests

The tests need no GPU and no download. They use a tiny model with the real Qwen3.5 code, and fake models with a known mechanism that the analysis has to find.

```bash
pip install -r requirements.txt torch pytest nbclient ipykernel
pytest                  # everything, including both notebooks from top to bottom
pytest -m "not slow"    # without the notebooks
```

## Where things are

```
data/          PART puzzles. Only train.jsonl is used; the three test sets stay untouched
notebooks/     one notebook per experiment
notes/         plan and findings of each experiment
results/       tables and figures of finished runs
src/
  part_data.py        read, write, solve and sample puzzles
  prompts.py          chat format, yes/no tokens, reading free replies
  model_utils.py      load the model, collect hidden states, write free replies
  lenses.py           plain and Jacobian lens, exact float32 readout
  tuned_lens.py       train and reuse a tuned lens
  logit_lens.py       Experiment 01: read every layer, score the readings
  sweep_puzzles.py    Experiment 02: matched chains that differ in one name
  sweep_run.py        Experiment 02: ask the model, read the lenses
  sweep_analysis.py   Experiment 02: score each step, print the verdict
  stats_utils.py      AUC, bootstrap intervals, permutation tests
  run_io.py           save results in one place, with a copy on Drive
  viz_*.py            figures
tests/         one file per part, plus a run of both notebooks
ARCHITECTURE.md       model, tools and technical decisions
```

## Data and licence

The puzzles come from PART, the Parameterized Argumentative Reasoning Task ([argpart.github.io](https://argpart.github.io/), Hugging Face `michiel/argpart`), introduced by Steging, Renooij and Verheij ([arXiv:2505.01539](https://arxiv.org/abs/2505.01539)). The code is under the licence in [`LICENSE`](LICENSE).
