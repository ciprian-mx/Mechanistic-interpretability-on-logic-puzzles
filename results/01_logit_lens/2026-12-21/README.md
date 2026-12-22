# Experiment 01, plain logit lens, 21 December 2026

`Qwen/Qwen3.5-4B` on a Colab L4, code at commit `f7dd109`. What we learned: [`notes/01_logit_lens_findings.md`](../../../notes/01_logit_lens_findings.md).

| File | What it is |
|---|---|
| `full_run.ipynb` | the notebook with all outputs, 408 puzzles |
| `pilot_run.ipynb` | the same for the pilot, 144 puzzles |
| `per_layer.csv`, `summary.csv`, `run_info.json` | original tables and settings of the full run |
| `fig2` to `fig6`, `auc_by_layer.csv`, `layer_contributions.csv` | the full run scored again on 22 December with the corrected code |

**Use the figures in this folder, not the ones inside the two notebooks.** Those were made with the old, sign-based measures. For the same reason, ignore these columns of `summary.csv`: `emergence_layer`, `truth_emergence_layer`, `confident_emergence_layer`, `n_flips`, `peak_correct_layer`, `peak_signed_margin` and `lost_correct_answer`.

The tables of the pilot are not here. Both runs saved to the same file names, so the full run replaced them (now fixed: each mode has its own folder).

To score the tables again, without a GPU, from the main folder of the repository:

```python
import pandas as pd
from src.viz_logit_lens import plot_layer_curves

folder = "results/01_logit_lens/2026-12-21"
per_layer, summary = pd.read_csv(f"{folder}/per_layer.csv"), pd.read_csv(f"{folder}/summary.csv")
plot_layer_curves(per_layer, summary, full_layers=range(3, 32, 4)).savefig("layer_curves.png")
```
