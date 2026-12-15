# ARCHITECTURE.md: Model, Stack and Experimental Setup
 
> Technical decisions for the project. Update this file whenever a decision changes.
> Status legend: ✅ decided · 🟡 proposed, to confirm · ❓ open / to verify
 
---
 
## 1. Main model ✅
 
**`Qwen/Qwen3.5-4B`**: the same model used in the ArgPart (PART shared task) system. Using it again keeps Paper A and Paper B comparable.
 
Facts from the Hugging Face model card (retrieved Dec 2026):
 
| Property | Value |
|---|---|
| Model type | `qwen3_5` (loaded with `AutoModelForMultimodalLM` + `AutoProcessor` in the card's example) |
| Parameters | ~4B language model; ~5B total on the Hub (includes vision encoder) |
| Layers | 32 |
| Hidden size (`d_model`) | 2560 |
| Layer layout | **Hybrid:** 8 blocks × (3 × Gated DeltaNet → FFN, then 1 × Gated Attention → FFN) |
| Gated DeltaNet (linear attention) | 32 V heads, 16 QK heads, head dim 128 |
| Gated Attention (full attention) | 16 Q heads, 4 KV heads (GQA), head dim 256, RoPE dim 64 |
| FFN intermediate size | 9216 |
| Vocabulary | 248,320 (padded), embeddings **tied** to LM head |
| Context | 262,144 tokens native |
| Multimodal | Yes (vision encoder, early fusion). We use **text only**. |
| Thinking mode | **On by default** (`<think>` block). Disable with `enable_thinking=False` in the chat template. |
| License | Apache-2.0 (compatible with PART rules) |
| `transformers` | The card asks for the **latest main branch** |
 
❓ **Verify in the loaded config** which layer indices are full attention vs. Gated DeltaNet (from the layout above, likely every 4th layer: 3, 7, 11, …, 31 with 0-indexing). Read it from `model.config` (e.g. a `layer_types`-style field) rather than hard-coding.
 
### What the hybrid architecture means for interpretability
 
Only **8 of 32 layers** are standard softmax attention. The other 24 are **Gated DeltaNet**: linear attention with a recurrent state carried along the sequence, so there is no softmax attention-pattern matrix to inspect.
 
| Method | Works on Qwen3.5-4B? | Note |
|---|---|---|
| Residual-stream probing | ✅ all 32 layers | Main tool. Probe after each block. |
| Logit lens | ✅ | Apply final norm + tied embedding matrix to each layer's residual. Tuned lens needs training. |
| Activation patching (residual, MLP/FFN, layer output) | ✅ | Architecture-agnostic. |
| Head-level patching / attention patterns | ⚠️ only the 8 full-attention layers | DeltaNet layers: patch the layer output or its recurrent state, not "heads" in the usual sense. |
| Path patching / circuit discovery (ACDC, edge pruning) | ⚠️ harder | Existing tools assume standard attention. Expect custom code. |
| DAS / causal abstraction | ✅ | Works on residual-stream subspaces. |
 
**Consequences:**
1. **TransformerLens is not used for Qwen3.5.** It supports a fixed list of standard architectures; a hybrid Gated DeltaNet model is very unlikely to be supported. Use **nnsight** (works with any PyTorch/HF model through hooks on modules).
2. **Risk and opportunity:** mechanistic work on hybrid linear-attention models is much rarer than on standard transformers. This adds novelty, but the tooling is less mature.
 
### Comparison model 🟡 (proposed, discuss with supervisor)
 
To check whether findings depend on the hybrid architecture, add a **standard-transformer control** from the same family, e.g. **`Qwen/Qwen3-4B`**. Use it only for the main probing/patching results, not for the whole project.
 
---
 
## 2. Small from-scratch model (RQ4: generalization and grokking) 🟡
 
- A small standard transformer (e.g. 2–6 layers, d_model 128–256) trained **from scratch** on **symbolic** attack graphs (tokens for arguments and attack edges, not natural language).
- Built with **TransformerLens `HookedTransformer`** from a config: full hook access, easy analysis.
- Train on shallow graphs, test on deeper ones; long training with weight decay to look for grokking.
- Rationale: grokking appears in small models trained from scratch, not when fine-tuning a pretrained 4B model on 3,000 examples.
 
---
 
## 3. Software stack ✅
 
| Purpose | Library |
|---|---|
| Model loading | `transformers` (**main branch**, required by Qwen3.5), `accelerate` |
| Interpretability on Qwen3.5 | `nnsight` |
| Interpretability on the from-scratch model | `transformer_lens` |
| Fast Gated DeltaNet kernels (optional) | `flash-linear-attention`, `causal-conv1d` ❓ verify they install on Colab and are used by the model; the pure-PyTorch path works without them, only slower |
| Data | `datasets`, `huggingface_hub` (PART data: `michiel/argpart`) |
| Graphs and solver | `networkx` (plus our own generator and solver in `src/`) |
| Probes and statistics | `scikit-learn`, `scipy`, `numpy`, `pandas` |
| Plots | `matplotlib`, `seaborn` |
| Experiment tracking | `wandb` (or CSV in `results/`) |
| Tensor utilities | `einops`, `tqdm` |
 
`torch` is **not** listed in `requirements.txt`: Colab ships a CUDA build, and reinstalling it can break CUDA.
 
---
 
## 4. Compute and workflow: Google Colab ✅
 
Experiments run in **Colab notebooks** (paid subscription; GPUs: L4 24 GB, A100 40/80 GB).
 
**Memory estimate (approximate):** ~5B params × 2 bytes (bf16) ≈ 10 GB for weights. This fits on an L4 for inference, probing and patching. Caching activations for many prompts × 32 layers × 2560 dims adds up quickly: store only the positions you need, on CPU or Drive, in fp16.
 
### Notebook setup cell (template)
 
```python
# 1. Get the code
!git clone https://github.com/<user>/argmech.git   # or: git pull if already cloned
%cd argmech
!pip install -q -r requirements.txt
 
# 2. Persist caches and results on Drive
from google.colab import drive
drive.mount('/content/drive')
import os
os.environ["HF_HOME"] = "/content/drive/MyDrive/hf_cache"   # avoid re-downloading the model each session
RESULTS_DIR = "/content/drive/MyDrive/argmech_results"
 
# 3. Import shared code
import sys; sys.path.append("src")
```
 
### Conventions for notebooks
- Notebooks live in `notebooks/` and are **numbered**: `01_baseline_prompting.ipynb`, `02_logit_lens.ipynb`, `03_probing.ipynb`, `04_activation_patching.ipynb`, …
- **Reusable code goes in `src/`** (generator, solver, prompt templates, hooks, probes), not copy-pasted between notebooks.
- First cell of every notebook: setup cell above + a config dict (model id, seed, dataset, n_samples) that is logged with the results.
- Every figure saved to `results/<notebook_number>_<name>.png` together with the commit hash.
- **Restart and run all** before trusting a result (no hidden state from out-of-order cells).
- Clear large outputs before committing notebooks.
 
---
 
## 5. Inference settings ✅
 
| Setting | Value | Why |
|---|---|---|
| Precision | `bfloat16` | Native dtype; fits on L4. |
| Mode | `model.eval()`, `torch.no_grad()` for analysis | Deterministic forward passes. |
| Decoding (evaluation) | Greedy (`do_sample=False`) | Reproducible answers. |
| **No-CoT condition** | `enable_thinking=False` | Interpretability is done on the direct-answer forward pass. |
| **CoT condition (RQ1)** | `enable_thinking=True` | Compare accuracy with and without thinking. |
| Answer readout | Logit difference `logit("yes") − logit("no")` at the answer position | Standard metric for patching (more stable than probabilities). ❓ Check exact token ids for " yes"/" no" and "Yes"/"No" in the Qwen3.5 tokenizer. |
| Seeds | Fixed and recorded; ≥ 3 seeds for reported numbers | Reproducibility. |
 
❓ **Loading text-only:** confirm whether the language model can be loaded without the vision tower (e.g. a causal-LM class or a `language_model` submodule) to save memory. Otherwise load the full model and only use the text path.
 
---
 
## 6. Prompt and data design for interpretability ✅
 
- Use **templated prompts** generated by our own generator (`src/`), so each argument occupies a predictable token span.
- Build **clean/corrupted pairs that differ by exactly one attack edge** (or one attack word) for patching.
- Control variables: graph depth, shape (chain vs. star tree), parity, argument order, names, irrelevant testimonies.
- Validate every generated item against the symbolic solver before use.
 
---
 
## 7. Decision log
 
| Date | Decision | Reason |
|---|---|---|
| 2026-12-15 | Main model: `Qwen/Qwen3.5-4B` | Same as ArgPart system; ≤ 8B; Apache-2.0 |
| 2026-12-15 | Interpretability library: `nnsight` (TransformerLens only for the from-scratch model) | Hybrid Gated DeltaNet architecture is not supported by TransformerLens |
| 2026-12-15 | Experiments run in Colab notebooks | Paid Colab subscription; L4/A100 available |
| | _next decision…_ | |
 
## 8. Open items
 
- [ ] Confirm full-attention layer indices from `model.config`.
- [ ] Confirm text-only loading path and memory use on L4.
- [ ] Check whether `flash-linear-attention` / `causal-conv1d` install and speed things up on Colab.
- [ ] Pin the `transformers` commit once everything works (`pip freeze > requirements.lock.txt`).
- [ ] Decide with supervisor on the `Qwen/Qwen3-4B` control model.
- [ ] Check yes/no token ids for the logit-difference metric.
 