# ARCHITECTURE.md: Model, Stack and Experimental Setup
 
> Technical decisions for the project. Update this file whenever a decision changes.
> Status legend: ✅ decided · 🟡 proposed, to confirm · ❓ open / to verify
 
---
 
## 1. Main model ✅
 
**`Qwen/Qwen3.5-4B`**: small enough to study on one Colab GPU, and a new kind of architecture (a hybrid) that has hardly been studied from the inside.
 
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
| License | Apache-2.0 |
| `transformers` | The released version 5.27.1 has the Qwen3.5 classes; no need for the main branch |
 
✅ **Full-attention layers:** 3, 7, 11, 15, 19, 23, 27, 31 (counting from 0); the other 24 are Gated DeltaNet. Confirmed on the loaded model. The code reads this from `config.layer_types`, never from a fixed list.
 
✅ **Loading without vision:** `Qwen3_5ForCausalLM` loads the language part alone and takes 8.4 GB of GPU memory in bfloat16.
 
### What the hybrid architecture means for interpretability
 
Only **8 of 32 layers** are standard softmax attention. The other 24 are **Gated DeltaNet**: linear attention with a recurrent state carried along the sequence, so there is no softmax attention-pattern matrix to inspect.
 
| Method | Works on Qwen3.5-4B? | Note |
|---|---|---|
| Residual-stream probing | ✅ all 32 layers | Main tool. Probe after each block. |
| Logit lens | ✅ | Apply final norm + tied embedding matrix to each layer's residual. |
| Jacobian lens (J, J++) | ✅ | Ready-made for this model: Hugging Face `neuronpedia/jacobian-lens`. No training needed. |
| Tuned lens | ✅ | Needs training. It is trained to imitate the final output, so it shows when the answer is predictable, not what a layer thinks. |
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
 
## 2. Small from-scratch model (generalization and grokking) 🟡
 
- A small standard transformer (e.g. 2–6 layers, d_model 128–256) trained **from scratch** on **symbolic** attack graphs (tokens for arguments and attack edges, not natural language).
- Built with **TransformerLens `HookedTransformer`** from a config: full hook access, easy analysis.
- Train on shallow graphs, test on deeper ones; long training with weight decay to look for grokking.
- Rationale: grokking appears in small models trained from scratch, not when fine-tuning a pretrained 4B model on 3,000 examples.
 
---
 
## 3. Software stack ✅
 
| Purpose | Library |
|---|---|
| Model loading | `transformers` 5.27.1, `accelerate` |
| Interpretability on Qwen3.5 | `nnsight` 0.8.4 |
| Interpretability on the from-scratch model | `transformer_lens` (add it when that part starts) |
| Fast Gated DeltaNet kernels (optional) | `flash-linear-attention`, `causal-conv1d` ❓ verify they install on Colab and are used by the model; the pure-PyTorch path works without them, only slower |
| Data | PART puzzles in `data/` (from Hugging Face `michiel/argpart`) |
| Graphs and solver | `networkx` (plus our own generator and solver in `src/`) |
| Statistics | `scipy`, `numpy`, `pandas`; `scikit-learn` for probes and as a check in the tests |
| Plots | `matplotlib` |
| Experiment tracking | CSV and JSON files in `results/` |
 
`torch` is **not** listed in `requirements.txt`: Colab ships a CUDA build, and reinstalling it can break CUDA.
 
---
 
## 4. Compute and workflow: Google Colab ✅
 
Experiments run in **Colab notebooks** (paid subscription; GPUs: L4 24 GB, A100 40/80 GB).
 
**Memory on the L4 (24 GB):** 8.4 GB for the language model (measured), about 2.5 GB for the float32 readout and 0.8 GB for the two Jacobian lenses. The rest is free for batches and patching. Caching activations for many prompts × 32 layers × 2560 dims adds up quickly, so store only the positions you need. Keep them in bfloat16, not fp16: in fp16 a single value above 65,504 becomes infinity.
 
**Speed on the L4:** Experiment 01 read 8.3 prompts per second, one at a time (374 tokens on average). The full run of Experiment 02 (9,000 prompts of 150 tokens on average and 210 free replies) takes about half an hour.
 
### Setup cell
 
Every notebook starts with the same setup cell: it connects Drive, downloads the repository from GitHub (so push first) and installs `requirements.txt`. Model weights are kept on the local Colab disk (`/content/hf_cache`), because reading them from Drive was slow and sometimes gave empty files. Results go to `results/<experiment>/<run_mode>/` and are copied to `MyDrive/argmech_results/`.
 
### Conventions for notebooks
- Notebooks live in `notebooks/` and are **numbered**, one per experiment: `01_logit_lens.ipynb`, `02_depth_sweep.ipynb`, …
- **Reusable code goes in `src/`** (generator, solver, prompt templates, hooks, probes), not copy-pasted between notebooks.
- All settings are in one `CONFIG` cell and are saved with the results, together with package versions, the code commit and the model commit (`run_info.json`).
- Pilot and full runs have separate folders, so one never overwrites the other.
- **Restart and run all** before trusting a result (no hidden state from out-of-order cells).
- Clear large outputs before committing notebooks.
 
---
 
## 5. Inference settings ✅
 
| Setting | Value | Why |
|---|---|---|
| Precision of the model | `bfloat16` | Native dtype; fits on L4. |
| Precision of every lens reading | `float32` | In bfloat16, logits near 20 move in steps of 0.125, about as large as the effects we study. |
| Mode | `model.eval()`, `torch.no_grad()` for analysis | Deterministic forward passes. |
| Decoding (evaluation) | Greedy (`do_sample=False`) | Reproducible answers. |
| **No-CoT condition** | `enable_thinking=False` | Interpretability is done on the direct-answer forward pass. |
| **CoT condition** | `enable_thinking=True` | Compare accuracy with and without thinking. |
| Answer readout | Logit difference `logit("yes") − logit("no")` at the answer position | Standard metric for patching (more stable than probabilities). ✅ Token ids: `" yes"` = 9542, `" no"` = 874. |
| Score of a layer | AUC, or share of matched pairs that move the right way | The sign or size of the gap is misleading: layers shift the gap of all puzzles together. |
| Batches | Prompts of equal length only | No padding, so a prompt gives the same result alone and in a batch. |
| Free replies | Stop at `<\|im_end\|>`, set by hand | The model has no generation config; its default stop token is another one. |
| Seeds | Fixed and recorded; ≥ 3 seeds for reported numbers | Reproducibility. |
 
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
| 2026-12-22 | Judge layers by AUC, not by the sign of the gap | At L24 the gap is positive for all 408 puzzles, so sign-based "emergence" and "lost answer" measures were artefacts |
| 2026-12-22 | Read all lenses in float32 | 16 of 408 puzzles had an exact tie after rounding and were counted as "yes" |
| 2026-12-22 | Use ready-made J and J++ lenses next to the plain lens | No training, and not fitted to the model's answers on our puzzles |
| 2026-12-22 | Test logic only on matched prompts that differ in one name, with a placebo | Sentence order alone moves the answer more than the logic does |
| 2026-12-22 | Pin `transformers` 5.27.1 and `nnsight` 0.8.4 | Repeatable runs; the main branch changes daily |
| 2026-12-22 | Three steps in a row prove multi-step reasoning, two do not | The pilot of Experiment 02 showed a push toward "yes" at every later step, right or wrong |
| 2026-12-22 | Also test how much the story itself still counts | Stories lean both ways, so a real reaction to an accusation can cancel out in the average |
| 2026-12-22 | Let somebody also say something harmless about the main witness | An accusation repeats his name as well; without this control the two cannot be told apart |
| 2026-12-22 | A full run never reuses the pilot's families | The pilot suggests what to test, so it cannot be part of the test |
| 2026-12-23 | Compare accusation and harmless remark at every layer, as shares of the story's lean | Readings grow from layer to layer, so raw numbers cannot be compared |
| 2026-12-23 | Keep 100 families for the full run | In simulations with the pilot's numbers they find a gap half as large in 87% of the runs |
| 2026-12-23 | Compare accusation and harmless remark separately for sentences before and after the main witness's own | In the full run they differ clearly after the testimony and not before it; the average hides this |
| 2026-12-23 | A step seen by a lens counts only if the earlier steps are right at the same layer | A one-way push that turns around between layers gets every step right somewhere |
| 2026-12-23 | The witness maps must get hops 2, 3 and 4 right at the same layer, not only 2 and 3 | An echo that turns around once along the chain gets two neighbouring hops right |
| 2026-12-23 | Pin the exact version of the model and of the lenses in both notebooks | Later runs must use the same weights as the full run of Experiment 02 |
 
## 8. Open items
 
- [x] Pilot of Experiment 02 (22 Dec 2026), repeated with the harmless remark (23 Dec 2026).
- [x] Full run of Experiment 02 (23 Dec 2026).
- [x] Model and lens version pinned in both notebooks (23 Dec 2026).
- [ ] Experiment 03: patching on new stories, which also repeats the before/after test of Experiment 02.
- [ ] Check whether `flash-linear-attention` / `causal-conv1d` install on Colab. Without them the model runs correctly but slower.
- [ ] Decide with supervisor on the `Qwen/Qwen3-4B` control model. J and J++ lenses exist for it too.
