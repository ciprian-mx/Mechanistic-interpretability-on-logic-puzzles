# Experiment 01 Plan: Logit Lens & No-CoT Behavioral Baseline on PART Attack Graphs

> **This is the original plan of 15 December 2026, kept as a record.** Two of its measures did not work: the sign-based `emergence_layer` and the raw `Depth × Layer` accuracy heatmaps, because every layer shifts the yes/no gap of all puzzles together. They were replaced by the AUC. Results: [`01_logit_lens_findings.md`](01_logit_lens_findings.md). The file list in section 4 is out of date; see the `README.md`.

> **Paper:** Paper B — Mechanistic Interpretability of Attack-Graph Reasoning (`argmech`)
> **Primary Model:** `Qwen/Qwen3.5-4B` (32 layers; 3:1 hybrid — 24 Gated DeltaNet linear-attention layers + 8 Gated Full-Attention layers at indices `3, 7, 11, 15, 19, 23, 27, 31`)
> **Optional Control Model:** `Qwen/Qwen3-4B` (standard transformer, drop-in via a single config switch)
> **Interpretability Stack:** `nnsight` + PyTorch + Hugging Face `transformers` (`main` branch / v5.2+)
> **Execution Target:** Google Colab (L4 24 GB or A100 40/80 GB), using `data/train.jsonl`

---

## 1. Research Goal & Context

Paper B investigates **how** a small open-weight LLM ($\le 8\text{B}$) solves natural-language witness-testimony argumentation puzzles (PART; Steging, Renooij & Verheij, arXiv:2505.01539), extending Paper A's behavioral/system study into the model's internal computations (RQ3 and RQ4).

### Core Hypothesis (from `AGENTS.md`)
> A pretrained $\le 8\text{B}$ LLM solving a PART puzzle end-to-end (without Chain-of-Thought) computes the `IN`/`OUT` status of arguments **layer by layer**: an argument's status emerges at a layer that grows with its depth in the attack graph. Direct-answer accuracy collapses once graph depth exceeds what the model's fixed 32 layers can serially compute.

### What Experiment 01 (Logit Lens) Tests
Logit Lens is our **first observational mechanistic experiment** (preceding linear probing and causal activation patching). Because the final layer (`L31`) output *is* the model's direct-answer prediction, Experiment 01 simultaneously establishes:

1. **No-CoT Behavioral Baseline (Final Layer `L31`):**
   - Accuracy and macro-F1 vs. graph depth (with 95% bootstrap confidence intervals).
   - **Steging et al. (2025) Parity / Bias Test:** Do chains with an **even** number of witnesses (odd attack depth $\Rightarrow$ ground truth `"no"`) fail dramatically more often than odd-witness chains (even attack depth $\Rightarrow$ `"yes"`)?
   - **Structural Sensitivity:** Chains vs. star-shaped trees, root-first ordered vs. shuffled testimony order, and clean vs. noisy (irrelevant testimonies).
2. **Layer-by-Layer Answer Emergence (Logit Lens across Embeddings + Layers `0..31`):**
   - At each layer $l$, project the answer-position residual stream $h_l$ through the model's **exact** final normalization (`Qwen3_5RMSNorm`, which uses centered `(1 + weight)` scaling) and tied unembedding head (`lm_head`):
     $$\text{logits}_l = \text{lm\_head}\big(\text{norm}(h_l)\big)$$
   - Track the primary metric from `ARCHITECTURE.md`:
     $$\Delta_l = \text{logit}_l(\text{" yes"}) - \text{logit}_l(\text{" no"})$$
     alongside an aggregated log-sum-exp variant over capitalization/whitespace variants (`" yes"`, `"Yes"`, `"yes"` vs. `" no"`, `"No"`, `"no"`), full-vocabulary entropy, answer probability mass $P(\text{yes}) + P(\text{no})$, and KL divergence to the final layer $\mathrm{KL}(p_{\text{final}} \,\|\, p_l)$.
3. **Hypothesis Check — Does Emergence Layer Scale with Graph Depth?**
   - Test whether the earliest layer at which the model commits to its answer (`emergence_layer` / `truth_emergence_layer`) correlates positively with graph depth (Spearman $\rho$ + permutation test), and visualize the 2D `Depth × Layer` accuracy and signed-margin heatmaps.
   - **Falsification signals:** If emergence occurs at the same layer regardless of depth (vertical band rather than diagonal staircase), or if the model maintains a static `"yes"` prior and never flips on `"no"` puzzles, that points away from serial depth-by-depth computation and toward a shallow heuristic or default acceptance bias.
4. **Qwen3.5-4B Hybrid Architecture Diagnostic (Unique Novelty Angle):**
   - Compare the per-layer marginal logit update $|\Delta_l - \Delta_{l-1}|$ and signed correctness gain across the **8 full-attention layers** (`3, 7, 11, 15, 19, 23, 27, 31`) vs. the **24 Gated DeltaNet linear-attention layers**. Does long-range graph aggregation jump at the full-attention layers?
5. **Failure Mode Autopsy & Full-Sequence 2D Logit Lens Case Studies:**
   - Separate layer trajectories into the four outcome quadrants (`TP`, `TN`, `FP`, `FN`) and count sign-flips across layers.
   - Render iconic 2D `Layer × Token` Logit Lens grids on showcase puzzles (short correct chain, deep even-node chain error, star tree) so internal belief shifts are immediately visible.

---

## 2. Dataset Audit (`data/` Folder Findings)

Before designing the sampling strategy, all 5 `.jsonl` files in `data/` were audited with a deterministic parser and grounded-semantics DFS solver (resolving the open question in `AGENTS.md` §2 regarding maximum graph depth):

| File | Items | Ground Truth Included? | Shapes | Ordered % | Irrelevant % | Main Depth (min / med / max) | Total Nodes (max) | Use in Exp 01? |
|---|---:|---|---|---:|---:|---|---:|---|
| `train.jsonl` | 3,000 | **Yes** (`binary`, `multi_label`) | 1,499 chain / 1,501 star | 50.1% | 51.1% | `1 / 13 / 49` (chains: `4..49`, stars: `1..40`) | 78 | **Primary dataset** |
| `sample_test.jsonl` | 20 | No (solvable) | 11 chain / 9 star | 75.0% | 55.0% | `5 / 14 / 48` | 69 | Optional smoke test only |
| `part_test_set_1_1k.jsonl` | 1,000 | No | 501 chain / 499 star | 49.5% | 50.0% | `1 / 13 / 49` | 74 | **Do not touch** (PART rule) |
| `part_test_set_2_1k.jsonl` | 1,000 | No | 253 chain / 747 star | 0.3% | 48.5% | `0 / 27 / 250` | 324 | **Do not touch** (PART rule) |
| `part_test_set_3_1k.jsonl` | 1,000 | No | 582 chain / 418 star | 0.4% | 60.5% | `0 / 53 / 299` | 366 | **Do not touch** (PART rule) |

### Key Data Insights
- **Solver verification:** Our parser + grounded-semantics DFS solver achieved **3,000 / 3,000 (100.00%)** exact match on both `binary` and `multi_label` in `train.jsonl`, with 0 parse failures and 0 cycles.
- **No test-set leakage:** Using `train.jsonl` gives us 3,000 verified puzzles with full structural diversity while strictly respecting the PART rule ("no tuning on test data").
- **Important nuance on `train.jsonl` depths:**
  - Linear chains in `train.jsonl` span depths **4 to 49** (~32–33 examples per depth; balanced 748 `yes` / 751 `no`). Even depths (4, 6, 8, ...) correspond to odd witness counts $\Rightarrow$ `"yes"`; odd depths (5, 7, 9, ...) correspond to even witness counts $\Rightarrow$ `"no"`.
  - Star trees span depths **1 to 40** and are naturally imbalanced (1,124 `no` / 377 `yes`), because a root is `OUT` if *any* attacking branch has odd length.
  - Because `train.jsonl` has no chains of depth 1–3, we include low-depth star trees (`depth 1..3`) and note this boundary explicitly in our plots and analysis.
- **Stratified sampling for Colab:** Rather than running all 3,000 prompts immediately, `sample_stratified()` draws a balanced, reproducible pilot/full subset (e.g., **pilot = 120 puzzles**, **full = 400–600 puzzles**) stratified by `(shape, depth_bin, binary_label, is_ordered)` with a fixed random seed (`seed=42`).

---

## 3. Methodological Safeguards & Pitfalls Addressed

1. **Direct-answer prompting & prefill verification (`enable_thinking=False`):**
   - `Qwen/Qwen3.5-4B` enables `<think>` mode by default. We disable it with `enable_thinking=False` in `apply_chat_template`.
   - Because PART prompts end with `End your answer with: "Answer: yes or no".`, an unprefilled model may first generate `"Answer"` rather than `"yes"`/`"no"`. We prefill the assistant turn with `"Answer:"` (no trailing space, matching BPE leading-space tokens `" yes"` / `" no"`).
   - **Mandatory sanity check cell** in the notebook inspects exact token IDs and compares unprefilled greedy generation vs. `"Answer:"`-prefilled predictions on sample items before running the full sweep.
2. **Exact centered RMSNorm (`Qwen3_5RMSNorm`):**
   - Qwen3.5 uses `(1.0 + weight)` scaling in its RMSNorm. We always invoke the model's own `norm` module rather than a custom norm approximation.
3. **Observational ≠ Causal (Explicit Framing):**
   - Raw Logit Lens can suffer from early-layer representation drift (basis mismatch before late layers). We report `KL(p_final || p_layer)` and answer probability mass `P(yes) + P(no)` alongside accuracy to show *when* raw Logit Lens becomes reliable, include a **shuffled-label chance baseline**, and frame every finding as an observational hypothesis to be tested causally in Experiments 03 (Linear Probing) and 04 (Activation Patching).
4. **Reproducibility & Artifact Traceability:**
   - Every run logs `CONFIG`, `git` commit hash, verified `layer_types`, verified `yes/no` token IDs, and summary metrics to JSON/CSV in `results/` (and Google Drive), and every figure is saved as `results/01_<name>.png`.

---

## 4. Files to Add

| File | Purpose |
|---|---|
| `notes/01_logit_lens_plan.md` | This experiment plan, dataset audit, hypotheses, and methodological checklist. |
| `src/__init__.py` | Package marker and convenience imports for reusable `argmech` modules. |
| `src/part_data.py` | PART prompt parser, grounded-semantics DFS solver (100% verified on `train.jsonl`), graph topology extractor (depth, shape, parity, order, irrelevant nodes, per-node IN/OUT), dataset loader, and stratified sampler. |
| `src/prompts.py` | Chat-template prompt formatter (`enable_thinking=False`, optional `"Answer:"` prefill) and tokenizer yes/no token-ID inspector & aggregator. |
| `src/model_utils.py` | Text-only `Qwen/Qwen3.5-4B` (and `Qwen/Qwen3-4B` control) loader with multimodal fallback, automatic `layer_types` / `norm` / `lm_head` discovery, and `nnsight` wrapper. |
| `src/logit_lens.py` | `nnsight`-based Logit Lens engine: fast answer-position sweep across all layers (`emb` + `0..31`), emergence/flip metrics, full-sequence 2D `layer × token` Logit Lens, bootstrap CIs, and Spearman depth-emergence tests. |
| `src/viz_logit_lens.py` | 8 publication-quality, easy-to-interpret visualizations (dataset & graph diagrams, behavioral baseline, layer trajectories with hybrid markers, depth×layer heatmaps, DeltaNet vs. full-attention attribution, TP/TN/FP/FN failure autopsy, structural condition comparisons, and 2D token×layer grids). |
| `notebooks/01_logit_lens.ipynb` | Restart-and-run-all Google Colab notebook orchestrating setup, sanity checks, Logit Lens sweep, all 8 visual panels, and structured findings export. |
| `tests/test_logit_lens_pipeline.py` | Local `pytest` suite verifying parser/solver (100% on all 3,000 `train.jsonl` puzzles), stratified sampling, `nnsight` Logit Lens on a mock hybrid transformer, and generation of all 8 figures end-to-end. |
| `.gitignore` (updated) | Ignores `.venv/`, `__pycache__/`, `.pytest_cache/`, `.ipynb_checkpoints/`, and heavy tensor dumps while keeping code/notebooks/small artifacts clean. |
