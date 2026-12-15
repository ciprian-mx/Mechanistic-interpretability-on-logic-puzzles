# AGENTS.md: Project Context for AI Assistants
 
> Read this file first. It contains everything you need to help develop this project and its papers.
> Keep it up to date: when a decision is made or a result comes in, update the relevant section.
 
---
 
## 1. Who and what
 
- **Author:** Ciprian Mitoceanu, 2nd-year BSc Computer Science (Informatică), University of Bucharest (UNIBUC). First research project. Interested in AI/ML; aiming for a master's at a top university.
- **Supervisor (PART practică):** Sergiu Nisioi (UNIBUC, NLP).
- **Project in one sentence:** Use small open LLMs (≤ 8B parameters) to solve argumentation puzzles about witness testimony, and use **mechanistic interpretability** to find out *how* the model reasons. In particular, does it internally compute the algorithm that solves the puzzle?
 
The project produces **two papers**:
 
| | Paper A: PART system paper | Paper B: Interpretability paper |
|---|---|---|
| Venue | ArgMining 2027 workshop (EACL 2027) | Student Research Presentations Session |
| Deadline | **31 Dec 2026** (camera-ready 15 Jan 2027) | **28 Apr 2027** |
| Format | ≤ 4 pages, ACL style, via OpenReview | No page limit or other restrictions |
| Core content | System description: extraction + solver vs. end-to-end prompting | Mechanistic interpretability of attack-graph reasoning |
| Repo | `ArgPart` (competition system) | This repo (code name `argmech`, change if renamed) |
 
---
 
## 2. The task: PART (Parameterized Argumentative Reasoning Task)
 
Source: https://argpart.github.io/ · Data: Hugging Face `michiel/argpart`
 
- Each puzzle is a natural-language case text about **witness testimony**, generated from a hidden **attack graph**.
- **Attack graph:** directed graph; node = witness statement; edge A → B = testimony A attacks B (makes it unbelievable).
- **Rule given in each prompt:** a witness is believed *unless there is believable testimony that they are lying* (or another attack word, e.g. "not reliable").
- Graphs are **chains or star-shaped trees, no cycles**, so each puzzle has exactly one answer (this corresponds to grounded semantics in Dung-style abstract argumentation).
- **Task 1 (binary):** can a specific statement be believed? `yes` / `no`. Metric: macro-F1.
- **Task 2 (multi-label):** list of all believable witnesses. Metric: strict (exact-match) accuracy.
- **Data:** 3,000 training items; 3 test sets × 1,000 items of increasing difficulty (set 2 is the likely ranking basis; set 3 differs a lot from training: graph size and shape, testimony order, irrelevant testimonies, attack types, names, prompt configurations).
- **Rules:** open-weight models only, **≤ 8B total parameters** (MoE counts total; ensembles count the sum). Larger open models are allowed in intermediate steps (e.g. distillation). **No closed commercial APIs at any stage**, including data generation. **No tuning on test data.** Max 3 runs per subtask.
- Max graph depth is **not stated** on the task page. The author believes it can reach several hundred levels. **Verify in the dataset before relying on it.**
 
### The algorithm (ground truth)
 
For acyclic graphs: an argument is **IN** (believed) iff **all** its attackers are **OUT**; an unattacked argument is IN. On a linear chain this reduces to parity: the status of the main argument depends on whether the chain length is even or odd. A solver is a DFS/recursion from leaves upward.
 
---
 
## 3. Research questions
 
1. **Prompting:** Is Chain-of-Thought prompting effective here, and which prompt style works best?
2. **Minimal model size:** How small can a model be and still correctly process *one sentence* (i.e. extract "does X attack Y?")?
3. **Mechanisms:** How does the model reason? Apply mechanistic interpretability.
4. **Generalization and grokking:** If trained on small attack graphs, does the model generalize to large ones? Does grokking occur?
 
**Paper A** covers RQ1 and RQ2 (plus the extraction + symbolic-solver pipeline).
**Paper B** covers RQ3 and RQ4.
 
### Main hypothesis (Paper B)
 
> A pretrained ≤ 8B LLM solving the puzzle end-to-end computes the IN/OUT status of each argument **layer by layer**: an argument's status becomes linearly decodable at a layer that grows with its depth in the graph. Accuracy without CoT collapses once graph depth exceeds what the model's fixed number of layers can serially compute.
 
**What would falsify it:** statuses not decodable at all, or decodable at the same layer regardless of depth, or the model relying on a shortcut (e.g. counting attack words, or a bias toward accepting the first argument) rather than following the graph.
 
### Known behaviour to test (from Steging et al., 2025)
 
- Models do worse on longer linear graphs.
- Most models fail on linear chains with an **even** number of arguments (where the answer is "no"). The authors suspect a bias toward accepting the first/main argument. *Test this mechanistically.*
- Non-linear (tree) graphs are harder than chains.
 
---
 
## 4. Methods plan (Paper B)
 
Order: from simple and observational to causal. **Every observational result must be confirmed by an intervention.**
 
1. **Behavioural baseline:** accuracy vs. graph depth, shape, parity, with and without CoT.
2. **Logit lens / tuned lens:** at which layer does the final answer emerge?
3. **Linear probing:** per argument, per layer, is IN/OUT decodable? Plot decodability layer vs. argument depth. Controls: random-weights model and shuffled labels.
4. **Activation patching:** clean/corrupted prompt pairs that differ by **one attack**. Find which layers, positions and heads carry the change. Then path patching for the circuit.
5. **Optional, if time allows:** causal abstraction / DAS (distributed alignment search) to test formally whether the model implements the algorithm; activation steering on the "believed" direction.
6. **RQ4 (grokking):** train a **small transformer from scratch** on symbolic attack graphs (grokking is unlikely when fine-tuning a pretrained model on 3,000 examples). Train on shallow graphs, test on deeper ones. Track train vs. test accuracy over long training with weight decay. If it groks, analyse the learned weights.
 
### Practical choices
 
> Full technical details: see **`ARCHITECTURE.md`**. Dependencies: **`requirements.txt`**.
 
- **Model:** `Qwen/Qwen3.5-4B` (same as the ArgPart system). It is a **hybrid** model: 24 Gated DeltaNet (linear attention) layers and 8 full-attention layers. Head-level attention analysis applies only to the 8 full-attention layers; residual-stream probing, logit lens and layer-level patching work everywhere.
- **Interpretability library:** `nnsight` for Qwen3.5 (TransformerLens does not support this architecture); `transformer_lens` only for the small from-scratch model (RQ4).
- **Prompts:** use **templated prompts** so each argument sits at a predictable token position (needed for probing and patching). We generate our own graphs; we are not limited to the competition data for analysis.
- **Compute:** experiments run in **Google Colab notebooks** (paid; L4, A100). Notebooks are numbered in `notebooks/`; reusable code lives in `src/`.
 
---
 
## 5. Novelty and positioning
 
- The PART benchmark paper (Steging, Renooij & Verheij) evaluated only commercial models (GPT-4o, o1-preview, etc.) on outputs. Its conclusion explicitly says the reasoning patterns behind outputs were not investigated and calls this an "important next step." **This project does that next step.**
- No mechanistic-interpretability work on natural-language argument-attack graphs in pretrained LLMs was found (as of Dec 2026).
- **What differs from closest work:** pretrained LLM (not trained from scratch), natural-language input, and an *alternating* rule (IN iff all attackers OUT), not plain reachability.
- Weak spots: RQ1 (prompting) has low novelty by itself (useful as a baseline). An agent-plus-solver pipeline is engineering, not research.
 
---
 
## 6. Key references
 
Use Zotero + Better BibTeX; the auto-exported `references.bib` is the single source of truth for citations.
 
**Task and motivation**
- Steging, Renooij, Verheij. *Parameterized Argumentation-based Reasoning Tasks for Benchmarking Generative Language Models.* arXiv:2505.01539
- Stechly et al. *Chain of Thoughtlessness? An Analysis of CoT in Planning.* (CoT gains as narrow pattern matching)
 
**Mechanistic interpretability: methods**
- Heimersheim & Nanda. Practical guide to activation patching (noising vs. denoising).
- Wang et al. *Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 Small.* ICLR 2023
- Conmy et al. *Towards Automated Circuit Discovery for Mechanistic Interpretability (ACDC).* NeurIPS 2023
- Syed et al. *Attribution Patching Outperforms Automated Circuit Discovery.*
- Bhaskar et al. *Finding Transformer Circuits With Edge Pruning.* NeurIPS 2024
- Meng et al. Causal tracing for factual recall (ROME).
 
**Closest related work (positioning)**
- Hong et al. *A Implies B: Circuit Analysis in LLMs for Propositional Logical Reasoning.* (Must read: logical reasoning circuits in a pretrained LLM.)
- Brinkmann et al. *A Mechanistic Analysis of a Transformer Trained on a Symbolic Multi-Step Reasoning Task.* arXiv:2402.11917 (backward chaining on trees, trained from scratch)
- Saparov et al. *Transformers Struggle to Learn to Search.* arXiv:2412.04703
- Wang et al. *Grokked Transformers are Implicit Reasoners.* arXiv:2405.15071
- *Transformers Provably Learn Algorithmic Solutions for Graph Connectivity, But Only with the Right Data.* arXiv:2510.19753
- *Can LLMs Judge Debates? Evaluating Non-Linear Reasoning via Argumentation Theory Semantics.* arXiv:2509.15739 (LLMs on argumentation semantics, evaluation only)
 
**Grokking and algorithmic reasoning**
- Power et al. *Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets.* arXiv:2201.02177
- Nanda et al. *Progress measures for grokking via mechanistic interpretability.* ICLR 2023
- Liu et al. *Omnigrok: Grokking Beyond Algorithmic Data.* ICLR 2023
- Veličković et al. *The CLRS Algorithmic Reasoning Benchmark.* ICML 2022
- Pan et al. *Can Transformers Reason Logically? A Study in SAT Solving.* ICML 2025 (softmax precision limits at scale)
 
**Lacuna overviews (maps of the field, do not cite as sources)**
- Activation Patching for Mechanistic Interpretability: https://lacuna.tiptreesystems.com/direction/activation-patching-for-mechanistic-interpretability-15265
- Scaling Mechanistic Interpretability to LLMs: https://lacuna.tiptreesystems.com/direction/scaling-mechanistic-interpretability-to-large-language-models-15384
- Size Invariance in Neural Algorithmic Reasoning: https://lacuna.tiptreesystems.com/direction/size-invariance-in-neural-algorithmic-reasoning-19253
 
---
 
## 7. Repository conventions
 
```
argmech/
├── AGENTS.md          # this file
├── ARCHITECTURE.md    # model, stack, Colab setup, decision log
├── requirements.txt   # dependencies (torch comes preinstalled on Colab)
├── README.md          # question, hypothesis, how to reproduce
├── data/              # graph generators + small samples (no large files in git)
├── src/               # reusable code: generator, solver, prompts, hooks, probes
├── notebooks/         # one Colab notebook per experiment: 01_baseline_prompting.ipynb, 02_logit_lens.ipynb, ...
├── results/           # tables/figures produced by experiments (large files gitignored)
├── notes/             # literature notes, research log, supervisor meeting notes
└── paper/             # LaTeX (ACL template) + references.bib
```
 
- Experiments are **numbered notebooks**; every figure and table in a paper must map to the notebook and commit that produced it. Restart-and-run-all before trusting a result.
- Fix and record **random seeds**; run multiple seeds for every reported number.
- Log every run (config, model, commit hash, metrics) to Weights & Biases or a CSV in `results/`.
- Report **confidence intervals** (bootstrap is fine) and include failure analysis, not just successes.
- Python, readable over clever. Small commits with clear messages.
 
---
 
## 8. Timeline
 
**Paper A (PART system paper)**
- 15–20 Dec: final tables and figures
- 20–27 Dec: writing
- 27–29 Dec: supervisor feedback
- **31 Dec:** submit (OpenReview) · 15 Jan: camera-ready · 9–14 Mar: workshop at EACL 2027
 
**Paper B (interpretability)**
- January: hypothesis, literature, experimental plan (agreed with supervisor)
- February: pilot (end-to-end on a small model and a few dozen graphs)
- March: full experiments
- 1–10 April: analysis
- 10–25 April: writing + feedback
- **28 April:** submit
 
---
 
## 9. Current status
 
*(Update this section as the project moves.)*
 
- [ ] PART competition results (announced 15 Dec 2026): _fill in_
- [x] Model chosen: `Qwen/Qwen3.5-4B` (see `ARCHITECTURE.md`); control model `Qwen/Qwen3-4B` proposed, to confirm
- [ ] Supervisor agreed on split into two papers: _TBD_
- [ ] Own graph generator written and validated against the solver: _TBD_
 
### Open questions for the supervisor
- Split into two papers, or one combined paper?
- Is a standard-transformer control model (`Qwen/Qwen3-4B`) worth adding next to the hybrid Qwen3.5-4B?
- Is training a small transformer from scratch acceptable for the grokking part?
- Can we use our own generated graphs (clean/corrupted pairs) for the analysis?
- Is there faculty compute available beyond Colab and Kaggle?
 
---
 
## 10. How to help (instructions for AI agents)
 
- **This is the author's first research project.** Explain the reasoning behind suggestions briefly; point out methodological pitfalls (missing baselines, correlation vs. causation, data leakage, tuning on test data).
- **Never invent citations, numbers or results.** If a reference is needed, say so and suggest how to find it; verify papers before adding them to `references.bib`.
- **Respect the PART rules** in section 2 for anything touching Paper A (≤ 8B open weights, no closed APIs, no tuning on test).
- Prefer the **simplest experiment that answers the question**; propose the pilot before the full run.
- When writing paper text: ACL style, clear and concise, with a Limitations section. Claims must match the evidence in `results/`.
- Ask before large refactors or anything that changes experimental results already reported.
- Communication: the author is fluent in Romanian and English; code, comments and papers are in **English**.
 
---
 
## Glossary
 
- **Attack graph / argumentation framework:** arguments as nodes, attacks as directed edges (Dung, 1995).
- **Grounded semantics:** the unique, most skeptical set of accepted arguments; for acyclic graphs, computed bottom-up (IN iff all attackers OUT).
- **Linear probe:** a linear classifier trained on hidden activations to test whether information is decodable at a layer.
- **Logit lens:** projecting intermediate hidden states to the vocabulary to see the model's "current guess."
- **Activation patching:** copying an activation from one run (clean) into another (corrupted) to test its causal role. Denoising tests sufficiency; noising tests necessity.
- **Path patching:** patching only the connection between two components, to trace circuits.
- **DAS (distributed alignment search):** finds subspaces aligned with variables of a hypothesized algorithm and tests them with interchange interventions.
- **Grokking:** sudden generalization long after the training set has been fit, typically in small models trained from scratch on algorithmic data.
 