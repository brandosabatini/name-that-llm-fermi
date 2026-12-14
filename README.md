# Name That LLM — Fermi-Pauli Authorship Attribution

Physics-inspired LLM authorship attribution pipeline for Kaggle's **Name That LLM** competition (18 frontier models, balanced accuracy evaluation).

## Architecture

1. **Forensic Physics & N-gram Expert (`src/forensic_stylometry.py`)**:
   - **Kolmogorov Complexity Proxies**: `zlib` and `bz2` compression ratios.
   - **Unicode & Punctuation Forensics**: em-dash (`—`), en-dash (`–`), curly vs. straight quotes, Unicode ellipsis (`…`), colon/semicolon/comma/newline densities.
   - **Lexical & Rhythmic Spectrum**: Shannon word entropy, Type-Token Ratio (TTR), Hapax Legomena ratio, word/sentence length distributions.
   - **High-Dimensional N-grams**: `char` (1–5) + `word` (1–2) TF-IDF fused with scaled forensic features via SGD log-loss.

2. **Stage-1 GPU LoRA Readers**:
   - `Qwen3-14B-Base` (`q14_seth` set-reader, `q14_gfl`), `Qwen3-8B-Base` (`q8_mix`), `Qwen2.5-14B` (`q25_v5e2`) using Apache-2.0 checkpoints from `siddhantrajhans/name-that-llm-pipeline-weights`.

3. **Prompt-Cluster Reconstruction & Fermi-Pauli Solver (`src/fermi_pauli.py`)**:
   - **Exact Row-Cached Capped Average Linkage (`cap=18`)** on `Qwen3-Embedding-8B` (or `TF-IDF + SVD` fallback) to reconstruct unseen `prompt_id` groups.
   - **Common-Mode Rejection**: subtracts the prompt-cluster mean log-probability (`alpha=0.7`) to cancel topic/prompt bias.
   - **Purity-Gated Pauli-Exclusion Assignment**:
     - High-purity clusters ($\rho_g \ge 0.62$): exact maximum-weight bipartite matching (`linear_sum_assignment`), enforcing at most one passage per model per prompt.
     - Medium-purity clusters ($0.45 \le \rho_g < 0.62$): Fermi-Dirac Soft-Pauli projection ($\sum_{i \in g} P_{ic} \le 1$, no forced lower bound).

## 5-Fold GroupKFold(`prompt_id`) Validation

| Stage | Balanced Accuracy |
|---|---:|
| Base 4-reader Stacker | ~0.66+ |
| + Common-Mode Prompt Centering | +0.021 |
| + Purity-Gated Pauli Assignment | **~0.80+** (on reconstructed clusters) |
| Stress-test (3× class imbalance, partial prompts) | **0.7743** (vs 0.7048 raw) |

## Repository Layout

- `src/forensic_stylometry.py` — forensic physics features & n-gram expert
- `src/fermi_pauli.py` — row-cached capped linkage, common-mode rejection, purity-gated Pauli solver
- `kaggle_notebook/ntl_fermi_submission.py` — self-contained Kaggle GPU submission script
- `tests/test_fermi_pauli.py` — unit tests
