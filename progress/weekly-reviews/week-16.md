# Week 16 Reflection Report — LLM Foundations, Attention Mechanics & Autoregressive Inference

## 1. Weekly Overview & Objectives

* **Focus Area:** Subword Tokenization & Byte-Pair Encoding (`ToyBPETokenizer`), Dense Token Embeddings & Cosine Similarity Search (`BagOfTokenEmbedder`, `cosine_similarity_matrix`), Context Window Token Accounting & Priority-Based Budgeting (`ContextSection`, `fit_context_window`), Causal Transformer Architecture (`MiniTransformerLM`, `CausalSelfAttentionBlock`, `FeedForwardBlock`), Scaled Dot-Product & Multi-Head Attention Inspection (`MultiHeadAttentionInspector`), and Autoregressive Inference with KV Caching & Sampling Controls (`LayerKVCache`, `forward_with_kv_cache`, `generate_tokens`)

* **Total Time Spent:** 12.0 hours

* **Status:** Complete

### Key Deliverables Completed

* [x] **Day 106 — Subword Tokenization & Byte-Pair Encoding:** Implemented `ToyBPETokenizer` from scratch to learn `84` adjacent symbol merges into a `110`-token vocabulary with `</w>` word-boundary markers and `<unk>` fallback handling, paired with `estimate_token_metrics` to audit character count, word count, token count, `chars_per_token`, and `tokens_per_word` across domain prompts (`3.33` chars/token) and unseen identifiers (`1.18` chars/token)

* [x] **Day 107 — Dense Token Embeddings & Cosine Similarity Search:** Built `BagOfTokenEmbedder` around `nn.Embedding(..., padding_idx=0)` with explicit boolean padding masks (`(token_ids != self.padding_idx)`) and clamped denominators (`counts.clamp(min=1.0)`), paired with vectorized L2-normalized `cosine_similarity_matrix` and `rank_top_matches` retrieving top catalog matches for `'wireless charger'` (`[('laptop charger', 0.9982), ('wireless headphones', 0.9943), ('running sneakers', 0.1401)]`)

* [x] **Day 108 — Context Window Token Accounting & Priority-Based Budgeting:** Formalized total context accounting ($\text{Tokens}_{\text{system}} + \text{Tokens}_{\text{context/history}} + \text{Tokens}_{\text{user}} + \text{Tokens}_{\text{max\_output}}$) and built `ContextSection` and `fit_context_window` to reserve output headroom upfront (`max_context_tokens=90`, `max_output_tokens=20`, `input_budget=70`), packing `87` raw tokens across `7` sections by descending priority (`6` kept, `1` trimmed, `1` dropped) while preserving original section ordering

* [x] **Day 109 — Causal Transformer Architecture & Pre-Norm Blocks:** Constructed `CausalSelfAttentionBlock`, `FeedForwardBlock`, `TransformerBlock`, and `MiniTransformerLM` (`vocab_size=256`, `max_seq_len=64`, `d_model=64`, `num_heads=4`, `num_layers=2`, `136,448` trainable parameters) with Pre-LayerNorm (`nn.LayerNorm(d_model)`), upper-triangular causal masks (`diagonal=1`), and residual skip connections

* [x] **Day 110 — Scaled Dot-Product & Multi-Head Attention Inspection:** Implemented `scaled_dot_product_attention` with $1/\sqrt{d_k}$ variance scaling and pre-softmax `-inf` masking alongside `MultiHeadAttentionInspector` (`d_model=32`, `num_heads=4`, `head_dim=8`), exposing `(1, 4, 6, 6)` attention weight tensors and verifying unit row sums (`[1.0, 1.0, 1.0, 1.0, 1.0, 1.0]`) and zero future leakage (`0.000000`)

* [x] **Day 111 — Autoregressive Inference, Sampling Controls & KV Caching:** Built `LayerKVCache`, `forward_with_kv_cache`, `apply_top_k`, `apply_top_p`, `sample_next_token`, and `generate_tokens` on top of `MiniTransformerLM`, verifying numerical parity (`5.96e-07` max logit difference) between KV-cached one-step decoding and full uncached forward evaluation across greedy (`temperature=0.0`) and nucleus + top-k (`temperature=0.8, top_k=20, top_p=0.9`) generation

## 2. Technical Mastery & Code Benchmarks

### Subword Compression, Vector Geometry & Mask-Aware Sequence Pooling

* Demonstrated why subword BPE balances vocabulary size against sequence length and out-of-vocabulary resilience, while showing how dense row lookup (`nn.Embedding`) avoids multi-gigabyte `(B, L, V)` one-hot intermediate tensors.
* Separated scale-sensitive dot products from scale-invariant L2-normalized cosine similarity, and enforced explicit padding masks in `BagOfTokenEmbedder.forward` so variable-length sequences avoid both count dilution (`sum / 4` vs. `sum / 2`) and non-zero padding contamination.

### Deterministic Context Budgeting & Quadratic Attention Scaling

* Connected quadratic self-attention ($O(T^2)$) and linear KV-cache memory growth directly to prompt engineering and RAG system design, establishing a four-tier eviction hierarchy that protects system rules and active user queries above ranked RAG chunks and older chat turns.
* Guaranteed completion headroom by subtracting `max_output_tokens` from `max_context_tokens` before packing prompt sections, preventing cut-off completions and context-overflow errors.

### Causal Attention Invariants & KV-Cached Autoregressive Serving

* Verified pre-softmax `-inf` masking invariants (`0.000000` upper-triangle leakage and `1.0` row sums) and $1/\sqrt{d_k}$ score variance stabilization ($\text{Var}(q \cdot k) = d_k$) across multi-head subspaces.
* Distinguished compute-bound parallel prefill (`step_len = T_prompt`) from memory-bandwidth-bound autoregressive decode (`step_len = 1`), proving that layer-wise `LayerKVCache` reproduces uncached next-token logits within `5.96e-07` while eliminating redundant $O(T)$ past-token $W_K, W_V$, attention, and FFN recomputations.

## 3. Implementation Synthesis: End-to-End Causal LLM Pipeline (Days 106–111)

* **Problem Domain:** Building the foundational mechanics of modern Large Language Models from raw text strings to autoregressive token generation—covering subword tokenization, embedding lookup and semantic similarity, context window budgeting, Pre-Norm causal Transformer blocks, multi-head attention inspection, and KV-cached sampling inference.

* **Vectorized Pipeline:**

  1. **Tokenization & Embeddings (`day-106-tokens.ipynb` & `day-107-embeddings.ipynb`):** Trained `ToyBPETokenizer` (`84` merges, `110` tokens) to map strings to token IDs, then embedded and mean-pooled sequences via `BagOfTokenEmbedder` (`(1, 4) -> (1, 16)`) for L2-normalized top-k cosine similarity retrieval (`0.9982` top match score).
  2. **Context Window Budgeting (`day-108-context-windows.ipynb`):** Constrained an `87`-token multi-section prompt into a `90`-token window with `20` reserved output tokens (`input_budget = 70`) via `fit_context_window`, retaining high-priority system/user/RAG sections intact while trimming/dropping stale history.
  3. **Transformer & Attention Mechanics (`day-109-transformers.ipynb` & `day-110-attention.ipynb`):** Assembled `MiniTransformerLM` (`136,448` trainable parameters) with `CausalSelfAttentionBlock`, `FeedForwardBlock`, and `LayerNorm`, and inspected `(1, 4, 6, 6)` causal attention matrices in `MultiHeadAttentionInspector` (`0.000000` future leak).
  4. **Autoregressive Decoding & KV Cache (`day-111-inference.ipynb`):** Executed two-phase `forward_with_kv_cache` and `generate_tokens` over `MiniTransformerLM` (`5.96e-07` KV-vs-full logit parity), comparing deterministic greedy sequences against temperature + top-k + top-p nucleus sampling.

## 4. Key Takeaways & Adjustments for Week 17

* **Focus Area:** Phase 03 Continuation — Prompt Engineering, Structured Outputs & Retrieval-Augmented Generation (RAG) Pipelines
* **Objectives:** Combine Week 16's tokenization, embedding similarity, context budgeting, and decoding controls (low-temperature deterministic sampling) into structured prompt templates, schema-validated outputs, and end-to-end document chunking and retrieval pipelines.
* **Next Steps:** Complete Day 112 reflection and begin Week 17 by applying `fit_context_window` and cosine similarity ranking to multi-document chunking and grounded RAG prompt assembly.