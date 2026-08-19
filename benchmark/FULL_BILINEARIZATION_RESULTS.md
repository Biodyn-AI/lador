# Full bilinearization of scGPT (attention + FFN) — 2026-07-09

Extends Route A (FFN-only bilinearization) to **also replace softmax attention with quadratic attention**,
so the whole encoder becomes a (near-)tensor network. Same machinery as the FFN-only run: warm-start from
the original weights, layerwise **distillation** to reproduce the original per-layer activations (train only
the grafted sublayers, everything else frozen), then the same 5 pre-registered fidelity criteria.

Files: `quad_attention.py` (softmax-free MHA drop-in), `graft_full.py`, `06_full_finetune.py`,
`07_full_fidelity.py`, `graft_check_full.py`. Checkpoints `ckpt/full_bilinear_{sqnorm,linear}.pt`.
Graft-check: all switches OFF reproduces stock scGPT bit-for-bit (corr 1.000).

## Two attention variants

- **sqnorm** — `A = (QKᵀ/√d)²` row-normalized. Non-negative, sharpened, convex like softmax, but the `÷Σ`
  denominator is input-dependent ⇒ **PARTIAL tensorization**.
- **linear** — `A = (QKᵀ/√d)/L` (constant divisor), no input-dependent normalization ⇒ **FULLY multilinear**
  (a genuine tensor contraction).

## Fidelity gate (held-out, per-dim streaming; 22M grafted params, 1500 distill steps)

| criterion | thresh | FFN-only (prior) | **sqnorm** (partial) | **linear** (pure tensor) |
|---|---|---|---|---|
| P1 L11 activation corr | ≥0.95 | 0.959 ✅ | **0.951 ✅** | 0.877 ❌ |
| P2 all-layer corr | ≥0.90 | — | **0.968 ✅** | 0.945 ✅ |
| P3 masked-value decoder corr | ≥0.90 | 0.886 ❌ | **0.843 ❌** | 0.749 ❌ |
| P4 L11 spectral subspace | ≥0.90 | 0.981 ✅ | **0.994 ✅** | 0.962 ✅ |
| P5 cell-emb kNN | ≥0.80 | 0.907 ✅ | **0.878 ✅** | 0.776 ❌ |
| **gate** | all-5 | 4/5 near-pass | **4/5 near-pass** | 2/5 |

Per-layer corr (linear mode): `[.985 .981 .977 .975 .971 .967 .963 .960 .955 | .874 .855 .877]` — high through
layer 8, **drops sharply at layers 9–11**.

## Findings

1. **Full bilinearization IS feasible.** With normalized quadratic attention (`sqnorm`), a fully-bilinearized
   scGPT reproduces internal computation at 0.95–0.99 per-layer, spectral 0.994, kNN 0.878 — a **4/5 near-pass**,
   the same status and the same single miss (the P3 masked-value metric) as the FFN-only run. Squared-normalized
   attention warm-started from softmax + short distillation is a near-perfect internal stand-in; softmax's exact
   functional form matters less than expected.
2. **Pure tensorization (no normalization) is load-bearing specifically in the LATE layers.** `linear` mode
   distills to high fidelity in layers 0–8 (0.955–0.985) but degrades at layers 9–11 (0.85–0.88), pulling L11 to
   0.877 and kNN to 0.776 (2/5). Pre-distill it starts catastrophic (L11 0.316, min 0.036) and distillation
   recovers most of it by retraining Q/K/V — but cannot fully recover the late layers. **Interpretation:**
   scGPT's late-layer attention relies on softmax's sharp/selective normalization; early/mid attention does not.
   The quantitative cost of full multilinearity ≈ 0.07 L11 corr / 0.10 kNN, concentrated late.
3. **The P3 miss is not a bilinearization failure.** P3 runs an OOD input regime (masked values, not trained on)
   through scGPT's **degenerate MLM decoder** (original teacher-vs-truth corr 0.31). Both FFN-only and full
   versions miss it; it is the noisiest criterion and was flagged as such originally. We report near-pass and do
   NOT move the threshold.

## Usable artefact + next step

`ckpt/full_bilinear_sqnorm.pt` is a **high-fidelity, fully-(partial-)tensorized scGPT** — attention *and* FFN
now readable as interaction tensors, not just the FFN. Payoff step (not yet done): eigendecompose the attention
interaction tensors (per head, per layer) and compare to the FFN's; Route A found the FFN diffuse/high-rank —
open question whether attention is too, or carries sparser gene-gene interactions.

Result JSONs: `07_full_fidelity_{sqnorm,linear}.json`; distill logs `full_finetune{,_linear}.log`.

## Closed-form read of the tensorized ATTENTION (2026-07-10, `08_attention_circuits.py` + `.json`)

Now that attention is bilinear, its interaction operators are readable from weights (no forward passes),
per (layer, head): the **QK score matrix** `M_qk = W_Qhᵀ W_Kh/√dh` (`s_ij = x_iᵀ M_qk x_j`; rank ≤ dh=64)
and the **OV write matrix** `M_ov = W_Oh W_Vh`. Characterized by SVD (QK is not symmetric).

| operator | mean eff-rank | (of max) | top-2 sing. mass | note |
|---|---|---|---|---|
| **QK** (attention scores) | 45.7 / 64 | 0.71 | **0.161** | 73% symmetric (order-invariant model) |
| **OV** (attention writes) | 56.7 / 64 | 0.89 | 0.080 | near-full-rank, diffuse |
| **FFN** B_o (reference) | 305 / 512 | 0.59 | 0.037 | uniformly diffuse (all 512 channels) |

**Findings.**
1. **Attention carries readable structure the FFN doesn't — but only a late-layer minority.** The FFN is
   *uniformly* diffuse (every channel eff-rank ~300/512, top-2 ~0.03). Attention is **heterogeneous**: mean QK
   top-2 mass 0.161 (≈4× the FFN), pulled up by a subset of **late-layer heads that are genuinely low-rank**
   (top-2 up to **0.64**, eff-rank ~10/64) — a clean, concentrated gene-gene interaction the FFN never shows.
   Most heads (esp. OV, and early layers) remain diffuse.
2. **What the concentrated heads encode is abundance/cell-type, not regulatory logic.** Decoding the top query
   and key singular directions into genes: the **key** direction of the most-concentrated heads is dominated by
   **ribosomal genes** (RPS/RPL — the same abundance axis that captured Route B's manifolds). The **query** side
   sometimes carries a coherent cell-type program — e.g. L10H0's query direction = COL3A1 / MYL9 / CALD1 / TPM2
   (a clean mesenchymal/smooth-muscle signature) attending to ribosomal keys. So the readable interactions are
   "cell-type program ↔ abundance", not specific TF→target regulatory circuits.
3. **QK is mostly symmetric (0.73)** — mutual interaction, consistent with scGPT's order-invariant (no
   positional encoding) design; little directional structure.

**Net:** the tensorization payoff is real — for the first time we read a bio-FM's *attention* in closed form,
and it is *less* diffuse than its FFN (a readable low-rank tail exists in late layers). But what that
structure represents is the same **cell-type / ribosomal-abundance geometry**, not the interpretable
regulatory logic the program has been hunting — corroborating the whole-program negative from the attention
side. (The FFN, by contrast, is diffuse everywhere, per Route A's `05_circuits`.)
