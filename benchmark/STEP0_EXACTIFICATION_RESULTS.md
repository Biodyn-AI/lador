# Step 0 — can the bilinearized scGPT be made *exactly* multilinear? (2026-07-10)

Prerequisite for any weights-only, forward-pass-free circuit reading. `full_bilinear_sqnorm.pt` replaced the
FFN (bilinear) and softmax attention (quadratic), but **three nonlinearities survive** and each blocks a
tensor-network reading. This measures the cost of removing each.

Scripts: `09_step0_exactify.py` (leaks 1+2), `09b_ln_gauge.py` (leak 1 diagnosis), `10_hybrid_trunk.py`
(leak 3). Artefacts: `09_step0_exactify.json`, `09b_ln_gauge.json`, `10_hybrid_trunk_raw.json`; figures
`route_b/figures/route_a_{step0,ln_gauge,hybrid_trunk_raw}.png`. All runs are read-only wrt prior artefacts;
held-out cells = the finetune's val split (SEED 20260706), 51-bin regime, teacher = untouched stock scGPT.

**Verdict up front: leaks 2 and 3 close; leak 1 (LayerNorm) does not. A data-free exactly-multilinear scGPT
is NOT attainable by relaxation — the two remaining nonlinearities are load-bearing at *opposite ends* of
the network and their relaxable windows do not overlap.**

> ### ⚠️ SUPERSEDED IN PART — read `GAUGE_AND_LNFREE_RESULTS.md` (2026-07-12) before citing this file
>
> The leak-1 verdict below is **correct in direction but wrong in mechanism, and overstated in magnitude**:
>
> 1. **The C1/C2 floor (L11 ≈ 0, "the model breaks completely") is a numerical artefact.** The bilinear FFN is
>    degree-2 (`|out| ~ |x|²`), so with a *frozen* inverse-scale the block becomes the map `m → c·m²`, which
>    has an unstable fixed point. Real LN divides by the token's own σ(x) — the feedback that stabilizes it.
>    The "l2-optimal" constant used below sits just **above** that threshold, so activations diverge
>    doubly-exponentially (max|act| at L11: 2.33e4 vs the teacher's 15.9). **σ is a stabilizer, not a wall.**
> 2. **Recalibrating that one constant by 4 % (`inv_s = 0.96/σ̄`), with no retraining, lifts L11 from −0.002 to
>    +0.679.** The real cost of freezing σ is a drop to ~0.68, not to 0. It is still **0/5**, so the *conclusion*
>    below stands — freezing σ alone is not viable — but not for the reason given.
> 3. **σ can be removed outright.** An affine-LN (σ-free) student, distilled for 1200 steps, **gates at 4/5** —
>    the same score, failing the same criterion (mvc), as the σ-carrying bilinear student, and a matched control
>    prices the removal at **≤0.013 per criterion**. The "multilinear window is empty" synthesis below applies
>    only to *relaxation without retraining*.
>
> Do not quote "LayerNorm broke the model / σ carries irreducible per-token information" from this file. The
> defensible claim is the sharper one: *in a bilinearized (degree-2) scGPT, LN is doing **stability** work, and
> the sensitivity to it is doubly-exponential — a 2 % error in the frozen gain is a ~1000× error in the output.*
>
> ### And the follow-up settles what the wall actually is — see `MULTILINEAR_RESULTS.md` (2026-07-12)
>
> The window is **not** empty: an exactly multilinear scGPT (linear attention + affine LN + bilinear FFN) was
> built, trains stably, and **gates 2/5** (L11 0.912, all-layer 0.946, spectral 0.989). But it does not clear
> the 4/5 bar, and a matched control shows why: with linear attention, keeping σ *also* gives 2/5. **The
> load-bearing nonlinearity is attention's row-normalization (`sqnorm`'s ÷Σ), not LayerNorm.** Row
> normalization makes attention a convex combination (bounded); strip it and the attention branch becomes
> degree-3, forcing training to attenuate attention to ~8.5 % of its trained strength to stay stable — and
> that attenuation is what costs the gate. So leak 1 (LN) closes with retraining; **leak 3 (the attention
> denominator) is the one that does not.** The usable object is the hybrid: an exactly-multilinear trunk
> (layers 0–8/9) with a 2–3 layer rational head.

## Leak 2 — the value encoder: CLOSED, exactly, at zero cost

`ContinuousValueEncoder` is `Linear(1,d) → ReLU → Linear(d,d) → LayerNorm`, but its input is a **scalar**.

- **In scGPT's real 51-bin quantile regime** (what 03/06 distillation and the 04/07 gates use) the scalar
  takes **52 distinct values** (50 bins + mask −1 + pad −2), so the value encoder *is* an exact 52-row
  lookup table. Zero approximation.
- The gene-side `encoder.enc_norm` only ever sees `Embedding(gene_id)`, so `LN(E[g])` is likewise an exact
  60,697-row table. **The whole input interface is two exact tables**; neither needs freezing.
- In the raw (log-normalized) regime used by the L11 atlas / Route B, `v(e)` is a 1-D curve in R^512:
  degree-2 fit rel-Frobenius error 0.062 (median per-dim R² 0.737), degree-3 0.041 / 0.889, degree-4
  0.020 / 0.972. So a cheap polynomial suffices there too, at a stated cost.

## Leak 1 — LayerNorm's per-token scale: DOES NOT CLOSE

Freeze `sigma(x)` at a per-site constant (the L2-optimal `E[σ²]/E[σ]`) ⇒ LN becomes affine (centering is a
linear projection, `gamma/beta` folds into the next matrix). Measured cost on **stock** scGPT (this isolates
LN — no bilinearization involved):

| model | P1 L11 corr | P2 all-layer | P4 spectral | P5 kNN | P3 mvc | gate |
|---|---|---|---|---|---|---|
| thresholds | ≥0.95 | ≥0.90 | ≥0.90 | ≥0.80 | ≥0.90 | |
| **C1 stock + constant σ** | **0.203** | 0.535 | 0.230 | 0.264 | 0.073 | **0/5** |
| **C2 full bilinear + constant σ** | **−0.002** | 0.596 | 0.060 | 0.339 | −0.005 | **0/5** |

This is a collapse, and it happens even though the **CV of σ is only 2–5 %** at every site (median 0.043;
sole outlier L0 `norm2` at 0.207). scGPT is **post-norm**: every block renormalizes the residual stream, so
24 small multiplicative scale errors compound.

**Control (`09b`, E1).** A gauge module that recomputes σ from x reproduces the model at corr **1.000000**
exactly. The machinery is right; the failure is real, not a bug.

**Why no cheap gauge exists (`09b`, E2).** Decomposing σ's variance: the median fraction lying **between
cells** is **0.087** — σ is ~91 % a *within-cell, per-gene-token* property. So a per-cell gauge (24 scalars
measured from one forward pass per cell) also fails: L11 corr **0.225**, essentially no better than the
constant. The LN scale in scGPT is **information-bearing at token level**, not a nuisance normalizer.

**The affine-LN budget (`09b`, E3), stock scGPT.** Freeze only a prefix or only a suffix of the 24 in-block LNs:

| frozen LNs | L11 corr | all-layer | spectral | kNN |
|---|---|---|---|---|
| layers [0,1) — *one layer* | 0.920 | 0.940 | 0.874 | 0.846 |
| layers [0,2) | 0.847 | 0.887 | 0.777 | 0.777 |
| layers [0,4) | 0.633 | 0.755 | 0.539 | 0.608 |
| layers [0,12) — all | 0.207 | 0.535 | 0.219 | 0.399 |
| layers [11,12) | 0.998 | 1.000 | 0.980 | 0.957 |
| **layers [10,12)** | **0.991** | **0.999** | **0.951** | **0.893** |
| layers [8,12) | 0.970 | 0.995 | 0.889 | 0.805 |
| layers [6,12) | 0.923 | 0.981 | 0.785 | 0.768 |

Freezing **layer 0's two LNs alone** already breaks P1 (0.920). Freezing the **last two layers** costs almost
nothing (all four activation criteria pass); the last four are a near-pass (spectral 0.889 vs 0.90).
**LayerNorm's σ is load-bearing EARLY.**

## Leak 3 — the sqnorm denominator: CLOSES for a deep prefix

`linear`-mode attention (`A = QKᵀ/√d / L`, constant divisor) is a genuine tensor contraction; `sqnorm`
(row-normalized) is a *rational* map. Hybrid: layers `[0,k)` run `linear`, layers `[k,12)` run `sqnorm`,
each layer's weights taken from the matching distilled checkpoint (zero-shot mix; `k=0` reproduces 07's
published sqnorm numbers 0.951/0.968/0.994/0.878, which validates the mixing).

| k (multilinear prefix depth) | 0 | 3 | 6 | 8 | 9 | 10 | 12 |
|---|---|---|---|---|---|---|---|
| L11 corr | 0.952 | 0.950 | 0.949 | 0.948 | **0.947** | 0.896 | 0.876 |
| all-layer | 0.968 | 0.966 | 0.966 | 0.965 | 0.965 | 0.949 | 0.945 |
| spectral | 0.992 | 0.992 | 0.992 | 0.992 | 0.991 | 0.981 | 0.964 |
| kNN | 0.895 | 0.891 | 0.887 | 0.892 | 0.888 | 0.827 | 0.815 |

L11 corr is **flat (0.947–0.952) for every k ≤ 9** and drops only at k = 10. The script's strict `k*=3` is
threshold noise (0.950 vs 0.948 against a 0.95 bar that the k=0 baseline itself only clears by 0.002); the
real elbow is **k = 9**. Full 5-criterion gate at k*=3 on 200 cells: **4/5** (L11 0.950, all 0.966, spectral
0.982, kNN 0.880; misses only P3 mvc 0.841 — the same degenerate-MLM-decoder criterion every Route A run
misses). **Softmax's sharp normalization is load-bearing LATE.**

## Synthesis — the multilinear window is empty

- Attention can be exactly multilinear in layers **0–9**; it needs softmax-like normalization in **10–11**.
- LayerNorm can be affine in layers **10–11**; it needs the true per-token σ in **0–9**.

The two relaxable windows are **disjoint**. There is no layer of scGPT where both nonlinearities can be
removed at once, so "fully tensorized scGPT" — in the strict, data-free sense — does not exist at usable
fidelity. (Caveat: the two budgets were measured independently, each with the other nonlinearity intact;
their conjunction was not run. Since each is already marginal at its own boundary, the conjunction cannot be
better, but the exact joint numbers are unmeasured.)

## What this leaves standing for the weights-only program

1. **The input interface is exactly algebraic** (two lookup tables) at no cost. Any circuit statement can be
   phrased in (gene, expression-bin) terms rather than opaque residual coordinates. This is a real, free win.
2. **Weights-only reading survives in a weaker form.** Treat the 24 LN scales as a **measured per-token gauge**:
   one forward pass fixes 24 positive scalars per token, after which the model is exactly polynomial in the
   token embeddings. This loses the *data-free* claim but keeps the *exact, no-ablation* claim — Route A / Q2's
   "read circuits from weights instead of 80,191 forward passes" becomes "…instead of 80,191 forward passes,
   using one."
3. **The last two layers are genuinely affine-normalizable** — and layers 9–11 are exactly where
   `08_attention_circuits.py` found the concentrated, low-rank, readable attention heads. The heads worth
   reading sit in the sub-network where LN *can* be frozen (but where attention cannot be linearized). A
   late-layer read with frozen LN + sqnorm attention is the tractable target.
4. **A negative worth reporting.** "LayerNorm's scale is a nuisance you can fold away" is standard practice in
   transformer interpretability; in scGPT it is false, and quantifiably so (σ is 91 % a per-token property;
   freezing one layer's LN costs 0.03 L11 corr, freezing all costs 0.75). Post-norm + biological token
   heterogeneity is a bad combination for LN folding, and anyone porting mech-interp tooling to scGPT-family
   models should measure this before assuming it.

## Provenance

- `09_step0_exactify.json` — A: σ stats at all 26 encoder-path LN sites (200 cells); B: value-encoder tables
  and polynomial fits; C1/C2: 5-criterion gates on 300 held-out cells.
- `09b_ln_gauge.json` — E1 oracle control (=1.000000), E2 σ variance decomposition + per-cell gauge,
  E3 prefix/suffix affine-LN budget (100 cells).
- `10_hybrid_trunk_raw.json` — k-sweep (100 cells) + full gate at k* (200 cells).
- Wiring note: `enable_nested_tensor=False` does **not** disable torch's sparsity fast path (it gates on
  `use_nested_tensor`, fixed in `__init__`), and that path reads `first_layer.norm1.weight` — which a swapped
  LN module does not have. Both flags are now cleared in `09_step0_exactify.build()`. The path only controls a
  NestedTensor *input conversion* and still calls `layer.forward`, so the 04/07 grafts were never bypassed and
  their published numbers are unaffected.
