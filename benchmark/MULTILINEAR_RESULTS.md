# Can scGPT be made *exactly* multilinear — a tensor network readable from weights with zero forward passes? (2026-07-12)

Sequel to `GAUGE_AND_LNFREE_RESULTS.md` (which removed LayerNorm's per-token σ) and `STEP0_EXACTIFICATION_RESULTS.md`
(which declared the multilinear window "empty"). Step 0's verdict was for relaxation **without retraining**;
Part 3 showed retraining changes the answer for LayerNorm, so here we retry the whole thing jointly.

Scripts: `19_multilinear_stability.py`, `19b_multilinear_grid.py`, `20_multilinear_distill.py`,
`21_linear_sigma_control.py`. Artefacts: matching `*.json`, `ckpt/multilinear.pt`,
`ckpt/linear_sigma_control.pt`. Logs `mlin3.log`, `lsig.log`, `mlin2_diverged.log`.

**Verdict up front: an exactly multilinear scGPT is *buildable and trainable* — and it gates 2/5, not 4/5.
The blocker is NOT LayerNorm (removing σ is free, again) but attention's row-normalization. `sqnorm`'s `÷Σ`
is the one genuinely load-bearing nonlinearity in scGPT: strip it and attention must be attenuated ~12× below
its trained strength to keep the network from diverging, and that attenuation is exactly what costs the
fidelity. Part 5 then shows the denominator cannot be *frozen* either (unlike σ): it aggregates over the
cell's keys, so 29 % of its variance is irreducibly contextual and no constant table can stand in for it.
The practical answer is a hybrid: an exactly-multilinear trunk with a small rational head.

**And Part 6 dissolves the problem: you never needed a bilinear MODEL.** The circuit *read* is denominator-
invariant — mangle the row-sums until attention's output shifts 82 % and the residual stream moves 17 %, and
the layer-11 gene-program eigenvectors do not budge (overlap ≥ 0.9998), agreeing with the weights-only
reference at 0.996. Keep the 4/5 sqnorm model and read its circuits from the weights, zero forward passes.
σ and the attention row-sum are *gauge*, not circuit: they set magnitudes, not directions.**

## What "exactly multilinear" requires

| component | status | why |
|---|---|---|
| gene embedding | exact lookup table | Step 0, leak 2 |
| value encoder | exact 52-row table | Step 0, leak 2 (51-bin regime) |
| FFN | bilinear | tensor contraction ✓ |
| the 24 in-block LayerNorms | **affine** (constant `inv_s`) | Part 3 ✓ |
| attention | **`linear`**: `a = (qkᵀ/√dh)/n_valid`, constant divisor | the last leak |

`sqnorm` attention (`a = s²/Σs²`) is a **rational** map — the row sum is input-dependent — so the Part 3 model
(4/5) is *not* a tensor network. `linear` mode replaces the input-dependent divisor with a constant, making
the whole encoder a polynomial in its inputs: readable from weights, **zero forward passes**.

## Part 4a — why it is hard: removing the second normalization uncorks a degree-5 map

`linear` attention is **unnormalized**. `s = qkᵀ/√dh` is quadratic in x, so `a@v` is **degree-3** — on top of
the FFN's degree-2. In the stock model, LN's per-token σ renormalizes that away every block. With affine LN,
nothing does. Measured at init, no training (`19`, max |activation| per layer, L0→L11):

| student | L0 → L11 |
|---|---|
| teacher | 13, 12.6, 13.3, 14.1, 14.4, 14.1, 13.6, 12.2, 12.2, 15.4, 18.3, **16.2** (flat) |
| sqnorm + affine LN (Part 3) | 15.2, 20.5, 27, 27.6, 21.3, 17.3, 17.4, 21.7, 50.3, 65.2, 1.06e3, **2.33e4** |
| **linear + affine LN** | 15, 26.6, 25.9, 41.4, 47.4, 55.7, 648, 5.69e8, **inf**, …, **1.21e35** |

Neither constant gain fixes it alone: scanning `inv_s` at full attention bottoms out at 1.5e11; scanning the
attention output scale at `inv_s=1` bottoms out at 8.7e12. The **joint** grid (`19b`, both gains are
constants, so any pair stays exactly multilinear) shows why — and finds the operating point:

```
alpha\inv_s    1.0   0.95    0.9   0.85    0.8    0.7    0.6    0.5   (log10 max|act| @L11; teacher = 1.21)
1.0            inf    inf    inf    inf    inf    inf  21.75  17.64
0.2            inf    inf    inf  22.16  14.88  12.24   5.30   0.70
0.01         12.94   2.02   1.08   1.02   0.90   0.62   0.39   0.19
0.005         5.70   1.25   1.05   0.93   0.79   0.55   0.35   0.17
```

- **At full attention strength (α=1) NO `inv_s` is stable.** The attention branch must be attenuated ~200×
  before any LayerNorm gain can hold the network on the teacher's magnitude shell.
- That 200× is not arbitrary: a degree-3 branch carries `|x|³ ≈ 15³`, so a constant `≈ 1/⟨|x|²⟩` is precisely
  what σ was supplying *dynamically*. Scaling `Wo` uniformly leaves the attention **pattern** untouched — only
  its magnitude — so this is a recalibrated constant, not "attention off."
- Chosen init: `α = 0.005`, `inv_s = 0.95/σ̄` → L11 magnitude 17.7 vs teacher 16.2, all probe cells finite.

## Part 4b — training it: the optimizer walks off the shell unless you stop it

First attempt (lr 3e-4, the Part 3 recipe) **diverged** (`mlin2_diverged.log`): train loss kept falling on the
batches that survived, while the non-finite skip count ran 1 → 33 → 99 → 174 → 191 (~40 % of steps) and
validation went NaN. The mechanism is a trap: distillation *wants* more gain (to reach the teacher's
magnitudes), more gain destabilizes a degree-5 map, and the diverged batches then contribute **no gradient**,
so the model cannot learn its way back — it just fits the survivors.

Two fixes, both inside the model class (constants only):
1. **lr 1e-4** instead of 3e-4.
2. A **stability controller**: every 10 steps, if the student's L11 magnitude exceeds 3× the teacher's, shrink
   both constant gains by 0.99 until it is back. This is the discrete analogue of what σ does continuously.

Result: stable. **3 non-finite steps in 1200** (was 191); the controller fired **once**, at step 330.

## Part 4 — the exactly multilinear model gates 2/5

1200 steps, lr 1e-4, warmup 50, clip 0.5, batch 4; same pre-registered 5-criterion gate, same 300-cell pool.

| criterion | value | threshold | |
|---|---|---|---|
| L11_corr | 0.912 | ≥ 0.95 | **FAIL** |
| all_layer_corr | 0.946 | ≥ 0.90 | PASS |
| spectral | 0.989 | ≥ 0.90 | PASS |
| knn | 0.773 | ≥ 0.80 | **FAIL** |
| mvc_corr | 0.807 | ≥ 0.90 | **FAIL** |

**GATE 2/5.** And the diagnostic that explains it: `Wo` norm went **0.112 → 1.915 (×17)** during training —
attention *did* grow back from the contractive init, but settled at only **~8.5 % of its original trained
strength**. That is the stability ceiling. The network can only afford weak attention, and weak attention is
what costs L11 / knn / mvc.

## Part 4c — the matched control: it is ATTENTION, not σ

Is 2/5 the price of linearizing attention, or of removing σ *in combination* with it? Same recipe, linear
attention, σ **kept** (`21_linear_sigma_control.py`):

| attention | LayerNorm | extra steps | L11 | all | spec | knn | mvc | gate | exactly multilinear? |
|---|---|---|---|---|---|---|---|---|---|
| sqnorm (rational) | stock σ | 0 | 0.951 | 0.968 | 0.994 | 0.878 | 0.843 | **4/5** | no |
| sqnorm (rational) | stock σ | 1200 | 0.957 | 0.972 | 0.994 | 0.895 | 0.855 | **4/5** | no |
| sqnorm (rational) | **affine** | 1200 | 0.953 | 0.967 | 0.995 | 0.881 | 0.845 | **4/5** | no — attention |
| linear (polynomial) | stock σ | 0 | 0.877 | 0.945 | 0.962 | 0.776 | 0.749 | **2/5** | no — LN |
| linear (polynomial) | stock σ | 1200 | 0.883 | 0.949 | 0.980 | 0.799 | 0.759 | **2/5** | no — LN |
| **linear (polynomial)** | **affine** | 1200 | **0.912** | 0.946 | 0.989 | 0.773 | 0.807 | **2/5** | **YES** |

Read the two columns that matter:

- **Removing σ is free — again.** Under sqnorm: 4/5 → 4/5 (≤0.013 per criterion, Part 3e). Under linear
  attention: 2/5 → 2/5, and the σ-**free** model is actually *better* on L11 (+0.029), mvc (+0.048) and
  spectral (+0.009); σ-kept wins only on knn (+0.026). LayerNorm's per-token scale is simply not load-bearing
  once you are allowed to retrain.
- **Linearizing attention costs two gate criteria, with or without σ.** 4/5 → 2/5 either way. The row
  normalization is the real nonlinearity.

**So Step 0's "multilinear window is empty" is corrected but its instinct is vindicated — for the other
reason.** The window is not empty: an exactly multilinear scGPT exists, trains stably, and reproduces the
model's internals at all-layer 0.946 / spectral 0.989. It simply does not clear the 4/5 bar the rest of Route
A works at, and the criterion it misses worst (mvc 0.807, knn 0.773) is the *functional* one.

## Why `sqnorm`'s `÷Σ` is the load-bearing op (the mechanism)

Row normalization makes attention a **convex combination** of value vectors: its output is bounded by the
values' magnitude no matter how large the scores get — degree-0 in magnitude, however nonlinear in *pattern*.
Remove it and attention becomes degree-3, so its contribution scales as `|x|³`. There is then no setting of a
*constant* that is simultaneously (i) small enough to keep a degree-5 network on its magnitude shell and
(ii) large enough for attention to do its job. The 8.5 % that training settles on is the compromise, and 2/5
is what the compromise buys. **LayerNorm's σ and attention's `÷Σ` are both magnitude feedbacks; they are
redundant for stability (either one alone suffices — that is why removing σ is free), but the `÷Σ` is *also*
carrying functional load that nothing constant can replace.**

## What to actually use

`10_hybrid_trunk.py` swept how deep a linear-attention trunk can go with the *rest* of the model intact:
L11 stays ≥0.947 out to **k = 9** (nine of twelve layers exactly multilinear) and only collapses at k = 10–12:

| k (layers with linear attn) | 0 | 3 | 6 | 8 | 9 | 10 | 12 |
|---|---|---|---|---|---|---|---|
| L11 corr | 0.952 | 0.950 | 0.949 | 0.948 | **0.947** | 0.896 | 0.876 |

So the recommended object is **not** the pure tensor network but the **hybrid**: layers 0–8/9 exactly
multilinear (linear attention + affine LN + bilinear FFN — readable from weights, zero forward passes) with a
2–3 layer rational head (`sqnorm`) that preserves the gate. Combining that with the Part 3 LN-free result
gives a model whose entire *interpretable trunk* is a tensor network and whose readout head is not — which is
exactly where the Part 1 result says the circuit read is most σ-robust anyway.

Honest caveat: the pure-multilinear arm was trained for 1200 steps at lr 1e-4 and had plateaued
(val-corr L11 0.984 → 0.987 over the last 400 steps) but was not trained to exhaustion. 2/5 is a *measured
ceiling for this recipe*, not a proof of impossibility. What is proven is the mechanism (the stability/strength
trade-off, and the ×12 attenuation training settles on) and the attribution (attention, not σ).

## Part 5 — can the denominator be FROZEN instead of discarded, the way σ was? **No.** (2026-07-12)

Part 4 removed the denominator by switching to `linear` mode, which also throws away the **squaring** — losing
the non-negativity and peaked selectivity that make attention work. There is a third option, and it is the
exact analogue of the trick that worked for LayerNorm: keep `s²` and freeze only the divisor.

    FROZEN-DENOMINATOR SQNORM:   a_ij = s_ij² / c[layer, head, gene(i)]

`c` is a **constant table keyed on the query token's gene id** — a lookup on a discrete input token, exactly
as legal as Step 0's exact 52-row value-encoder table. The model stays fully bilinear *and* keeps the squaring.
σ's freeze was free, so this looked like the best remaining shot. **It fails, and the reason is structural.**

### 5a — the denominator is nothing like σ (`22_attn_denom_dispersion.json`)

| | σ (LayerNorm) | attention row-sum |
|---|---|---|
| dispersion across tokens (CV) | **1.8 %** | **40 %** |
| p5→p95 spread | negligible | up to **600×** (layers 0, 9, 10) |
| output error if frozen at a per-head constant | ~0 | **46 %** median (111 % at L0) |

### 5b — and 29 % of that variance is irreducibly CONTEXTUAL (`24_denom_decomposition.json`)

`rowsum_i = Σⱼ s_ij²` sums over **all the keys** — every expressed gene in *that cell*, and their values. So it
is a property of the (query gene, **cell**) pair, not of the query gene. Decomposing Var[log rowsum]:

| | median over layers |
|---|---|
| **between-gene** (capturable by a per-gene table) | **71 %** (up to 96.8 % at L10) |
| **within-gene** (same gene, different cell — *not* capturable) | **29 %** |

This is the axis on which σ differs: σ(x) is the norm of **one token's** residual; the attention denominator
**aggregates the whole cell**. No constant table indexed by the query token can represent a quantity that
depends on the other tokens.

### 5c — three attempts, all diverge (`23_frozen_denom_distill.py`, `fden_diverged.log`, `fden_homotopy_failed.log`)

| attempt | outcome |
|---|---|
| per-head constant | 46 % output error; diverges immediately |
| **per-gene table** (5.8M constants; arithmetic-mean init, clamped to `head_mean·e^±1`) | **stable at init** — max&#124;act&#124; 10.0 vs teacher 15.9, no calibration needed, PRE val-corr L11 **0.930** — but ~30 % of batches non-finite by **step 50**, and non-finite batches give *no gradient*, so it cannot learn its way out |
| **homotopy anneal** — `denom = rowsum^(1−t) · c^t`, t: 0→1 over 600 steps, keeping the model alive while `Wq`/`Wk` learn scores whose row-sums a constant *can* match (the normalizer-free trick) | trains happily **with** the crutch (0 skips at t=0.17) but the **t=1 model is NaN by step 200**; once t reaches 1, **985 of 1000** steps are non-finite. The network exploits the crutch instead of learning to live without it |

The residual ~29 % cell-context error, amplified by the degree-5 map (`s²` is degree-4 in x, `a@v` degree-5),
is simply fatal. **The denominator cannot be frozen.**

**Near-miss worth recording:** the per-gene frozen model is *stable and reasonable at initialization*
(val-corr L11 0.930, magnitudes on the teacher's shell). Every failure here is a **training-stability**
failure, not a representational one. A gentler regime — freeze `Wq`/`Wk` so the scores cannot drift, and train
only `c`, the FFN and the LayerNorm gains — is untried and is the one remaining thread if someone wants to
push this further.

### What this adds to the verdict

Attention's `÷Σ` is load-bearing in a way LayerNorm's σ never was, and now we can say precisely why:

- **σ is local and near-constant** (one token's norm, CV 1.8 %) → a constant replaces it, free.
- **`÷Σ` is contextual and highly variable** (aggregates the cell's keys, CV 40 %, 29 % of it irreducibly
  cell-dependent) → **no constant, however fine-grained, can replace it**, and discarding it (Part 4) costs
  two gate criteria.

So the ceiling stands: **fully bilinear ⇒ 2/5.** Use the hybrid.

## Part 6 — the resolution: the *read* is data-free even though the *model* is not (2026-07-13)

Parts 4–5 are negatives about the **model**. But a bilinear model was never the goal — it was only ever the
means to a **weights-only circuit read**. Part 1 already showed that for LayerNorm the read is data-free even
though the model is not (σ is a scalar prefactor: it scales eigen*values*, not eigen*vectors*; overlap 0.994).
`25_attn_gauge_robustness.py` asks the same of attention's denominator, on the model we actually have —
sqnorm + LayerNorm, gated **4/5**.

**Two algebraic facts say it should be harmless:**

1. **The QK and OV circuits are read from weights alone.** `W_QK = Wqᵀ Wk / √dh` and `W_OV = Wo Wv` never
   contain the denominator. Zero forward passes, byte-identical across runs.
2. **The denominator is a per-query-row SCALAR:** `a_ij = s_ij² / rowsum_i`. For a fixed query it divides every
   key by the *same* number, so the **relative attention pattern is exactly denominator-invariant**:
   `a_ij/a_ij' = s_ij²/s_ij'²`. It can only change the overall *magnitude* of that query's attention output.

So the denominator cannot rotate an attention circuit directly. Its only channel is **indirect** — it perturbs
the residual stream, moving the point at which downstream operators are evaluated. That is exactly the channel
Part 1 measured for σ, so we measure it identically: same cells, same tokens, same layer-11 interaction
operator, exact 512×512 autograd Hessians — but now re-running under four **denominator gauges**.

| gauge | what it does |
|---|---|
| `true` | the real row-sums (the actual model) |
| `gene` | frozen per-(layer, head, gene) table — the Part-5 approximation that destroyed the *model* |
| `head` | frozen per-(layer, head) constant — the crudest freeze |
| `shuffle` | **each token gets another token's row-sum** — a deliberately *wrong* but realistic gauge; the adversarial control |

**First, the control — the gauge really does bite** (it is not a no-op patch):

| gauge | L11 **attention output** changes by | residual `r` changes by |
|---|---|---|
| `gene` | **65.1 %** | 4.3 % |
| `head` | **82.2 %** | 9.3 % |
| `shuffle` | **44.9 %** | **16.9 %** |

**And the read does not move at all:**

| gauge | overlap vs the TRUE gauge | overlap vs the WEIGHTS-ONLY reference `V_ref` |
|---|---|---|
| `true` | 1.0000 | **0.9965** |
| `gene` | **1.0000** | 0.9966 |
| `head` | **0.9999** | 0.9965 |
| `shuffle` | **0.9998** | 0.9963 |

*(median over data-defined output directions u; the one low per-u number, pca0 at 0.833, is the same
near-degenerate-eigenvalue artefact Part 1 saw at pca3 — it is identical under **every** gauge, so it is a
property of matching that direction to the reference, not of the gauge.)*

**So: mangle the attention denominator until the attention output changes by 82 % and the residual stream
moves 17 %, and the layer-11 circuit's top-6 gene-program eigenvectors do not budge (≥0.9998), and they agree
with the read taken from the weights alone at 0.996.** The mechanism is Part 1's, one level up: the Hessian is
`H = Jᵀ(2B_u)J` with `B_u` read from FFN weights; the residual enters only through a **scalar** (σ) plus a
rank-1 correction, and scalars move eigenvalues, not eigenvectors. LayerNorm absorbs the denominator's
magnitude perturbation — which is precisely the redundancy Part 4c found (σ and `÷Σ` are interchangeable
stabilizers; either alone suffices).

### What this means — the whole arc resolves

You do **not** need a bilinear model to get weights-only circuits.

- Keep the **sqnorm + LayerNorm model, gated 4/5** — full fidelity, nothing given up.
- Read the circuit as `V_ref = eig(C₁ᵀ B_u C₁)` (FFN interactions) and `W_QK`, `W_OV` (attention) — **all three
  from weights alone, zero forward passes.**
- The two input-dependent scalars you "lost" — σ and the attention row-sum — are **gauge**, not circuit. They
  set magnitudes, not directions: σ at CV 1.8 %, and the denominator provably a per-row scalar that leaves the
  attention pattern *exactly* invariant.

The pure tensor network (2/5) was the wrong thing to chase. The 4/5 model was already readable.

## Part 7 — the Dooms/Pearce "fundamental basis": the method transfers, the payoff does not (2026-07-13)

[Pearce, Dooms, Rigg, Oramas & Sharkey, *Bilinear MLPs enable weight-based mechanistic interpretability*,
ICLR 2025, arXiv 2410.08417]. For a bilinear layer `g(x) = (Wx)⊙(Vx)`, contracting the third-order tensor's
output axis with a direction u gives a **symmetric** matrix `Q_u = u·B`, and the layer's output along u is
*exactly* the quadratic form

        u · ffn(x)  =  xᵀ Q_u x  =  Σᵢ λᵢ (vᵢ · x)²

— a signed sum of squared projections onto the **eigenvectors of Q_u**. The basis is "fundamental" in a way an
SVD of a ReLU MLP's weights is not: with no element-wise nonlinearity there is no privileged neuron basis, so
the eigendecomposition is an intrinsic invariant of the *function*, it is exact and complete (not an
approximation), and truncating small |λ| is a *functionally* meaningful low-rank reduction.

**We already compute exactly this.** `11_gauge_robustness.bu_operator` *is* `Q_u` for our `BilinearFFN`
(`linear1a` = W, `linear1b` = V, `linear2` = the output map), and Part 6 is the empirical counterpart of the
"intrinsic" claim: those eigenvectors are gauge-invariant (overlap ≥0.9998 under adversarial denominator
gauges). One nuance worth stating: there is **no single fundamental basis for a layer** — `Q_u` depends on the
output direction u, so each u has its own eigenbasis. The paper takes u from unembeddings / SAE features /
HOSVD.

**The question is whether the *payoff* — "interpretable low-rank structure" — transfers.** `08_attention_circuits`
had already reported scGPT's FFN as uniformly diffuse (eff-rank 305/512, top-2 mass 0.037) — but it used
`u = residual-stream channels e_o`, which is an *arbitrary basis* and exactly the mistake the fundamental-basis
argument warns against. So the negative might have been a u-artefact. `26_bilinear_spectra.py` tests that with
a proper control — gene-embedding directions (scGPT's unembedding analogue) vs channels vs **random** u:

| layer | u family | eff-rank (/512) | top-2 mass | neg mass | truncation corr @ k=1 / 2 / 16 / 128 |
|---|---|---|---|---|---|
| 0 | **gene** | 315.8 | 0.027 | 0.497 | 0.24 / 0.29 / 0.33 / 0.38 |
| 0 | channel | 310.8 | 0.028 | 0.498 | 0.26 / 0.44 / 0.69 / 0.78 |
| 0 | **random** | 315.4 | 0.029 | 0.507 | 0.42 / 0.50 / 0.55 / 0.50 |
| 5 | **gene** | 311.2 | 0.034 | 0.504 | 0.08 / 0.10 / 0.22 / 0.55 |
| 5 | **random** | 310.8 | 0.035 | 0.501 | 0.09 / 0.09 / 0.18 / 0.53 |
| 11 | **gene** | 323.9 | 0.021 | 0.498 | −0.04 / −0.04 / 0.05 / 0.36 |
| 11 | **random** | 322.5 | 0.022 | 0.498 | 0.04 / 0.01 / 0.03 / 0.27 |

**The hypothesis is refuted, and the negative is real.** Meaningful (gene) output directions are **no more
concentrated than random ones** — eff-rank 316 vs 315, top-2 mass 0.027 vs 0.029. The diffuseness is a property
of scGPT's FFN, not of the basis 08 chose. Two further signatures:

- **Truncation fails functionally.** One eigenvector reproduces the layer's output along a gene direction at
  corr **0.24** (L0), **0.08** (L5), **−0.04** (L11). The paper reports ~0.65 with one eigenvector and >0.75
  with two, in a language model. Even 128 of 512 eigenvectors only reach 0.36–0.55 here.
- **`neg_mass ≈ 0.50` at every layer and every u family** — the eigenvalue spectrum is almost perfectly
  balanced between excitatory and inhibitory directions, i.e. it looks like a *random symmetric matrix*. That
  is the signature of no structure, not of hidden structure.

**Where the bilinear read does pay off in scGPT: attention, not the FFN.** From `08_attention_circuits` —
QK eff-rank 45.7/64 with top-2 mass **0.161** (≈4× the FFN), pulled up by a minority of **late-layer heads
that are genuinely low-rank** (top-2 up to **0.64**, eff-rank ~10/64). But what those concentrated heads encode
is the **ribosomal-abundance / cell-type axis**, not regulatory logic — the same confound that haunts the rest
of the programme.

**One caveat that could overturn this, and is the natural next experiment.** Our bilinear FFN is *distilled
from a GELU MLP* (warm-started with branch B ≈ a constant gate). The paper's models are **natively trained
bilinear**. So "scGPT's FFN is diffuse" may mean scGPT's FFN computation genuinely is high-rank — or it may
mean a bilinear form fitted to a GELU function inherits its diffuseness. Distinguishing those requires
training a bilinear scGPT **from scratch**, which is the only way this line gets a fair test.

## Part 8 — sparsity DOES buy the Dooms read: you just have to prune gradually (2026-07-13)

Part 7's negative (scGPT's FFN is diffuse, so the bilinear eigendecomposition buys nothing) was measured on the
*unregularised* model. The obvious fix is to sparsify during bilinearization — and `09_sparse_finetune.py`
already did, with exactly the right group structure (one group per FFN hidden channel `j` =
`[linear1a_j, linear1b_j, linear2[:,j]]`, so dropping `j` removes a rank-1 term from every `B_o` / `Q_u`).
Its one-shot sweep produced a brutal, apparently fundamental trade-off:

| checkpoint | gate | L11 | FFN eff-rank | dead ch. | QK eff-rank |
|---|---|---|---|---|---|
| dense | 4/5 | 0.951 | 313.8 | 0 % | 45.7 |
| one-shot λ=3e-4 | 1/5 | 0.837 | 151.6 | 13 % | 16.2 |
| one-shot λ=1e-3 | 0/5 | 0.781 | 44.5 | 71 % | **2.9** |

**That frontier is an artefact of the method, not a law.** Two things were wrong with it:

1. A *fixed* λ for 800 steps measures how much damage λ does, not how low rank can go while staying faithful.
   Networks are sparsified by **gradual pruning with recovery** — remove a slice, re-fit, remove another.
2. 09 penalised FFN channels **and attention QK and OV** with one λ. Look at the QK column: eff-rank 45.7 →
   **2.9**. *Attention was destroyed.* That is what killed fidelity — and attention is not even the thing we
   want low-rank (08 already found attention carries the readable structure; the FFN is the diffuse one).

`27_gradual_prune.py` fixes both: iterative magnitude pruning of **FFN channels only**, with 600 recovery steps
of distillation after each stage (attention + surviving FFN + LN all trainable, pruned channels hard-masked).

### The real Pareto frontier

| pruned | gate | L11 | all-layer | knn | mvc | FFN eff-rank | top-2 |
|---|---|---|---|---|---|---|---|
| 0 % (dense) | 3/5 | 0.940 | — | — | — | 314.0 | 0.029 |
| 25 % | 3/5 | 0.943 | 0.962 | 0.895 | 0.826 | 295.0 | 0.031 |
| 50 % | 3/5 | 0.943 | 0.960 | 0.898 | 0.815 | 255.0 | 0.034 |
| 70 % | 3/5 | 0.940 | 0.957 | 0.906 | 0.816 | 183.0 | 0.042 |
| 85 % | 3/5 | 0.938 | 0.954 | 0.903 | 0.795 | 101.8 | 0.063 |
| **92 %** | **3/5** | **0.937** | 0.953 | 0.904 | 0.780 | **57.0** | **0.096** |

**92 % of the FFN's hidden channels can be deleted for ΔL11 = −0.003.** Effective rank falls 314 → **57**
(5.5×) at essentially unchanged fidelity — where the one-shot penalty needed to fall to L11 0.781 (0/5) to
reach a comparable rank of 44.5. kNN even *improves* (0.895 → 0.904). Only `mvc` degrades meaningfully
(0.816 → 0.780).

### And the Dooms read now actually works

Re-running `26_bilinear_spectra.py` on `ckpt/pruned_stage5.pt` (92 %), the paper's own truncation validation
— does the top-k eigendecomposition of `Q_u` reproduce the layer's output along u? —

| model | eff-rank | top-2 mass | trunc. corr @ k=4 (L0) | @ k=16 (L0 / L5 / L11) |
|---|---|---|---|---|
| dense | 314 | 0.029 | 0.31 | 0.33 / 0.22 / 0.05 |
| **92 %-pruned** | **57** | **0.096** | **0.77** | **0.90 / 0.80 / 0.70** |

**Sixteen eigenvectors now reproduce 90 % / 80 % / 70 % of the layer's computation** (layers 0/5/11), against
33 % / 22 % / 5 % dense. The bilinear layer has become genuinely, *functionally* low-rank — which is exactly
the regime Pearce & Dooms operate in, and it is reachable in scGPT at no fidelity cost.

### Two honest caveats

- **No gene-specific privilege.** Gene-embedding output directions are still *no more concentrated than random
  ones* (eff-rank 54.4 vs 53.6; top-2 0.112 vs 0.116). Pruning lowers the rank of the tensor in **every**
  direction; it does not reveal a gene-aligned basis. So we now have a *readable* operator — whether what it
  reads out is biologically meaningful (gene programs vs the ribosomal-abundance axis that keeps recurring) is
  the **next** experiment, and it is not yet answered.
- **The gate sits on its own noise floor.** The dense model's L11 read 0.951 / 0.949 / 0.940 across three runs
  of the *same* computation (MPS non-determinism), straddling the 0.95 threshold — which is why the dense
  baseline scores 3/5 here and 4/5 in Part 3e. The *within-run* comparison (stage 0 → 5, one process) is
  sound; absolute gate counts near threshold should not be quoted to three decimals.

**Net: the answer to "can we just add a sparsity constraint?" is yes — but the one-shot penalty that was tried
first said no, and only gradual pruning with recovery reveals it.**

## Part 9 — which output direction u? HOSVD and SAE features vs the gene basis (2026-07-13)

Parts 7–8 contracted the tensor with **gene-embedding** directions. That was the wrong instinct, and the
critique is right: a gene is an **input** coordinate, whereas `u` is an **output** direction, and scGPT's
residual stream carries programs/states in superposition, not genes. Pearce & Dooms choose `u` from **SAE
feature directions** for LM-like models (unembeddings only for classifiers; HOSVD when no features exist), and
`pipelines/sparse-autoencoders` says so from the other side: *99.8 % of SAE features are invisible to top-50
SVD*. So we tested both alternatives.

### 9a — HOSVD (`28_hosvd.py`): the weights' own preferred output basis

Mode-1 factors of the tensor = eigenvectors of `G[o,o'] = ⟨Q_o, Q_o'⟩_F`, which has a closed form
(`G = ½·W2[(W1aW1aᵀ)∘(W1bW1bᵀ) + C∘Cᵀ]W2ᵀ`, `C = W1aW1bᵀ`) — a 512×512 eigenproblem, no `d³` tensor ever formed.

| layer | HOSVD **output** spectrum | eff-rank of `Q_u`: hosvd / gene / random / **hosvd_tail** |
|---|---|---|
| 0 | top-8 mass **0.784**, eff-rank **9.6/512** | 53.7 / 55.1 / 54.4 / **55.9** |
| 5 | top-8 0.421, eff-rank 32.7 | 57.1 / 58.2 / 59.2 / **58.1** |
| 11 | top-8 0.494, eff-rank 30.2 | 57.5 / 58.1 / 58.1 / **59.3** |

**A clean dissociation.** The FFN's *output subspace* is drastically low-rank — at layer 0 it writes into an
effectively **9.6-dimensional** subspace. But the *interaction structure* is **isotropic in u**: every output
direction's `Q_u` has the same diffuse spectrum. The decisive control is `hosvd_tail` — the **bottom**
eigenvectors of G, directions the FFN barely writes to at all, read exactly as well as the top ones
(eff-rank 55.9, truncation 0.90 at L0). If the output basis governed the interaction structure, the tail would
have been *worse*.

### 9b — SAE features (`29_sae_features.py`): the data-defined basis

HOSVD's criterion is pure weight-space Frobenius mass; SAE features are **data-defined**. No scGPT SAEs exist
on disk (only MaxToki 217M ones), so we trained TopK SAEs on the **pruned bilinear model itself** — `d=512 →
d_sae=2048` (4× overcomplete), `k=32`, on 297,369 real token positions, the scGPT-atlas config.

| layer | SAE var-expl | u family | eff-rank | trunc @ k=1 / 2 / 4 / 8 / 16 |
|---|---|---|---|---|
| 0 | 0.846 | **sae_feature** | 54.6 | 0.44 / 0.60 / 0.76 / 0.86 / 0.92 |
| 0 | | random | 54.6 | 0.39 / 0.66 / 0.79 / 0.90 / 0.92 |
| 5 | 0.910 | **sae_feature** | 56.5 | 0.32 / **0.51** / 0.61 / **0.79** / **0.86** |
| 5 | | random | 58.1 | 0.26 / 0.39 / 0.61 / 0.75 / 0.83 |
| 11 | 0.959 | **sae_feature** | 57.5 | 0.19 / **0.30** / **0.48** / **0.60** / **0.70** |
| 11 | | random | 57.9 | 0.17 / 0.21 / 0.34 / 0.50 / 0.62 |

**SAE features do beat random — but only modestly, and only with depth.** At layer 0 they are
indistinguishable (the SAE fits worst there, var-expl 0.85). At layers 5 and 11 they carry a consistent edge
in *functional truncation* (+0.13 at k=2 in L5; **+0.14 at k=4 in L11**), and the edge tracks the SAE's own
reconstruction quality (0.85 → 0.91 → 0.96). But **effective rank is unmoved in every case** (54–58, the same
as gene, HOSVD, HOSVD-tail and random).

### What this settles

1. **The gene basis was indeed the wrong choice** — but so is every other choice, for *rank*. `Q_u`'s spectrum
   is direction-isotropic in scGPT: gene, HOSVD-top, HOSVD-bottom, SAE and random all land at eff-rank 54–58.
2. **SAE features are nevertheless the right `u`** — they give the best functional truncation at depth, they
   are semantically meaningful (a monosemantic feature is something you can *name*, unlike a random direction),
   and the advantage grows exactly where the SAE fits well. That is the basis the Dooms read should use.
3. **But basis choice is a second-order lever. Sparsification is the first-order one.** Compare the effects:

   | intervention | eff-rank | trunc @16 (L11) |
   |---|---|---|
   | dense, any basis | ~314 | 0.05 |
   | **92 % pruned** (Part 8) | **57** | **0.70** |
   | pruned + SAE basis instead of random | 57 (unchanged) | 0.70 vs 0.62 |

   Pruning moves truncation from 0.05 → 0.70. Choosing SAE over random moves it 0.62 → 0.70. **The readability
   of scGPT's bilinear FFN is bought by making the tensor sparse, not by finding the right direction to look
   from.**

Caveat: with `k=32` and 6,000 steps all 2,048 features stayed alive in every layer, so the intended
"dead-feature" control never ran. Random remains the operative control.

## Part 10 — the biology: the readable tensor encodes NO regulatory logic (2026-07-13)

Parts 8–9 made the tensor readable (eff-rank 314 → 57 at no fidelity cost; SAE features as the output basis).
This is the only question that matters: **does the weights-only gene–gene interaction predict real regulatory
edges?** The object is the FFN's pure second-order cross-term for a pair, read from weights, no forward pass:

    I(g,h) = ‖ ½·W2[ (W1a x_g)⊙(W1b x_h) + (W1a x_h)⊙(W1b x_g) ] ‖₂

with `x_g` = the empirical mean FFN-input activation over gene g's tokens (data-defined; our own notes flag the
logit-lens as unreliable at depth). Evaluated against **TRRUST** (1,743 usable TF→target pairs).

**The design exists to defeat one trap.** Co-expressed genes have similar representations, and TRRUST edges
join co-expressed genes — so *any* interaction score separates TRRUST pairs from **random** pairs. An AUROC vs
random negatives is worthless here. (A gene-label shuffle is equally invalid — it destroys co-expression
structure too: the "feature-shuffle null trap".) The only honest control is **co-expression-matched negatives**,
plus a **blocked permutation** null within co-expression strata.

### The result: nothing, at every level of control

| model | layer | AUROC vs random neg | AUROC of co-expression *alone* | **AUROC vs co-expr-MATCHED** | blocked-perm p |
|---|---|---|---|---|---|
| pruned | 0 | 0.433 | 0.588 | **0.469** | 1.000 |
| pruned | 5 | 0.348 | 0.592 | **0.351** | 1.000 |
| pruned | 11 | 0.407 | 0.583 | **0.430** | 1.000 |
| dense | 11 | 0.329 | 0.591 | **0.346** | 1.000 |

**Co-expression alone predicts TRRUST at AUROC ≈ 0.59. The bilinear tensor does not reach chance.** It does
not add to co-expression; it does not even recover it.

### Chasing the sub-0.5 offset (an AUROC *below* chance is a signal with the sign flipped)

We refused to report a negative we could not explain, and traced it in three steps:

1. **Abundance inside the metric.** `I` scales with ‖x_g‖·‖x_h‖, and ‖x_g‖ tracks expression level — TFs are
   characteristically *low*-expressed. Unit-normalising the representations barely moved the numbers
   (0.35–0.47). Not the (whole) explanation. *(Un-normalised run kept in
   `30_grn_UNNORMALIZED_abundance_confounded.json`.)*
2. **The TF gene class** (`31_grn_within_tf.py`). A **within-TF** design — for each TF, its true targets vs
   **non-targets of the same TF**, matched on co-expression — holds TF identity, TF abundance and gene class
   fixed. Pooled AUROC **0.41–0.47**, median per-TF 0.35–0.44, **p = 1.000** (labels permuted within TF).
   The offset *survives*, so the TF class is not the explanation either.
3. **Abundance on the TARGET side — this is it.** TRRUST targets are literature-biased toward well-studied,
   highly-expressed genes (mean 307 cells expressing vs 286 for non-targets), and the interaction score is
   **negatively correlated with the partner's abundance**: mean r = **−0.165**, median −0.186, negative for
   **80 %** of TFs. Abundant partner ⇒ lower `I` ⇒ TRRUST targets rank low ⇒ AUROC < 0.5.

**So the sub-chance number is an abundance artefact, not anti-prediction of regulation.** The honest statement:

> The weights-only bilinear interaction carries **no regulatory signal whatsoever** (AUROC never exceeds
> chance under any control; blocked-permutation p = 1.000 in every design, including within-TF). The one thing
> it systematically tracks is **abundance**.

### Where this lands

This is the **same abundance axis** that has consumed every other route in this programme — the ribosomal
RPS/RPL direction in `08_attention_circuits`, the Route B manifolds, and the SAE trilogy's own verdict
(*co-expression, not causal regulation*; 6.2 % of TRRUST TFs give target-specific responses; 56.4 % directional
accuracy under CRISPRi). Route A now reproduces it **from the weights alone**, which is a *stronger* form of the
negative than the activation-based results: it cannot be blamed on probe choice, on data, or on a forward pass.

**Net for the whole arc.** We can make scGPT's FFN genuinely readable — bilinear, σ-free, 92 % sparse,
eff-rank 57, 16 eigenvectors reproducing 90 % of a layer's computation, all at no fidelity cost. **Weight-based
mechanistic interpretability of a bio-FM works.** What it reads out is abundance and co-expression geometry,
not gene-regulatory logic. The method transfers; the biology does not appear.

## Part 11 — the from-scratch test: closing the two distillation escape hatches (2026-07-15)

Everything in Parts 1–10 is a bilinear **distillation** of a GELU-trained scGPT, which left two escapes open:
**H1** — the FFN is diffuse (eff-rank 314) only because it inherited a GELU function's diffuseness; **H2** — the
weights show no regulatory signal (Part 10) only because regulation cannot survive a bilinear *fit*. Pearce &
Dooms train bilinear models **natively**, so we did too: from random init on the raw tissue data (51,376 cells,
immune+kidney+lung, scGPT's masked-value objective), with a **parameter-matched GELU control**.

### The capability control is exact (`32_pretrain_scratch.py`)

| arm | params | FFN params | val masked-value corr |
|---|---|---|---|
| **bilinear** (d_ff 512) | 18.25M | 1.58M | **0.727** |
| **gelu** (d_ff 768, param-matched) | 18.25M | 1.58M | **0.728** |

Identical. **Bilinearity costs nothing in capability on a bio-FM** — Dooms' central architectural claim,
confirmed here from scratch. So any null on regulation cannot be attributed to the bilinear form being weaker.

### H1 — PARTLY TRUE: native bilinear is far more truncatable than distilled (`33_scratch_eval.py`)

Truncation correlation (top-k eigenvectors of `Q_u` reproduce the layer's output), *with no pruning at all*:

| model | trunc @ k=4 | @ k=16 |
|---|---|---|
| distilled scGPT, dense (L5) | 0.22 | 0.22 |
| distilled scGPT, 92 %-pruned (L5) | 0.61 | 0.86 |
| **native bilinear (L2)** | **0.82** | **0.99** |
| **native bilinear (L3)** | **0.91** | 0.96 |

A natively-trained bilinear FFN is **functionally low-rank out of the box** — 16 eigenvectors reproduce
99 % of a middle layer, matching or beating the aggressively-pruned distilled model and far exceeding the
dense one. So Part 7's diffuseness **was** partly an artefact of distillation: fitting a bilinear form to a
GELU function inherits its diffuseness, and training natively avoids it. (Effective *rank* stays higher, ~110–180
vs 57 — the concentration is in the functionally-relevant top eigenvectors, not the whole spectrum. Gene and
random directions remain indistinguishable, so Part 9's "no privileged input basis" still holds.)

### H2 — REFUTED: still no regulatory signal, on the model that *should* have shown it

Same TRRUST test, same defences (co-expression-matched negatives, within-TF design, blocked-permutation null):

| layer | AUROC (co-expr-matched) | p | within-TF pooled AUROC | p |
|---|---|---|---|---|
| 0 | 0.489 | 0.854 | 0.496 | 0.663 |
| 2 | 0.429 | 1.000 | 0.465 | 1.000 |
| 3 | 0.407 | 1.000 | 0.451 | 1.000 |

**Nothing — again.** The natively-trained, functionally-low-rank, capability-matched bilinear model carries no
more regulatory signal than the distilled one (AUROC ≤ 0.5 everywhere, p = 1.000 in every controlled design,
same sub-chance abundance artefact from Part 10). The escape hatch is closed: the absence of regulatory logic
is **not** an artefact of distillation. It is a property of what a scGPT-class model trained on this data
learns — abundance and co-expression geometry, not gene-regulatory logic — and it survives being trained
bilinear from scratch, which is the strongest form the negative can take.

### Final verdict for the whole arc

1. **Weight-based mechanistic interpretability of a bio-FM works, and works better when the model is *trained*
   bilinear** (16 eigenvectors → 99 % of a layer, zero pruning) rather than distilled-then-pruned.
2. **Bilinearity is free** in capability (0.727 vs 0.728 vs a matched GELU control).
3. **The biology still does not appear.** Across distilled, pruned, and natively-trained bilinear models, and
   across the FFN interaction tensor, the attention circuits, and the SAE basis, the readable structure encodes
   the **abundance / co-expression axis** and shows **zero** TRRUST regulatory signal under proper controls —
   consistent with the SAE trilogy's own verdict, now reproduced from weights alone in a from-scratch model.
   The method transfers; the regulatory logic is not there to be read.

## Part 12 — weight-based biological features (the atlas question, from the weights) (2026-07-15)

The user's three questions, on the from-scratch native-bilinear model:

**Q3 — weight-based interpretability / "SVD on weights"?** Yes, and the bilinear model makes it exact. For an
output direction u the tensor contracts to a *symmetric* `Q_u = u·B`, and `u·ffn(x) = Σᵢ λᵢ(vᵢ·x)²`. The
eigenvectors `vᵢ` are the features; **eigendecomposition of a symmetric matrix *is* the SVD** (SVD = |eig|),
done on weights with no activations. Unlike an SVD of a ReLU MLP's `W` — where the elementwise nonlinearity
privileges the neuron basis and the SVD is not a decomposition of the function — this is exact and complete.

**Q2 — weights, not activations?** Feature *extraction* is 100 % weights (`34_weight_features.py`). But this
model's gene **embedding** turned out biologically empty — B-cell markers (CD19/MS4A1/CD79A/B/CD74) have mean
cosine **0.017**, vs 0.021 for random genes — so features cannot be *named* from weights alone here. (scGPT's
gene vector is largely an ID; biology lives in the value-conditioned residual stream.) So we do what the SAE
atlas does: the direction is from **weights**, its **meaning** is read from the real cells that activate it
`(vᵢ·x)²`. Honest split: **extraction weights-only, interpretation needs data.**

**Q1 — are the features biological?** A weight-feature is "biological" if its top-5 %-activating tokens
concentrate in one tissue / one cell type / one GO-Reactome-KEGG set (2,265 curated sets) beyond a
**200-random-direction null**. Multiple-testing floor: 3 axes at p<0.05 ⇒ ≈14 % ⇒ **~7/48 expected by chance
per layer**.

| layer | Q_u-eig features "biological" | naive SVD(W1a) | chance floor | tissue purity (eig / random) |
|---|---|---|---|---|
| 1 | **28 / 48** | 8 / 48 | ~7 | **0.482 / 0.407** |
| 2 | 7 / 48 | 6 / 48 | ~7 | 0.432 / 0.462 |
| 3 | 6 / 48 | 10 / 48 | ~7 | 0.409 / 0.426 |

**What this says, honestly:**

1. **The bilinear eigendecomposition beats naive weight-SVD** — 28 vs 8 biological features at layer 1. The
   principled object (eigenvectors of `Q_u`) recovers ~3.5× more structure than SVD of the raw input matrix.
   Q3 answered, and quantified.
2. **Layer 1 carries real, above-chance biological features (28 ≫ 7)** — but their top genes are **ribosomal /
   housekeeping** (RPL27, RPS29, RPSA, EEF1A1, B2M, FTH1). These are *tissue-discriminative* — the features do
   separate immune/kidney/lung (purity 0.62–0.73, p<0.001) — but via the **abundance / co-expression axis**,
   not tissue-specific marker programs. This is exactly the atlas paper's "organized biological knowledge"
   with the abundance flavor the whole project keeps meeting.
3. **Layers 2–3 are at the chance floor on *count* (6–7/48)** — but layer 3 has one genuinely specific,
   **robustly recurring program**: **Lysosome / myeloid** (CTSB, CTSS, CTSD cathepsins + PSAP, NPC2, GPX1,
   TYROBP), enrichment −log10p **9.3**, appearing across **5 independent eigenvectors**. A chance enrichment
   would not hit *Lysosome with the cathepsins* five times. That is a real biological feature, read from the
   weights, not reducible to global abundance — the kind of monosemantic program the atlas is built to find.

**Verdict.** Yes, weight-based interpretability works on the native bilinear scGPT, and the bilinear
eigendecomposition is the right tool (it beats naive SVD). It recovers **biological features** in the atlas
sense — cell-type/tissue programs (abundance-flavored) plus at least one specific pathway program
(lysosome/myeloid) — while (Part 10) recovering **no regulatory logic**. That is precisely the SAE atlas's own
headline — *organized biological knowledge, minimal regulatory logic* — now reproduced **from weights alone**
on a model trained bilinear from scratch. Named examples in `34_weight_features_examples.md`.

Caveats: d=256 4-layer model on 3 tissues (Part 11 scale limits apply); "biological" counts near the floor
(L2–3) should be read as *null with individually-robust exceptions*, not a feature census; gene-set enrichment
on large GO terms is enrichment-prone, so the recurrence of a *specific* set (Lysosome) matters more than any
single hit.

## Provenance

- `19_multilinear_stability.json` — per-layer growth curves (teacher / sqnorm+affine / linear+affine); one-at-a-time
  scans of `inv_s` and attention scale, both insufficient.
- `19b_multilinear_grid.json` — joint (attn_scale × inv_s) grid; no stable point at full attention strength;
  best (0.005, 0.95), all probe cells finite.
- `20_multilinear_distill.json` + `ckpt/multilinear.pt` — the exactly multilinear model: **2/5**, L11 0.912,
  3 non-finite steps, 1 controller firing, `Wo` ×17 growth to 8.5 % of original.
- `21_linear_sigma_control.json` + `ckpt/linear_sigma_control.pt` — matched σ-kept control: **2/5**, L11 0.883.
- `mlin2_diverged.log` — the lr 3e-4 divergence, kept as the evidence for the stability trap.
- `22_attn_denom_dispersion.json` — the attention denominator's dispersion (CV 0.40 vs sigma's 0.018) and the
  46 % output error of a per-head constant.
- `24_denom_decomposition.json` — variance decomposition: 71 % between-gene (capturable), 29 % within-gene
  (cell context, not capturable).
- `23_frozen_denom_distill.py` + `fden_diverged.log`, `fden_homotopy_failed.log` — the three freeze attempts,
  all divergent. No checkpoint is kept: none produced a usable model.
- `25_attn_gauge_robustness.json` — the denominator-gauge experiment: 48 real layer-11 residual tokens from 12
  cells, 4 gauges, exact autograd Hessians, top-6 eigen-subspace overlaps. Includes the bite control (the
  gauge changes the L11 attention output by 45–82 % and the residual by 4–17 %, so the invariance is real and
  not a no-op patch). Log `ag.log`.
- `26_bilinear_spectra.json` — the Dooms/Pearce eigendecomposition with a proper output-direction control
  (gene / channel / random u, matched norm), plus the paper's own truncation validation. Log `sp.log`.
- `27_gradual_prune.json` + `ckpt/pruned_stage{1..5}.pt` — the gradual-prune Pareto frontier (FFN-only,
  600 recovery steps/stage). Log `prune3.log`. `ckpt/pruned_stage5.pt` = 92 % pruned, eff-rank 57, L11 0.937.
- `28_hosvd.json` — HOSVD output-basis test (closed-form mode-1 Gram, no d^3 tensor). Log `ho.log`.
- `29_sae_features.json` + `ckpt/sae_L{0,5,11}.pt` — TopK SAEs (d=512->2048, k=32) trained on the pruned
  model's residual stream over 297,369 token positions; SAE-feature vs random output directions. Log `sae.log`.
- `30_grn_from_weights.json` — TRRUST test with co-expression-matched negatives + blocked-permutation null
  (1,743 pairs, 2,000-cell co-expression matrix). `30_grn_UNNORMALIZED_abundance_confounded.json` keeps the
  first, metric-confounded run. Logs `grn.log`, `grn2.log`.
- `31_grn_within_tf.json` — the within-TF control (55 TFs, targets vs same-TF co-expression-matched
  non-targets). Log `wtf.log`.
- `32_pretrain_scratch.json` + `ckpt/scratch_{bilinear,gelu}.pt` — from-scratch pretraining, 51,376 cells,
  12,000 steps, param-matched bilinear vs GELU arms. Log `pt.log`.
- `33_scratch_eval.json` — native-bilinear spectra + TRRUST (matched + within-TF). Log `ev.log`.
- `34_weight_features.json` + `34_weight_features_examples.md` — weight-based feature discovery: Q_u
  eigenvectors vs naive SVD(W1a), interpreted by top-activating cells against tissue/cell_type/2265 gene sets
  with a 200-random-direction null. Log `wf2.log`.
- Gate = `step0.run_gate`, thresholds `04_fidelity.PASS`, 300 held-out cells, identical across every arm above.
