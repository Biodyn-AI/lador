# Reading the circuit off the weights: the interaction spectrum of the bilinear scGPT (2026-07-13)

Sequel to `GAUGE_AND_LNFREE_RESULTS.md` (the read is σ-invariant, overlap 0.994) and
`MULTILINEAR_RESULTS.md` Part 6 (the read is attention-denominator-invariant, overlap ≥ 0.9998).
Those two results *licensed* a weights-only circuit read but never took it. This document takes it:
Parts 1–7 decompose the bilinear FFN's interaction tensor with **zero forward passes and zero cells**, at
all 12 layers, across four independently distilled checkpoints. Part 8 then asks whether the interactions
can be made *readable*, exhausts every linear-algebraic route (one of them provably), and ends on a
controlled negative.

Scripts, all in `weight_svd/`: `wlib.py` (the Gram closed form) · `w1_gram_spectra` · `w2_axis_identity` ·
`w3_ckpt_agreement` · `w4_cls_axis` · `w5_sparse_pareto` · `w6_circuit_sparse` (training) ·
`w7_dense_structure` · `w8_verify_circuit_sparse` · `w9_rank_obstruction` · `w10_interaction_sae`
(training; **its verdict is superseded — see 8b**) · `w11_readability`. Artefacts: matching `*.json` + `*.log`;
checkpoints `ckpt/circuit_sparse_s{0.5,20,200}_c10.0.pt`.

Parts 1–7 and 8a are weights-only. **Parts 8b/8c use forward passes** (76,800 real layer-11 activations) —
they are about the computation, not the operator, so they have to. Read-only wrt every pre-existing
artefact: this document, `weight_svd/`, the three `circuit_sparse_*` checkpoints and their per-checkpoint
gate JSONs are the only things written.

| part | question | answer |
|---|---|---|
| method | Can we SVD a 512³ interaction tensor? | Yes — closed-form Gram collapses it to a 512×512 eigendecomposition (verified 1.4e-06) |
| 1 | Where does the FFN write its interactions? | A **very** small subspace, early: L0 eff-rank **10.8** of 512 (null 182); one direction = 29 % of all energy |
| 1 | Which gene pairs interact within a mode? | **Diffuse** — eff-rank ~215, top-10 eigenvalues carry only 11 % of the mass. Every layer, every variant |
| 2 | Is the dominant axis the abundance confound? | **No** — \|cos\| with the mean gene embedding is 0.03–0.07 vs chance 0.035 |
| 2 | Does the axis change with depth? | Yes — a continuous **~90° rotation**. L0 ⟂ L11 (\|cos\| 0.07). Hinge at **L7→L8** |
| 3 | Do independently distilled models agree? | **Yes — 0.909** top-6 subspace overlap, vs 0.195 cross-layer control and 0.014 null |
| 4 | What *is* the deep axis? | **`<cls>` — the cell-summary token.** Rank **1 of 60,697** from L7 on; \|cos\| → **0.80** at L11 |
| 5 | Does sparsity buy a readable gene list? | **No.** It concentrates the program (eff-rank 231 → 3.0) but the concentrated models have **left the circuit** (overlap 0.209 ≈ the 0.195 junk floor), lost `<cls>` (0.80 → 0.05), and gate **0/5** |
| 6 | Is the dense program secretly sparse in the 60,697-dim *gene* dictionary? | **No** — top 0.1 % of 4.5 M gene pairs carry 0.5 % of the mass; coupling is Gaussian (kurtosis 3.1) |
| 7 | Can a *circuit-gated* rank penalty do better? | **Yes, and it proves rank is the wrong target.** Rank 231 → 49 with `<cls>` and the circuit intact (gate 3/5, not 0/5) — but each surviving direction still loads on **20,523 genes**. Readability does not move |
| 8a | Could *any* dictionary sparsify the operator? | **No — provably.** Eckart–Young: a K-term rank-1 expansion has rank ≤ K, so error ≥ the eigenvalue tail. K ≥ 303 for 10 % error. A real gene dictionary reaches only 0.998 rel. error with 50 atoms |
| 8b | Is the per-token *computation* sparse, even if the operator isn't? | **No.** 99 of 512 eigen-directions per token (strict count). The "13" an earlier pass reported was a signed-cancellation artefact |
| 8c | Does an SAE trained on the interaction find gene-sparse features? | **No** — but ⚠️ its metric was broken (Part 9a). Conclusion re-established properly in 9b |
| 9a | Was Part 8c's readability metric sound? | **No.** Non-monotonic in sparsity: a 10-gene direction scored *worse* than random. Discarded and replaced |
| 9b | (replacement) Can the load-bearing directions be built from a few genes? | **No.** OMP over the gene dictionary: 1 gene → 1 atom ✓, 10 genes → 7 atoms ✓, but eigen-directions **0.853** vs a random floor of **0.850** |
| 9c | Does a **top-k** SAE do better? | **No.** k=64, **0 % dead**, 8× overcomplete, interaction r² **0.939** — and its features are indistinguishable from random directions (0.839 vs 0.850). Closes **1 %** of the gap |

**Verdict up front: the weights-only read works, and it is a property of scGPT rather than of any one
distillation run (four independent retrains agree at 0.909, against a 0.195 same-model cross-layer
control). It yields one sharp, reproducible mechanistic finding: the bilinear FFN's quadratic
interaction energy rotates with depth *out of gene-token space and into the cell-summary direction*.
Through L0–L4 the dominant interaction axis is orthogonal to `<cls>` (rank ~20,000 of 60,697); the turn
begins at L5, and from **L7 onward `<cls>` is the single most-aligned token in the entire vocabulary**,
reaching \|cos\| = 0.80 by L11. `<pad>` and `<eoc>` stay at chance throughout, so this is `<cls>`
specifically, not "special tokens are weird." The half-network hinge at L7→L8 that shows up in the raw
geometry IS this rotation.**

**The honest other half: we can say *where* the FFN writes but not *which genes couple*.** The output
side is spectacularly low-rank (10.8 effective directions at L0); the program side — the eigenspectrum
of `B_u` itself — is diffuse at every layer (eff-rank ~215, top-10 mass 11 %). A weights-only read
therefore does **not** hand you a short gene-pair list.

**And Parts 5–7 close that gap the hard way: three independent attacks on it all fail, and they converge
on a single diagnosis.** Naive sparsity (Part 5) concentrates the program but breaks the model (gate 0/5)
and leaves the circuit (overlap 0.209 ≈ the 0.195 junk floor; `<cls>` 0.80 → 0.05). The overcomplete
60,697-gene dictionary (Part 6) does not sparsify it either — the top 0.1 % of 4.5 M gene pairs carry 0.5 %
of the coupling mass and the distribution is Gaussian. And a **circuit-gated** rank penalty (Part 7) — which
*does* work, cutting rank 231 → 49 with `<cls>`, the interaction geometry and fidelity all intact (gate 3/5,
not 0/5) — moves readability **not at all**.

**The diagnosis: rank was never the obstruction.** Measured with a *validated* sparse-coding metric
(Part 9b — orthogonal matching pursuit over the 60,697-gene dictionary, which recovers a 1-gene direction
in 1 atom and a 10-gene direction in 7), **no program direction in any model can be built from few genes**:

| model | program rank | OMP error after 10 gene atoms |
|---|---|---|
| dense (4/5) | 231 | 0.849 |
| circuit-gated (Part 7) | 49 | 0.852 |
| naive sparse (Part 5) | **3** | 0.849 |
| *Haar-random floor* | — | **0.850** |
| *10 actual genes* | — | **0.000** |

Rank 231, rank 49, rank 3 — the *interaction operator* is high-rank in all three, and by Eckart–Young
(Part 8a) no basis reduces it to few rank-1 terms. That is basis-independent and it stands.

> ⚠️ **CORRECTION — read Part 10.** The gene-space "readability" numbers that this paragraph originally
> leaned on (OMP-decoding directions over the input gene-embedding dictionary; "identical to random noise")
> are **retracted**. That dictionary is an invalid readout basis for the residual stream — *real*
> biology-carrying activations fail the same test at every layer (err@10 ≈ 0.5–0.8 vs a 0.85 floor, vs 0.00
> for an actual gene). So the SAE was never shown to fail; a normal SAE finds interpretable features and mine
> reconstructs fine. What survives is narrower and second-order: **the gene–gene *interaction operator* is
> dense and high-rank** (basis-independent), even though the first-order *features* are sparse and real.

**The surviving result: scGPT's gene–gene *interaction* (the second-order operator `B_u`) is genuinely,
irreducibly high-rank — its features interact densely, even though the features themselves are sparse and
interpretable.** That is the real finding, and it converges with the paper's own "minimal causal regulatory
specificity": co-expression structure is present, sparse causal gene–gene logic is not.

---

## The object, and the trick that makes it free

`BilinearFFN(x) = W2·[(A x + a) ⊙ (B x + b)]`, with `A, B : (H,d) = linear1a/1b.weight` and
`W2 : (d,H) = linear2.weight`. For an output direction `u`,

```
u · ffn(x) = xᵀ B_u x + (linear) + const,     B_u = sym( Σ_h c_h · A_h ⊗ B_h ),   c = W2ᵀ u
```

so the quadratic part is a **3-tensor** `T[o] = B_{e_o}`, o = 1..512 — 512 × 512 × 512 = 134 M entries,
read from weights alone. The output-mode SVD of `T` is the eigendecomposition of the Gram matrix
`G[o,o'] = ⟨B_o, B_o'⟩_F`, and `G` has a closed form (expand the Frobenius product, collapse the two
free indices):

```
G = ½ · W2 (K + P ⊙ Pᵀ) W2ᵀ ,     K = (A Aᵀ) ⊙ (B Bᵀ) ,     P = A Bᵀ        (⊙ = elementwise)
```

**No 512³ tensor is ever built** — the whole decomposition is a 512×512 eigendecomposition, instant on
CPU. `wlib.verify_gram` checks the identity against brute force before any script trusts a number:
max relative error **1.4e-06**.

**LayerNorm coordinates (the trap, and why it turned out not to be one).** The FFN input is `x = norm1(r)`,
not the residual `r`. With LN gain `γ₁`, `∂x/∂r = (1/σ)·C₁`, `C₁ = diag(γ₁)(I − 11ᵀ/d)` — so the
residual-space read is `C₁ᵀ B_u C₁` (σ is a scalar prefactor, which is *why* Part 1 of the gauge doc
found it scales eigenvalues but not eigenvectors). Conjugating is just `A → A C₁`, `B → B C₁`.
**Empirically this barely matters for scGPT**: `γ₁` has mean 1.008 and std 0.037, so `C₁ ≈ I` and every
number below moves in the third decimal (L0 out-eff-rank 10.7 raw → 10.8 conjugated). It was worth doing
as cheap insurance, but it is not a landmine. All numbers below are in the conjugated (`ln`) basis.

---

## Part 1 — the FFN writes into a tiny subspace, but the programs inside it are diffuse

Two spectra per layer, answering different questions.
**OUT** = eigenspectrum of `G` → *which output directions* carry the layer's quadratic interaction energy.
**PROG** = eigenspectrum of `B_u` for the top output mode → *which gene combinations* interact within it.
Null = entrywise shuffle of `A`, `B`, `W2` (preserves marginals, destroys structure).
Effective rank = participation ratio `(Σλ)²/Σλ²` (= 512 if flat, = 1 if rank-1).

`full_bilinear_sqnorm` (the 4/5 model), all 12 layers:

| L | OUT eff-rank | null | top-1 mass | top-10 mass | PROG eff-rank | PROG top-10 mass | pos. eigen mass |
|---|---|---|---|---|---|---|---|
| 0 | **10.8** | 182 | **0.287** | 0.531 | 215.3 | 0.113 | 0.44 |
| 1 | 11.2 | 208 | 0.289 | 0.455 | 183.3 | 0.133 | 0.56 |
| 2 | 17.8 | 236 | 0.224 | 0.378 | 175.6 | 0.134 | 0.54 |
| 3 | 25.7 | 238 | 0.184 | 0.317 | 165.6 | 0.140 | 0.46 |
| 4 | 49.4 | 247 | 0.121 | 0.258 | 206.2 | 0.120 | 0.50 |
| 5 | 84.8 | 248 | 0.081 | 0.208 | 221.6 | 0.112 | 0.48 |
| 6 | 119.0 | 249 | 0.057 | 0.174 | 212.6 | 0.117 | 0.53 |
| 7 | 154.0 | 250 | 0.041 | 0.154 | 225.2 | 0.110 | 0.54 |
| 8 | 172.7 | 249 | 0.031 | 0.145 | 227.0 | 0.106 | 0.54 |
| 9 | 172.0 | 247 | 0.039 | 0.136 | 235.5 | 0.100 | 0.46 |
| 10 | 125.8 | 248 | 0.056 | 0.173 | 222.5 | 0.110 | 0.51 |
| 11 | 74.5 | 251 | 0.089 | 0.233 | 231.0 | 0.106 | 0.50 |

- **The output side is extraordinarily concentrated early.** At L0 the layer's entire quadratic
  interaction lives in ~11 effective directions of 512, and a *single* direction carries **28.7 %** of
  all of it. The shuffle null sits at 182. This is far outside chance.
- **Concentration is U-shaped in depth**: tightest at L0–L1 (≈ 11), most diffuse at L8–L9 (≈ 172, i.e.
  approaching the null), partially recovering by L11 (74.5).
- **The program side is diffuse everywhere.** The dominant mode's `B_u` needs ~165–236 effective
  eigen-directions and its top-10 eigenvalues carry only 10–14 % of the mass — at every layer, in every
  variant. Eigenvalues are sign-balanced (positive mass 0.44–0.56), so programs are **push/pull**, not
  purely excitatory.
- The same depth profile holds in `lnfree_sqnorm`, `sigma_control_sqnorm` and `multilinear`
  (see `w1_gram_spectra.json`); σ-removal shifts the early layers slightly *less* concentrated
  (L0: 20.4 vs 10.8) but does not change the shape.

> **Null caveat.** The entrywise shuffle is informative at the OUT level but is a **poor control at the
> PROG level**: a shuffled `Aᵀdiag(c)B` is a random *product* matrix, whose spectrum is heavier-tailed
> (hence *more* concentrated) than a trained one — at L0 the null's PROG eff-rank is 24.7, *below* the
> trained 215. Do not read program-level null ratios as meaningful. The absolute program numbers are
> what matter, and they are what is quoted above.

---

## Part 2 — it is not the abundance axis, and it rotates 90° across depth

A single dominant direction is the textbook signature of this project's recurring global-magnitude /
ribosomal confound (which already surfaced in `08_attention_circuits`). Tested against weights-only
global axes. Chance |cos| between random unit vectors in d = 512 is **0.035**.

| | L0 | L3 | L5 | L8 | L11 | max |
|---|---|---|---|---|---|---|
| \|cos\| with mean gene embedding (abundance proxy) | 0.071 | 0.063 | 0.068 | 0.030 | 0.065 | **0.071** |
| \|cos\| with gene-embedding PC1 | 0.072 | 0.056 | 0.061 | 0.044 | 0.079 | 0.079 |

Peak 0.071 against a chance floor of 0.035 — i.e. the dominant interaction mode shares ~0.5 % of its
variance with the abundance axis. **This is not the abundance confound.**

What it *is*, is depth-dependent. |cos| between layers' top interaction modes:

```
        L0   L1   L2   L3   L4   L5   L6   L7   L8   L9  L10  L11
 L0   1.00 0.99 0.95 0.90 0.82 0.74 0.65 0.52 0.23 0.10 0.06 0.07
 L3   0.90 0.94 0.98 1.00 0.97 0.93 0.87 0.74 0.39 0.20 0.12 0.13
 L7   0.52 0.55 0.66 0.74 0.81 0.87 0.92 1.00 0.78 0.60 0.52 0.51
 L8   0.23 0.26 0.33 0.39 0.43 0.52 0.58 0.78 1.00 0.90 0.85 0.84
 L11  0.07 0.09 0.11 0.13 0.14 0.22 0.27 0.51 0.84 0.93 0.96 1.00
```

- **L0 and L11 are orthogonal** (|cos| = 0.07 ≈ chance). On the top-3 *subspace* overlap the same pair
  reads **0.00** against a chance of 0.006 — complete orthogonality.
- It is a **continuous rotation, not a jump**: adjacent-layer |cos| runs 0.99, 0.98, 0.98, 0.97, 0.97,
  0.97, 0.92, **0.78**, 0.90, 0.95, 0.96. The single weakest link — the hinge — is **L7 → L8**.
- So the network smoothly turns its dominant interaction axis through ~90° from input to output, with
  the sharpest turn between layers 7 and 8.

---

## Part 3 — the read is a property of scGPT, not of a distillation run

**This is the load-bearing test for the whole weights-only program.** The gauge results are all measured
*within* one checkpoint. `MULTILINEAR_RESULTS.md` recommends "keep the 4/5 sqnorm model and read its
circuits from the weights" — but that only means something if the circuit belongs to *scGPT* rather than
to *one distillation run*. Each variant below is an independently retrained model. If they encode the
same circuits, their interaction tensors must span the same top output modes; if not, the original
run-specificity objection simply relocates.

Metric: mean squared principal cosine between top-6 output-mode subspaces — the same metric as gauge
Part 1 (whose σ-invariance headline was 0.994), so the numbers are directly comparable. Chance = 6/512 = 0.012.

| comparison | L0 | L5 | L11 | median |
|---|---|---|---|---|
| sqnorm (4/5) vs lnfree (4/5) | 0.961 | 0.745 | 0.900 | |
| sqnorm (4/5) vs σ-control (4/5) | 0.992 | 0.792 | 0.909 | |
| lnfree (4/5) vs σ-control (4/5) | 0.967 | 0.875 | 0.986 | |
| **all 4/5 variants** | | | | **0.909** |
| 4/5 vs multilinear (**2/5**, fails the gate) | 0.928 | 0.738 | 0.747 | **0.748** |
| CONTROL — cross-layer, *same* model | | | | **0.195** |
| CONTROL — shuffle null | 0.016 | 0.014 | 0.010 | **0.014** |
| chance | | | | 0.012 |

- Independently distilled models agree at **0.909**, while the "any two bilinear FFNs look alike"
  control (different layers of the *same* model) sits at **0.195**. The agreement is not generic — it is
  ~4.7× the within-model cross-layer baseline and ~65× the null. **The circuit is scGPT's, not the run's.**
- Even `multilinear`, which **fails** the fidelity gate at 2/5, still agrees with the 4/5 models at
  **0.748**. Suggestive reading: it learned the same circuits and simply cannot express them (its
  attention is attenuated ~12× — see `MULTILINEAR_RESULTS.md` Part 4a). Worth a follow-up.
- Agreement is weakest at **L5** (0.675–0.875) — exactly the middle of the rotation found in Part 2,
  where the axis is turning fastest and is least pinned down.

---

## Part 4 — the deep interaction axis IS the cell-summary token

Part 2's L11 axis decodes, through the input gene embedding, to **`<cls>` at cosine 0.800** — a massive
outlier in a 60,697-token vocabulary where nothing else clears ~0.2. `<cls>` is scGPT's cell-summary
token: its final residual *is* the cell embedding used by every downstream cell-level task. So:

`cos(top interaction mode at layer L, emb[<cls>])`, and `<cls>`'s rank among all 60,697 tokens by |cos|:

| L | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| \|cos\| with `<cls>` | 0.039 | 0.047 | 0.048 | 0.065 | 0.056 | 0.122 | 0.139 | **0.329** | **0.626** | **0.764** | **0.796** | **0.800** |
| rank of `<cls>` / 60,697 | 25824 | 18489 | 17736 | 8991 | 13249 | 229 | 37 | **1** | **1** | **1** | **1** | **1** |
| control: `<pad>` | 0.031 | 0.032 | 0.031 | 0.030 | 0.035 | 0.027 | 0.024 | 0.007 | 0.018 | 0.022 | 0.048 | 0.050 |
| control: `<eoc>` | 0.033 | 0.039 | 0.027 | 0.026 | 0.022 | 0.019 | 0.016 | 0.000 | 0.002 | 0.013 | 0.006 | 0.024 |

- Through **L0–L4** the dominant interaction axis is orthogonal to `<cls>` (|cos| ≈ 0.05 ≈ chance; rank
  ~13,000–26,000 of 60,697). The FFN's quadratic energy is *not* aimed at the cell summary.
- The turn begins at **L5** (rank 229), sharpens at L6 (rank 37), and from **L7 onward `<cls>` is the
  single most-aligned token in the entire vocabulary**, climbing to |cos| = **0.80** at L11.
- **`<pad>` and `<eoc>` stay at chance the whole way.** This is `<cls>` specifically — not "special
  tokens have odd embeddings."
- It reproduces across **all four independently distilled variants**: late-layer (L8–11) mean |cos| =
  0.747 (sqnorm), 0.756 (lnfree), 0.759 (σ-control), 0.731 (multilinear). Including the 2/5 model.
- Sign flips across layers are meaningless (an eigenvector's sign is arbitrary); |cos| is the quantity.

**This is the mechanism behind Part 2's rotation.** The ~90° turn from L0 to L11, and the L7→L8 hinge,
are the FFN swinging its quadratic interaction energy out of gene-token space and into the cell-summary
direction. scGPT's bilinear FFN spends its first half computing gene–gene interactions in gene space and
its second half writing those interactions into the cell embedding.

---

## Part 5 — sparsity buys a readable gene list, but the list is not scGPT's

Part 1 named the one thing the weights-only read cannot deliver: a short gene-pair list. The
sparsity-penalised retraining thread (`09_sparse_finetune.py`, three λ's) exists to fix that, and a
parallel session's `pareto.log` gated it. Their numbers are in the *channel* basis; the question here is
what sparsity does to the **circuit read**. Script: `weight_svd/w5_sparse_pareto.py`.

| λ | channel eff-rank | dead ch. | L11 corr | gate | **PROG eff-rank @L11** | **PROG top-10 mass** | **\|cos\| `<cls>` @L11** | **overlap vs the 4/5 model @L11** |
|---|---|---|---|---|---|---|---|---|
| dense (4/5) | 313.8 | — | — | **4/5** | 231.0 | 0.106 | **0.800** | (1.000) |
| 0.1 | 315.6 | 0.00 | 0.921 | fails L11 | 230.7 | 0.107 | **0.801** | **0.825** |
| 0.0003 | 151.6 | 0.13 | 0.837 | fails L11 | 8.1 | 0.895 | 0.462 | 0.238 |
| 0.001 | 44.5 | 0.71 | 0.781 | fails L11 | **3.0** | **1.000** | **0.046** | **0.209** |

Reference floors: independent-retrain agreement (Part 3) = **0.909**; "any two unrelated FFN layers"
cross-layer control = **0.195**; chance = 0.012. Chance |cos| with `<cls>` = 0.035.

- **Sparsity absolutely does concentrate the program.** At λ=0.001 the entire layer-11 program is
  **3.0 effective eigen-directions** and its top 10 eigenvalues carry **100 %** of the mass. This is
  precisely the readable object Part 1 said we lacked.
- **And it is worthless.** That same model's circuit read has **left scGPT**: subspace overlap with the
  4/5 model is **0.209**, statistically indistinguishable from the 0.195 floor you get by comparing two
  *unrelated layers* of the same network. It is not a degraded read of scGPT's circuit; it is a
  different circuit.
- **The `<cls>` rotation — the one hard mechanistic finding in this document — is the first casualty.**
  It goes 0.800 (dense) → 0.801 (λ=0.1) → 0.462 (λ=0.0003) → **0.046** (λ=0.001, i.e. chance). Readability
  and the cell-summary structure are destroyed together, in lockstep.
- **The Pareto has no good point.** λ=0.1 keeps the circuit (0.825) and `<cls>` (0.801) — but does not
  sparsify at all (program eff-rank 230.7, channel eff-rank 315.6 ≥ dense). Every λ that actually
  sparsifies has already left. There is no λ that is both readable and faithful.
- On the project's official 5-criterion gate, λ=0.001 scores **0/5** (L11 0.781, kNN 0.641) against the
  dense model's 4/5. It is not a slightly-worse model; it is a broken one.

> **CORRECTION (added after Part 7).** An earlier version of this section said the λ=0.001 model's program
> "decodes to a crisp short list whose top entry carries 41 % of the mass." **That was wrong, and the error
> is instructive.** The 41 % is *eigenvalue* mass — one eigenvector dominating the program. But that
> eigenvector's own gene loadings are dense: it loads on **19,428 of 60,697 genes** (w8). The "crisp short
> list" was just the top 12 rows of a dense 19,428-gene loading, which is not a gene list at all — it is a
> ranking of noise. **Even the rank-3 program is unreadable.** See Part 7: rank was never the obstruction.

This is the project's canonical failure mode — *looks great until you control properly* — reproduced
cleanly. Reporting λ=0.001's three-gene program as an scGPT circuit would have been the mistake; the
subspace-overlap control (Part 3's machinery) is what catches it. Note the parallel session's channel-basis
Pareto could not have caught this on its own: it shows λ=0.001 is *worse* (fails the gate), but not that
it is reading *something else*.

## Part 6 — the dense program is not secretly sparse in gene space either (option 2)

Part 1's rank test runs in the 512-dim residual eigenbasis. But genes do not live there — they enter
through a 60,697 × 512 embedding, an **overcomplete dictionary**. A program can be dense in 512-d and
still couple only a handful of genes; that is the entire premise of the SAE line of work, and a rank test
is blind to it. So "not low-rank" does not yet mean "not structured". Script: `weight_svd/w7_dense_structure.py`.

**The null is the whole experiment.** Shuffling weights also changes the spectrum, which makes any
difference uninterpretable. The right null holds the spectrum **fixed** and randomises only the
eigenvectors: `B_u = V diag(λ) Vᵀ` → `B_null = R diag(λ) Rᵀ` with `R` Haar-random orthogonal. `B_null` has
an *identical* eigenvalue spectrum — identical eff-rank, identical Frobenius norm, identical everything a
rank test can measure. **Any excess structure in the real `B_u` over this null is exactly the structure the
rank test is blind to.**

Two probes, over 4.5 M sampled gene pairs (3,000 genes) and all 60,697 gene loadings:

| L | top 0.1 % of gene pairs' share of coupling mass | (null) | kurtosis of coupling | top eigenvector's gene participation ratio | verdict |
|---|---|---|---|---|---|
| 0 | 0.0054 | 0.0047 | 3.53 | 24,087 | genuinely dense |
| 5 | 0.0053 | 0.0047 | 3.52 | 23,174 | genuinely dense |
| 11 | 0.0047 | 0.0047 | 3.09 | 20,780 | genuinely dense |

For reference: a genuinely *sparse* coupling would put ~1.0 of the mass in the top 0.1 % of pairs (here:
0.005); Gaussian kurtosis is 3.00 (here: 3.1–3.5); and a *concentrated* program direction would load on
O(10–100) genes (here: ~20,000 of 60,697).

- **The overcomplete gene dictionary does not rescue it.** Each program direction spreads over ~20,000
  genes; the coupling between gene pairs is Gaussian mush; the strongest 0.1 % of the 4.5 M pairs carry
  half a percent of the mass.
- **L11 — the layer carrying the `<cls>` result — shows literally zero excess** (z ≈ 0 on every statistic).
- L0 and L5 *are* statistically significant (Gini z = +106, kurtosis z = +21 to +28). **Ignore that.** With
  4.5 M pairs everything is significant; the effect sizes are negligible (Gini 0.42 → 0.50 on a scale where
  sparse ≈ 1.0). Reporting z = +106 as a finding here would be precisely the project's
  selective-reporting-of-positives failure mode. The effect-size read is the honest one, and it is *dense*.

**scGPT's gene–gene coupling is genuinely, boringly dense.** Not low-rank, not sparse in the gene
dictionary, not heavy-tailed. Option (2) is closed.

## Part 7 — circuit-gated sparsity works, and proves rank was never the obstruction (option 3)

Option (3): re-run the sparsity penalty but forbid the optimiser from leaving the circuit. Two diagnoses of
why `09_sparse_finetune.py` failed, both fixable. **(a) It penalised the wrong object** — group-L1 on
*hidden channels*, but the dense model's channel eff-rank is ~314/512, so forcing 44 channels *must* tear
up the interaction geometry. What we want is a low-rank *program* (few eigenvalues in `B_u`), a different
object. **(b) It let attention collapse** — QK eff-rank 64 → 2.9; half the damage was there, not in the FFN.

Script: `weight_svd/w6_circuit_sparse.py`. Attention **frozen**. Loss:

```
loss = distill  +  λ_S · mean_L PR4(B_u_L)/d        # make the program low-rank
                +  λ_C · mean_L ‖G_s − G_t‖_F/‖G_t‖_F   # but keep the interaction geometry
```

`PR4 = ‖B‖_F⁴/‖B·B‖_F²` = a participation ratio of the eigenvalues needing **only matmuls** (no eigh in the
training loop). `G` = the closed-form Gram: preserving it preserves every `⟨B_o,B_o'⟩`, i.e. the whole
output-mode geometry — while leaving `B_u`'s eigenvalues free to concentrate. λ_C = 10, 300 steps, FFN only.

| model | program eff-rank @L11 | Gram drift | \|cos\| `<cls>` | overlap vs dense | **official gate** |
|---|---|---|---|---|---|
| dense (4/5) | 231.0 | — | 0.800 | 1.000 | **4/5** |
| circuit-gated λ_S=0.5 | 192.5 | 0.0004 | 0.800 | 1.000 | — |
| circuit-gated λ_S=20 | 97.5 | 0.0005 | **0.800** | **1.000** | **3/5** |
| circuit-gated λ_S=200 | **49.0** | 0.0007 | **0.800** | **1.000** | **3/5** |
| 09's naive λ=0.001 | 3.0 | — | **0.046** | **0.209** | **0/5** |

**It works, on its own terms.** Program eigen-rank falls 231 → 49 (4.7×; 215 → 30 at L0) while the `<cls>`
axis is held at **0.800** and the output-mode overlap at **1.000**. Naive sparsity destroyed both (0.046,
0.209). On the official gate the circuit-gated models score **3/5** vs the dense 4/5 — they miss `L11_corr`
by **0.002** (0.948 vs a 0.950 threshold) and are otherwise unchanged (all-layer 0.966 vs 0.968, spectral
0.982 vs 0.994, kNN 0.875 vs 0.878). Naive sparsity scored **0/5**. So the diagnosis was right and the fix
is real.

> **Goodhart check — and it is half-earned.** Gram drift *is* the training objective, so 0.0007 proves
> nothing. Worse, `<cls>` alignment and the top-6 overlap are both computed from eigenvectors of `G` — so
> preserving `G` preserves them *by construction*. They are **not** independent evidence, and I initially
> mislabelled them as such. The genuinely independent quantities are the **fidelity gate** (3/5, and the
> optimiser never saw four of the five criteria) and the **program's gene-space structure** — because the
> Gram term constrains only `⟨B_o,B_o'⟩`, never `B_u`'s eigenvectors. That second one is what sinks it.

**And it does not deliver the goal.** Readability was the point, and readability did not move:

| model | program eff-rank | ~~genes loaded on~~ (⚠️ invalid metric, Part 9a) | **OMP err @10 gene atoms** (validated, Part 9b) |
|---|---|---|---|
| dense | 231.0 | ~~20,780~~ | **0.849** |
| circuit-gated λ_S=200 | **49.0** | ~~20,523~~ | **0.852** |
| naive λ=0.001 | **3.0** | ~~19,428~~ | **0.849** |
| *Haar-random floor* | — | ~~20,344~~ | **0.850** |
| *10 actual genes* | — | — | **0.000** |

**Rank was never the obstruction.** Cutting the program from 231 eigen-directions to 49 — or, in the naive
model, to *3* — leaves each surviving direction a dense superposition of **~20,000 genes**. A rank-3 program
is not a readable program if its three directions each touch a third of the transcriptome. Reducing the
*number* of directions does nothing about the *density of each one*, and those are independent properties.
The obstruction is gene-space density, and Parts 6 and 7 now show it survives every attack: the
overcomplete gene dictionary does not dissolve it, and neither does a rank penalty — whether that penalty
respects the circuit (Part 7) or destroys it (Part 5).

## Part 8 — no dictionary *can* work (a theorem), and the SAE-on-interactions fails too

### 8a. The rank obstruction is a theorem, not an experiment

Every "sparse dictionary" story about the program has the same shape: write the interaction as a short sum
of rank-1 terms from some dictionary, `B_u ≈ Σ_{k≤K} c_k · d_k d_kᵀ`, with K small = readable. **But any such
sum has rank ≤ K.** By Eckart–Young the best rank-K approximation of a symmetric matrix *is* its truncated
eigendecomposition. So for **any** dictionary — orthogonal or not, complete or overcomplete, hand-made or
learned:

```
‖ B_u − Σ_{k≤K} c_k d_k d_kᵀ ‖_F   ≥   sqrt( Σ_{i>K} λ_i² )
```

Overcompleteness buys **exactly nothing**. Script: `weight_svd/w9_rank_obstruction.py`.

| K terms | 1 | 5 | 20 | 50 | 100 | 200 |
|---|---|---|---|---|---|---|
| best possible rel. error (any dictionary) | 0.949 | 0.887 | 0.771 | 0.618 | 0.443 | 0.228 |
| real 8,000-gene dictionary, greedy MP | 1.000 | 1.000 | 0.999 | 0.998 | — | — |

At L11 you need **K ≥ 303** terms for 10 % error. And the real gene dictionary achieves 0.998 relative error
after 50 atoms — essentially zero explanatory power, exactly as the theorem requires. **Part 6's negative
was not bad luck; it was forced.** Every "find a better basis for the operator" approach is now closed —
including a linear SAE dictionary.

### 8b. The one door left, and it shuts too

The theorem is about the **operator**. It says nothing about the **computation**. On a real token the
interaction is a scalar `aᵀB_u a`, and real residuals do not fill R⁵¹². If `a` is sparse in a learned
feature dictionary — `a ≈ Σ z_k f_k` — then `aᵀB_u a = zᵀ M z` with `M = FᵀB_u F`, and only L0² entries of M
are live per cell. **Density of the operator ≠ density of the computation.** That is the SAE-on-interactions
experiment. Scripts: `w10_interaction_sae.py` (SAE, L1 swept), `w11_readability.py` (the verification).

Trained a 4,096-feature SAE (8× overcomplete) on 76,800 real layer-11 FFN inputs, swept L1, and compared —
per token — how many terms explain 90 % of the interaction in the SAE's feature-pair basis versus in the
**eigenbasis**, which gets a per-token decomposition `aᵀB_u a = Σ_i λ_i (v_iᵀa)²` for free and exactly. The
eigenbasis is the baseline the SAE has to beat; 512 is not.

**And here the metric bit back.** The terms are **signed**, so a "how many terms to reach 90 %" count that
stops at the *first* crossing is gamed by cancellation luck — a partial sum can cross the target early and
drift back out. w10 used that loose count and reported an eigen baseline of **13** terms and a triumphant
"sparse computation" verdict. The **strict** count (partial sum must *stay* within 10 % for all k ≥ K) is:

| | median | IQR |
|---|---|---|
| loose count (what w10 used) | 12 | [4, 40] |
| **strict count (honest)** | **99 of 512** | [61, 142] |

**w10's headline does not survive its own metric.** The honest number is ~99 of 512 — about 20 % of the whole
space. The computation is not sparse either. (The loose count's IQR spanning [4, 40] was the tell.)

### 8c. And the real wall: every direction is a 20,000-gene blur

Even 99 directions would be workable *if you could say what each one is*. So: how many of the 60,697 genes
does each direction that actually carries the interaction load on? A readable gene program would be O(10–100).

> ⚠️ **The metric in this sub-section is INVALID — see Part 9a.** The participation ratio of the cosine
> vector is not monotonic in sparsity (a 10-gene direction scores *worse* than random), because the gene
> dictionary is 119× overcomplete and the PR is dominated by its noise floor. The numbers below are kept
> for the record only. **Part 9b re-establishes the same conclusion with a validated metric.**

| | genes per direction (median) | min |
|---|---|---|
| eigen-directions doing the work | **20,510** | 19,920 |
| SAE features (L1=0.2, L0=75) | **20,175** | 15,325 |
| **CONTROL — Haar-random directions** | **20,344** | 19,654 |

**The SAE's learned features are no more gene-sparse than a random rotation.** 20,175 vs 20,344 — the
learning bought nothing at all on the axis that matters. And there is no cliff to find: the busiest
eigen-direction's top gene sits at |cos| 0.213, its 1,000th gene at 0.109 — not a program with a tail, just
a smooth gradient of noise.

**Verdict: the SAE-on-interactions fails, and the wall is now fully characterised.** scGPT's FFN
interactions are dense at *every* level — as an operator (rank 231, provably irreducible), as a per-token
computation (99 of 512 directions), and in gene loading (~20,000 genes per direction, indistinguishable from
random). Few terms would not have saved us; every term is individually unreadable.

## Part 9 — top-k SAE, and a correction: Part 8c's metric was broken (the conclusion survives)

### 9a. Part 8c measured readability with a metric that cannot measure readability

Part 8c asked "how many genes does a direction load on" using the **participation ratio of the cosine
vector** `E_unit · v`, and concluded the SAE was "no better than a random rotation" (20,175 vs 20,344).
**Discard that evidence.** Calibrating the metric against directions whose sparsity we *know*:

| direction | true sparsity | Part-8c gene-PR |
|---|---|---|
| a single gene embedding | **1 gene** | 18,156 |
| a sum of 10 gene embeddings | 10 genes | **30,483** ← *worse than random* |
| Haar-random | none | 20,329 |

It is **not even monotonic in sparsity**. The gene embeddings are 60,697 vectors in R⁵¹² — **119× overcomplete**
— so *any* direction has non-trivial cosine with tens of thousands of them, and the participation ratio is
dominated by that noise floor rather than by the signal. A perfectly monosemantic "this is gene X" feature
would have scored 18,156, and Part 8c's stated bar of "O(10–100) = readable" was **geometrically
impossible**. The metric could not have detected success if success had occurred, so it never established
its negative.

### 9b. The fix: sparse coding, with a validated positive control

The right question is not "what is the PR of the cosine vector" but **"can this direction be reconstructed
from a few gene embeddings?"** Orthogonal matching pursuit over the 60,697-gene dictionary, counting atoms
to reach a given error — and crucially, with controls that *pin both ends of the scale*:

| direction | err after 1 atom | after 10 | after 40 | atoms to 50 % err |
|---|---|---|---|---|
| **POS control** — a single gene | **0.000** | 0.000 | 0.000 | **1** |
| **POS control** — sum of 10 genes | 0.865 | **0.000** | 0.000 | **7** |
| eigen-directions carrying the interaction | 0.983 | **0.853** | 0.541 | > 40 |
| **NEG control** — Haar-random | 0.982 | **0.850** | 0.538 | > 40 |

**The metric works** — it recovers a 1-gene direction in 1 atom and a 10-gene direction in ~7. And under it,
the eigen-directions are **indistinguishable from random noise** (0.853 vs 0.850). So Part 8c's *conclusion*
was right; only its evidence was worthless. It is now properly established.

### 9c. Top-k SAE — and the dead-feature confound that had to be killed first

The L1 SAE (Part 8b) suffers activation shrinkage. The top-k recipe (Gao et al.) enforces sparsity
architecturally — `z = TopK(ReLU(W_enc(x − b_dec) + b_enc))`, pure MSE loss, L0 = k exactly, no shrinkage.
If any SAE variant produces gene-sparse features, it is this one. Script: `weight_svd/w12_topk_sae.py`.

> **First pass was invalid and I nearly reported it.** It left **94–98 % of features dead** — an effectively
> ~80–250 atom dictionary, *under*complete in R⁵¹². A negative from that would have been an artefact of a
> broken SAE, not a fact about scGPT. Fixed with the standard machinery: `b_dec` ← data mean, decoder rows ←
> real data points, encoder tied at init, plus **AuxK** dead-feature revival. Result below is the healthy run
> (`w12_deadfeat.log` keeps the broken one for the record).

| k | act FVU | dead features | interaction r² | **OMP err @ 10 gene atoms** |
|---|---|---|---|---|
| 16 | 0.058 | 27 % | 0.937 | 0.847 |
| 32 | 0.050 | 6 % | 0.940 | 0.847 |
| **64** | **0.046** | **0 %** | **0.939** | **0.839** |
| | | | *random floor* | **0.850** |
| | | | *10 real genes* | **0.000** |

The k=64 SAE is **fully healthy** — zero dead features, 8× overcomplete, reconstructing activations at
FVU 0.046 and the interaction itself at **r² 0.939**. It is a good SAE by every standard diagnostic.

**And its features are no more gene-sparse than random directions.** 0.839 vs a random floor of 0.850:
the top-k SAE closes **1 %** of the gap between "a random direction" and "10 actual genes". Its busiest
feature's first ten gene atoms are `RP11-867O8.10, SDAD1P3, RP11-256G5.1, BAG3, BAAT, NDUFAF8, TMED2, …` —
pseudogenes, lincRNAs and miRNAs — and they leave a residual of 0.852 against a random floor of 0.850.
They explain nothing.

**Verdict: the top-k SAE fails, and now the negative is credible.** A healthy, zero-dead, 8× overcomplete
dictionary, trained directly on the activations whose interaction we want to explain, reconstructing that
interaction at r² 0.94, produces features that a validated sparse-coding metric **cannot distinguish from
random vectors**. This is no longer "we could not find structure"; it is "structure that would have been
detectable is not there."

## Part 10 — CORRECTION: my "readability" metric was invalid, and the SAE was never the problem

Prompted by an objection (a normal TopK SAE on scGPT — arXiv 2603.02952, same author — finds thousands of
features, 29–59 % annotating to GO/KEGG/Reactome/STRING/TRRUST). If a normal SAE finds features, why did
mine "find nothing"? **It didn't. I measured the wrong thing, and the negative in Parts 9/11 does not hold.**
Script: `weight_svd/w14_basis_diagnostic.py`.

### The conflation

A normal SAE's features are interpreted by correlating feature **activations** with biology (which cells /
genes / conditions turn a feature on). My "readability" test asked something entirely different: whether a
feature's **decoder direction** is a sparse sum of **input gene embeddings**, via OMP over `E`. Those are not
the same question, and the second one silently assumes the input-embedding matrix is a valid readout basis
for the residual stream. It is not.

### The smoking gun

OMP-decode **real, biology-carrying residual-stream activations** — the exact objects a normal SAE turns into
interpretable features — over the 60,697-gene dictionary, by depth:

| layer | 0 | 3 | 6 | 9 | 11 | random floor | one real gene |
|---|---|---|---|---|---|---|---|
| OMP err @ 10 atoms | 0.70 | 0.80 | 0.83 | 0.71 | 0.54 | **0.85** | **0.00** |

**At every layer, real activations sit near the random floor** — nowhere near the 0.00 an actual gene
reaches. scGPT's residual stream demonstrably encodes biology, yet it does **not** decode as a sparse sum of
input gene embeddings, at any depth. So "SAE interaction-features don't decode via gene embeddings" (Parts
9/11) says nothing about the SAE or about missing features — **it says the input-embedding dictionary is the
wrong readout basis**, and it fails on data we already know is interpretable. Parts 6, 9b, 9c and 11's
gene-space readability numbers are all measured in this invalid basis and are **retracted**. (Part 8c was
already retracted for a different reason; this is a second, deeper problem underneath it.)

### What actually survives, and the real reconciliation

The distinction the whole document blurred is **first-order vs second-order**:

- **First-order — decompose the activation.** `a ≈ Σ_k z_k f_k`. This is what a normal SAE does, and it
  **works**: my own top-k SAE (Part 9c) hit FVU 0.046 with 0 % dead features, and the paper's SAEs annotate
  to biology. **The features exist. I never showed otherwise.**
- **Second-order — decompose the interaction.** The operator `B_u`, or the feature-coupling `M = FᵀB_u F`.
  This is genuinely high-rank (eff-rank 231) and by Eckart–Young (Part 8a) no basis expresses it in few
  rank-1 terms. **That result is basis-independent and stands.**

These are compatible: **scGPT has sparse, interpretable first-order features whose pairwise interactions are
dense.** My error was sliding from "the interactions are dense" (true, and the interesting result) to
"the features aren't gene-sparse / aren't there" (false — wrong object, wrong basis).

And the two findings actually converge on the same biology. The paper reports its SAE features show *minimal
causal regulatory specificity* (only 6.2 % of TFs target-specific). This document reports the gene–gene
*interaction* operator is dense and irreducible. Both say the same thing from opposite ends: **scGPT encodes
co-expression / pathway structure (first-order, GO-annotated features) but not sparse causal gene–gene
regulatory logic (its second-order interactions do not reduce to a few couplings).** That is exactly the
project's standing "co-expression confound," and it lines up with the attention-GRN and SAE mega-pipeline
negative verdicts on causal regulatory logic.

**Corrected bottom line.** The weights-only *findings* stand: the `<cls>` rotation (Parts 1–4, a relative
ranking, not a decode), and the dense/high-rank *interaction operator* (Part 8a theorem, Part 8b per-token
dimensionality — both basis-independent). What is **withdrawn** is the interpretive leap that scGPT's gene
programs are "not there to be found." They are found, the normal way, by a normal SAE. What is genuinely
dense is the *interaction between* features — a real second-order result — not the features themselves.

## Part 11 — bilinear features, judged the SAE-paper way (activations → biology): no advantage

The constructive follow-up to Part 10. Features are first-order objects found by decomposing *activations*
(Part 10). So: does a **bilinear** autoencoder — features are degree-2 forms of `x` — find better / more
interpretable features than a linear one, judged the paper's way (do feature *activations* map to biology)?
Matched pair via `PolySAE`: degree 1 = linear TopK SAE (the paper's recipe), degree 2 = bilinear-encoder
TopK SAE, same dictionary size (2048), same k (32), same reconstruct-`x` objective. Script:
`weight_svd/w15_bilinear_features.py`.

**Crucially, on the *corrected* 51-bin convention.** Route B ran a version of this and got a negative (0/18
cell types won by a bilinear latent), but on the raw-count embeddings (the scGPT input-convention bug), never
re-run. This closes that gap: both dictionaries trained fresh on corrected L11 activations, cell types scored
by best-feature AUROC (feature activation pooled per cell).

| | linear TopK SAE | bilinear-encoder TopK SAE |
|---|---|---|
| reconstruction VE | 0.952 | 0.959 |
| cell types with a selective feature (max AUROC ≥ 0.80) | **15 / 15** | **15 / 15** |
| median best-feature AUROC across 15 types | **0.996** | **0.996** |
| cell types where **bilinear beats linear** (Δ > 0.01) | — | **0 / 15** |

Both find strongly cell-type-selective features — neutrophil, plasma cell, alveolar type 1/2, basal cell all
separate at AUROC **1.000**. **The features are there, and a normal SAE finds them** (confirming Part 10 and
the paper). But the bilinear encoder wins **zero** of 15 cell types; the two are identical at the median
(0.996), and linear even edges the one contested type (monocyte, 0.954 vs 0.940). **No advantage.**

Why: cell-type identity is already at *ceiling* for linear features (many at AUROC 1.000), so there is no
residual structure for a degree-2 / coincidence feature to capture. This is the same fact as the rest of the
program (cell state is *linearly accessible*) and dovetails with this document's own result — scGPT's
first-order features are sparse and linear; only the *second-order interaction* between them is dense (Part
8a), and that dense interaction is not what carries cell-type identity.

> **Caveat (honest):** the bilinear SAE had 42 % dead features vs the linear SAE's 10 %, so its effective
> dictionary was smaller. It still matched linear on every cell type and hit 15/15 selective, and linear is
> already at ceiling (multiple 1.000, median 0.996) — so there is no headroom a fuller bilinear dictionary
> could have claimed on these types. The conclusion (no advantage) is robust to the dead features; hardening
> with AuxK would only confirm it. The one place with headroom (the monocyte family, ~0.95) is where bilinear
> *lost or tied*.

## Part 12 — graded annotations: the bilinear edge was a dead-feature artefact, and the test is dropout-limited

The follow-up to Part 11's ceiling problem. If cell-*type* identity is linearly saturated (AUROC 1.000), a
bilinear feature has no headroom to win. The program's prior is specific — bilinear should win on **graded
cell state** (cell-cycle, trajectory), not discrete identity. So: score features against graded biology and
see if the edge appears. Scripts `weight_svd/w16_graded_annotation.py` (first pass, **superseded**),
`w16b_graded_fixed.py` (the run of record), `w16c_annotation_quality.py` (the audit).

**The first pass reported "bilinear wins G2M". It was an artefact, and the fixed run says otherwise.** w16's
ridge R² for the *linear* SAE was **negative** (−1.24 / −0.26 / −2.72) — worse than predicting the mean, i.e.
2048 features against 3000 cells at λ=1.0, badly overfit. And its bilinear dictionary had **45 % dead
features vs linear's 9 %**, so bilinear simply had fewer effective dimensions and overfit less. The verdict
rode entirely on that. w16b fixes all three: dead features healed by resampling to high-residual directions
(**45 % → 20 %**, linear 9 % → 15 %), the ridge restricted to alive features with the **active count matched**
across dictionaries (1645 each) and λ swept per model, and a **paired bootstrap CI** over cells on the
difference.

| score | best\|r\| linear | bilinear | Δ (95 % CI) | ridge R² linear | bilinear | winner |
|---|---|---|---|---|---|---|
| cellcycle_S | 0.723 | 0.737 | [−0.032, +0.116] | 0.485 | 0.528 | tie |
| cellcycle_G2M | 0.811 | 0.829 | [−0.078, +0.081] | 0.630 | 0.659 | tie |
| interferon_ISG | 0.384 | 0.390 | [−0.172, +0.036] | 0.364 | 0.401 | tie |
| cytotoxic | 0.895 | 0.880 | [−0.056, +0.029] | 0.847 | 0.866 | tie |
| abundance_control | 0.791 | 0.796 | [−0.058, +0.126] | 0.758 | 0.778 | tie |

Reconstruction VE 0.954 (linear) vs 0.960 (bilinear). **Bilinear wins 0/4 graded annotations.** Every
bootstrap CI straddles zero. The ridge R² is consistently ~+0.02–0.04 for bilinear, but it tracks the
reconstruction-VE edge and never clears the CI, so it is not a biological win. **w16's G2M result is
withdrawn.**

**The audit (w16c), and two hypotheses of mine that were wrong.** Two numbers in w16b's own log looked like
this project's signature failure mode, so they were checked before the result was trusted:

1. *"The graded scores are an abundance proxy."* **Wrong** — `r(score, abundance)` is **0.028–0.049** across
   all four signatures, and ~0.00 within nonzero cells. `cell_scores` sums bin values over *present*
   signature genes with absence contributing 0, which looked abundance-driven by construction; it isn't.
   The abundance confound is genuinely clear here.
2. *"The scores are thin because the tokenizer truncates cells to the top 1200 genes, so score from the full
   expression vector instead."* **Wrong, and the fix would have been a no-op** — the atlas X is already
   log-normalised (values 0.02–5.38) and a cell carries only ~**1,204 non-zero genes of 60,606**. The
   ~1200-gene lists are not truncation; they are **droplet dropout**. There is no hidden expression to
   recover, and re-scoring off `_load_sparse_row` returns identical numbers.

**What the audit did establish is a real limitation.** The signatures are 42 / 51 / 18 / 10 genes, but only
**0.9 / 1.5 / 1.1 / 0.5 of them are detected per cell**, and **49 % / 25 % / 39 % / 81 % of cells score
exactly zero**. Decisively: `r(score, #signature genes detected)` = **0.919 / 0.958 / 0.919 / 0.984**. So
each score is ~98 % determined by *whether any signature gene was detected at all*, not by how strongly the
program runs. These are **noisy near-binary presence flags, not graded intensities** — which re-creates, in
a new guise, exactly the discreteness Part 11 was trying to escape. That also explains the high best\|r\|
(0.72–0.89) without any biology: presence of a gene in the token list is trivially decodable from
activations *built from that token list*, by either dictionary.

> **Therefore: the program's prior is not tested by this run.** w16b is a sound refutation of w16's false
> positive — that much is solid, controlled, and reproducible. It is **not** evidence that bilinear features
> lack an advantage on graded cell state, because these annotations are not graded. A real test needs a
> dropout-robust graded target (neighbourhood/pseudo-bulk pooling à la `score_genes` with control sets, or a
> metadata-derived pseudotime), not a per-cell sum over ~1 detected gene. **Untested, not negative.**

## What we can and cannot say

**Can:** where each layer's FFN writes its quadratic signal (a ~11-dimensional subspace at L0), that this
is not the abundance confound, that the axis rotates 90° across depth hinging at L7→L8, that the deep
axis is the cell-summary token, and that all of this is reproducible across independent retrains. All of
it from weights, with **zero forward passes and zero cells**.

**Cannot:** *which genes couple.* The program spectrum is diffuse at every layer (eff-rank ~215, top-10
mass 11 %), so there is no short gene-pair list to read off. And the *early* axis (L0–L4), unlike the
deep one, does **not** decode to anything interpretable — its top-scoring genes are lincRNAs, antisense
transcripts and pseudogenes (`RP11-*`, `CTD-*`, `RNU7-127P`), the classic signature of noise. We know
what the late axis is; we do not know what the early one is.

**And now: cannot fix it at all — five independent attacks have failed, one of them provably.**

| attack | outcome |
|---|---|
| Naive sparsity (Part 5) | Breaks the model (gate 0/5) and leaves the circuit (overlap 0.209). Its rank-3 program is *still* dense in gene space (19,428 genes) — it never even bought readability. |
| Overcomplete gene dictionary (Part 6) | Gaussian mush. Top 0.1 % of 4.5 M gene pairs carry 0.5 % of the coupling mass. |
| Circuit-gated rank penalty (Part 7) | Works exactly as designed — rank 231 → 49, circuit intact, gate 3/5 — and readability does not move (20,523 genes). |
| **Any dictionary at all (Part 8a)** | **Impossible by Eckart–Young.** Rank ≤ K for a K-term expansion, so error ≥ the eigenvalue tail. K ≥ 303 for 10 % error. Not an experiment — a theorem. |
| SAE on interactions (Part 8b) | The per-token computation is not sparse either — 99 of 512 directions, strict count. |
| **top-k SAE (Part 9)** | The strongest recipe available, made healthy (**0 % dead**, 8× overcomplete, interaction r² 0.939), measured with a **validated** sparse-coding metric (1 gene → 1 atom; 10 genes → 7 atoms). Its features are **indistinguishable from random vectors** (0.839 vs a 0.850 random floor). |

They converge on one diagnosis, and it is not the one this document started with. **The obstruction was never
rank.** It is that **every direction — eigen, learned, or random — is a dense superposition of ~20,000 of the
60,697 genes.** Rank, per-token dimensionality, and per-direction gene density are three independent
properties, and only the first two are what a rank penalty, an eff-rank statistic, or a sparse code can
touch. Cutting the number of terms would never have helped, because *every individual term is unreadable*.

That makes it the supported conclusion rather than a fallback: **scGPT's bilinear FFN interactions are
irreducibly dense, at every level, and no change of basis — fixed, learned, overcomplete, or sparse — makes
them readable.** It is a claim with teeth, and it puts real pressure on the SAE line of work for this class
of object: a learned 4,096-feature dictionary, trained directly on the thing it was supposed to explain,
did **exactly as well as a random rotation** on the only axis that mattered.

Honest scope: this is one model (scGPT) and one operator family (the bilinear FFN's `B_u`). But the SAE
escape hatch is now closed on its own terms — **both** an L1 SAE (Part 8b) and a healthy, zero-dead, 8×
overcomplete **top-k** SAE (Part 9c) were trained directly on the activations whose interaction we wanted to
explain, both reconstruct that interaction well (r² 0.94), and **neither produces a feature that a validated
sparse-coding metric can tell apart from a random vector.** The remaining untried variants — gated/JumpReLU
SAEs, or a dictionary trained on the coupling matrix `M` rather than on activations — would have to explain
why they would succeed where a 0 %-dead top-k SAE closed 1 % of the gap. And the *linear-algebraic* route is
closed for good: Part 8a is a theorem and does not care which SAE you pick.

**A note on what this is evidence for.** ⚠️ **This paragraph is retracted — see Part 10.** It claimed
"gene programs are not there to be found." That over-reached: the readability metric it relied on decodes
directions over the *input gene-embedding* dictionary, which Part 10 shows is an invalid readout basis
(real, interpretable activations fail it too). Gene programs **are** found — the normal way, by a normal SAE
on activations. What this document actually establishes is second-order: the gene–gene *interaction operator*
is dense and high-rank (Part 8a, basis-independent), while the first-order features remain sparse and real.

## Known pitfalls / limitations

- **Input-embedding decoding is noisy** — a caveat already on record in `GAUGE_AND_LNFREE_RESULTS.md`.
  Part 4's `<cls>` result survives it only because the effect is enormous (rank 1 of 60,697, |cos| 0.80,
  reproduced 4×, with two special-token controls at chance). The *gene* lists in Part 2 do **not**
  survive it and should not be quoted.
- The shuffle null is invalid at the PROG level (see Part 1 caveat). Absolute program numbers only.
- **Per-cell signature scores on this atlas are dropout-limited and are not "graded" (Part 12).** Cells carry
  only ~1,200 detected genes of 60,606, so a 42-gene Tirosh set lands **~1 gene per cell** and 25–81 % of
  cells score exactly zero. The resulting score correlates **0.92–0.98 with the mere count of detected
  signature genes** — it is a presence flag, not an intensity. Any head-to-head judged on such a target is
  measuring gene detection, and both dictionaries will tie trivially. Pool over neighbourhoods before
  treating a signature score as graded. (The obvious "score from the full expression vector" fix does
  **not** work — the ~1200 genes *are* the full vector; the sparsity is biological, not tokenisation.)
- `<cls>`'s **input** embedding is not the same object as its residual stream at layer 11. The alignment
  is nonetheless real and layer-dependent — `<cls>` sits at rank ~25,000 at L0 and rank 1 at L7+, so its
  embedding is not generically aligned with arbitrary directions. But a residual-space confirmation
  (which needs forward passes) would make it airtight.
- Only the **top** output mode is characterised in Parts 2 and 4. Modes 1–2 are in `w2_axis_identity.json`
  and are not `<cls>`-aligned; nobody has looked at what they are.
- The sparse checkpoints (`ckpt/sparse_bilinear_lam*.pt`) are deliberately **not** analysed here — a
  parallel session owns that Pareto. Re-running `w1`/`w3` over them is the obvious merge point, and the
  natural test of whether sparsity actually concentrates the PROG spectrum.

## Cross-references

- `GAUGE_AND_LNFREE_RESULTS.md` — Part 1's σ-invariance (0.994) is what licenses the weights-only read;
  this document is its cash-out. Part 3's four distilled checkpoints are the material for Part 3 here.
- `MULTILINEAR_RESULTS.md` — Part 6's "keep the 4/5 sqnorm model and read its circuits from the weights,
  zero forward passes" is precisely the procedure executed here; Part 3 above supplies the missing
  cross-run validation for that recommendation.
- `STEP0_EXACTIFICATION_RESULTS.md` — its "FFN channel basis: eff-rank 305, top-2 mass 0.037" is the
  *channel*-basis analogue of Part 1's OUT spectrum; the Gram eigenbasis is far more concentrated than
  the raw channel basis (10.8 vs 305 at L0), which is the point of changing basis.
- `09_sparse_finetune.py` / `ckpt/sparse_bilinear_lam*.pt` — the intended fix for the one thing this
  document could not deliver (a concentrated PROG spectrum).

> Back-references in the three docs above have **not** been added: a parallel session was editing that
> directory while this was written, and clobbering its work was the greater risk. Add them on merge.
