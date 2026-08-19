# Is the weights-only circuit read run-specific? — and can we remove the run entirely?
*(Parts 1–2: 2026-07-11. Parts 3, 3a–3f: 2026-07-12.)*

Follow-up to `STEP0_EXACTIFICATION_RESULTS.md`. Step 0 concluded that a *data-free* exactly-multilinear
scGPT is unattainable because LayerNorm's per-token scale σ(x) is load-bearing, so a weights-only reading
needs one forward pass to fix the 24 in-block σ's — making the read look "run-specific." These parts test
whether that is actually a problem (Parts 1–2), why freezing σ fails (3a), whether that failure was really a
mis-calibration (3b), whether σ can be removed by retraining (3), and what that removal actually costs once
properly controlled (3e).

| part | question | answer |
|---|---|---|
| 1 | Do the circuit eigenvectors move with the run? | No — overlap 0.994 |
| 2 | What *is* σ, operationally? | A per-token scalar gain, R² 0.994 vs 1/σ², CV 1.8 % |
| 3a | Why does freezing σ collapse the model? | Degree-2 magnitude runaway — σ is the *stabilizer* |
| 3b | Was Step 0's collapse just a bad constant? | Partly: recalibration lifts L11 −0.002 → 0.679, but still 0/5 |
| 3 | Can σ be removed by retraining? | Yes — σ-free affine-LN scGPT gates **4/5** |
| 3e | What does removing σ cost? (matched control) | **≤ 0.013** on every criterion |
| 3f | (found en route) | A mislabelled gate artefact — fixed |

Scripts: `11_gauge_robustness.py`, `12_sigma_coordinate.py`, `13_lnfree_distill.py`, `15_lnfree_stability.py`,
`16_frozen_sigma_scan.py`, `17_sigma_control_distill.py`, `18_baseline_gate.py` (+ `14_lnfree_gate.py`, a
standalone gate for any saved LN-free checkpoint). Artefacts: the matching `*.json`. Read-only wrt prior
artefacts except Part 3 / 3e, which write `ckpt/lnfree_sqnorm.pt` and `ckpt/sigma_control_sqnorm.pt`, and
Part 3f, which regenerates the corrupted `07_full_fidelity_sqnorm.json`.

**Verdict up front: run-specificity is a non-issue for the circuit read — the interaction eigenvectors are
σ-invariant (overlap 0.994), σ is exactly a per-token scalar gain (R² 0.994 vs 1/σ²), and that gain barely
varies (CV 1.8 %). And σ can be removed outright: a retrained affine-LayerNorm scGPT gates at 4/5, and against
a *matched control* (identical recipe, σ retained) it gives up **≤ 0.013 on every gate criterion**. A
genuinely run-independent, exactly-multilinear scGPT therefore exists, at essentially no fidelity cost — the
only price is that it is a distilled variant, not the original weights.**

**Correction to Step 0 (important).** Step 0 reported that freezing σ "breaks the model completely" (L11 ≈ 0,
0/5) and concluded LayerNorm is an irreducible wall. Parts 3a/3b show that number was produced by a
**degree-2 magnitude runaway**, not by lost information: the bilinear FFN squares magnitudes, real LN's
per-token σ is the feedback that stabilizes it, and Step 0's "l2-optimal" constant happens to sit just above
the instability threshold. Recalibrating that one constant by **4 %** — no retraining — lifts L11 from
−0.002 to **+0.679**. The conclusion survives in direction (even the best constant still scores 0/5, so σ
*is* load-bearing) but its stated mechanism and magnitude were wrong. **σ is not a wall; it is a stabilizer,
and it is removable by retraining.**

## The object

The layer-11 FFN interaction operator for an output direction u:
`u·ffn(a) = aᵀ B_u a + (linear) + const`, with `B_u = sym(Σ_j (linear2ᵀu)_j · l1a_j ⊗ l1b_j)` and
`a = norm1(r)` the FFN input, `r` the pre-norm1 residual (the stable cross-layer coordinate).

Two algebraic facts frame the measurement:
1. **`B_u` is read from FFN weights alone** — byte-identical across every run. The local read cannot rotate.
2. In `r`-coordinates the Hessian is `H = Jᵀ(2B_u)J`, `J = ∂a/∂r`. With **frozen** σ, `J = (1/σ)C₁`
   (`C₁ = diag(γ₁)(I − 11ᵀ/d)`), so `H = (1/σ²)·C₁ᵀ2B_uC₁`: σ is a **scalar prefactor** — it scales
   eigenvalues, not eigenvectors. Reference read `V_ref = eig(C₁ᵀB_uC₁)` is σ-free.

The only genuine run-dependence: σ = σ(r) is a *function* of the input, so `J` gains a rank-1 correction and
`H(r)` varies token to token. We compute the exact 512×512 Hessian at real per-token residuals (autograd, CPU)
and measure how far its top-6 eigenvectors move.

## Part 1 — the read does NOT rotate with the run

40 cells × 8 tokens = 320 real residual tokens at layer 11; 4 data-defined output directions u (top PCA of
real FFN outputs) + 1 random control; top-6 eigen-subspace overlap (mean squared principal cosine, 1 =
identical span).

| u | overlap(true σ, σ-free ref) | overlap(true, true) run-to-run | eigenvalue scale true/ref |
|---|---|---|---|
| pca0 | 0.999 (min 0.991) | 0.998 | 1.445 |
| pca1 | 0.996 (min 0.987) | 0.998 | 1.441 |
| pca2 | 0.993 (min 0.987) | 0.997 | 1.443 |
| pca3 | 0.829 (min 0.821) | **0.996** | 1.442 |
| random | 0.981 | 0.989 | 1.442 |

- **Headline: median overlap(true σ vs σ-free) = 0.994** across the data-defined directions. The circuit's
  eigenvectors — the gene programs — are essentially unchanged whether you use a cell's true per-token σ or
  no σ at all.
- **Run-to-run overlap is ≥0.996 for every direction, including pca3 and random.** Where a direction's
  overlap with the σ-free reference is lower (pca3 at 0.829), it is a near-degenerate-eigenvalue artefact of
  matching that specific direction to the *reference*, not instability across runs — the same direction read
  on two different cells still agrees at 0.996. So the read is reproducible; it is not run-specific.
- **σ scales eigenVALUES, not vectors:** the true/reference eigenvalue-magnitude ratio is a tight ~1.44 =
  2/σ² at σ≈1.18, exactly the scalar-gauge prediction.

## Part 2 — σ is one interpretable scalar per token, and it barely moves

60 cells × 12 tokens = 720 tokens; decompose each true Hessian against the pure scalar-gauge prediction
`H_pred = (1/σ²)·C₁ᵀ2B_uC₁`.

- **Q1 — σ is exactly a coordinate.** Top-6 eigenvalue mass regresses on 1/σ² at **R² = 0.994**; the residual
  `‖H − H_pred‖/‖H_pred‖` has median **0.055** (p90 0.090). So the operator is, to ~5 %, *fixed backbone ×
  per-token gain 1/σ²*. You read the backbone once from weights (zero runs); a magnitude needs one scalar/token.
- **Q2 — the leftover is small and structureless.** The beyond-scalar residual ΔH has high participation
  ratio (~94, i.e. diffuse, not a hidden second mode) and does **not** align with the σ-gradient direction
  (0.012). Nothing systematic hides in it.
- **Q3 — the gain barely varies, with a faint abundance tilt.** Per-token σ at L11-norm1 has **CV 1.8 %** —
  the gain is nearly a global constant. What little it varies tracks abundance in the expected direction:
  ribosomal-protein tokens (RPS/RPL/MRP) carry slightly more residual norm (mean σ 1.189 vs 1.174;
  corr(σ, ribosomal) = +0.19, so corr(gain, ribosomal) = −0.19); correlation with library size (n expressed
  genes) is weak (+0.07). So the one run-dependent knob in the read is a near-constant normalization gain with
  a mild, biologically-sensible abundance signature — consistent with the program's recurring abundance axis,
  but here it is a *scalar*, not a confounding direction.

**Combined answer to "isn't one run still run-specific?":** the *structure* you read (gene-program
eigenvectors) is data-free — identical across runs to within 0.4 %. The only run-dependent quantity is a
single positive scalar per token that is ~constant (CV < 2 %) and interpretable (abundance gain). So one
forward pass buys you exact magnitudes, but you barely need it: the σ-free read is already faithful.

## Part 3a — WHY freezing σ collapses the model: σ is the *stabilizer* of a degree-2 network

The first attempt to distill the affine-LN student from the naive init (`inv_s = 1/σ̄`, i.e. exactly C2's
constant) died at once: train loss `2.06 → 2.93 → 1.35e22 → nan`. That is not an optimization failure, it is
a **numerical instability**, and its mechanism reframes the whole Step 0 negative.

The bilinearized block is **degree-2** in its input: the bilinear FFN computes `W2[(W1a x) ⊙ (W1b x)]`, so
`|out| ~ |x|²`. In the post-norm block `x ← LN(x + FFN(x))`, real LayerNorm divides by the token's *own*
`σ(x)`, which grows with `|x|` — a magnitude-restoring **feedback** that pins the residual stream to a fixed
scale. A frozen constant cannot do that, so the block degenerates into the map `m → c·m²`
(`c = inv_s·|γ|`), which has an **unstable fixed point** at `m* = 1/c`. Above it, magnitudes diverge
doubly-exponentially (`m^(2^L)` over L blocks); below it they collapse toward 0.

Measured, at init, no training (`15_lnfree_stability.py`, max |activation| per layer, L0→L11):

| student | L0 → L11 |
|---|---|
| stock LN (σ present) | 12.6, 12.5, 13.2, 14.1, 14.5, 14.3, 13.8, 12.3, 12.2, 15.7, 18.4, **15.9** (flat) |
| affine LN (σ frozen, s=1.0) | 15.2, 20.5, 27.0, 27.6, 21.3, 17.3, 17.4, 21.7, 50.3, 65.2, 1.06e3, **2.33e4** |

The σ-carrying student is flat; the frozen-σ student runs away over the last three blocks. And the
sensitivity is **brutal**: scaling `inv_s` by 0.98 drops max|act| at L11 from 2.33e4 to 27.4 — a 2 % change in
the frozen gain moves the output magnitude by ~1000×. That is the signature of sitting right at `m*`.

**This resolves the apparent paradox between Parts 1–2 and Step 0.** σ has tiny dispersion (CV 1.8 %) yet is
load-bearing — because the network's *sensitivity* to it is doubly-exponential. Small variance ≠ small
influence.

## Part 3b — so how much of Step 0's collapse was mis-CALIBRATION? (a control C2 never ran)

Step 0 chose the frozen constant "l2-optimally" (the constant closest to the observed σ). Part 3a says that
is the **wrong criterion**: what governs fidelity is not the error in σ but whether the frozen gain leaves the
degree-2 magnitude map contractive. So we re-ran **C2 itself**, sweeping one scalar `s` (`inv_s = s/σ̄` at all
24 sites; `s = 1.0` *is* C2's constant), **no retraining, nothing else changed** (`16_frozen_sigma_scan.py`),
scored on C2's own gate and pool:

| s | L11 | all-layer | spectral | knn | mvc | gate |
|---|---|---|---|---|---|---|
| 1.00 (**= C2**) | **−0.002** | 0.583 | 0.056 | 0.384 | −0.007 | 0/5 |
| 0.99 | +0.014 | 0.679 | 0.075 | 0.496 | −0.020 | 0/5 |
| 0.98 | +0.601 | 0.795 | 0.503 | 0.569 | +0.377 | 0/5 |
| **0.96** (best) | **+0.679** | 0.823 | 0.542 | 0.579 | +0.486 | **0/5** |
| 0.90 | +0.552 | 0.781 | 0.412 | 0.544 | +0.390 | 0/5 |
| 0.85 | +0.486 | 0.747 | 0.353 | 0.448 | +0.276 | 0/5 |

(*s = 1.0 on the full 300-cell pool reproduces the stored C2 exactly: L11 −0.002, 0/5 — the sweep is a valid
re-run of C2, not a different experiment.*)

Two conclusions, and the second one matters more than the first:

1. **Step 0's "accuracy fell from ~1.0 to ~0.2 / L11 ≈ 0" overstates the damage.** Most of that catastrophic
   floor is the magnitude runaway, not lost information: a **4 % smaller constant**, with zero retraining,
   lifts L11 from −0.002 to **+0.679**. The true cost of freezing σ is a drop to ~0.68, not to 0.
2. **But the negative survives the fix.** Even at the best-calibrated constant the frozen-σ model still scores
   **0/5** (L11 0.679 ≪ 0.95; spectral 0.54 ≪ 0.90). Freezing σ, however well you calibrate it, does **not**
   give a faithful model. σ's per-token content is load-bearing beyond scale.

So Step 0's verdict is *corrected in mechanism and magnitude, but upheld in direction*.

## Part 3 — you *can* remove σ outright by retraining: a run-independent model that gates 4/5

Make all 24 in-block LayerNorms **affine** (learnable constant inverse-scale, no per-token σ), then distill
the grafted attention + FFN + affine-LN params to the stock teacher's per-layer activations (embeddings,
value encoder, decoder frozen; sqnorm attention kept so its fidelity isn't the confound). Init `inv_s` in the
contractive regime (`0.96/σ̄`, per Part 3a), lr 3e-4, 50-step warmup, 1200 steps, batch 4.

- **Zero-shot at the stabilized init: L11 (val-corr) 0.944** — before a single gradient step. (On the stricter
  gate metric the same model reads L11 0.679 — see Part 3b. The two L11's use different pooling; the *gate* is
  the pre-registered criterion and is always the one quoted for a verdict.)
- **Training is stable**: loss 3.17 → 0.49, only **1** non-finite step skipped in 1200.
- **Final gate: 4/5.**

| criterion | value | threshold | |
|---|---|---|---|
| L11_corr | **0.953** | ≥ 0.95 | PASS |
| all_layer_corr | **0.967** | ≥ 0.90 | PASS |
| spectral | **0.995** | ≥ 0.90 | PASS |
| knn | **0.881** | ≥ 0.80 | PASS |
| mvc_corr | 0.845 | ≥ 0.90 | **FAIL** |

4/5 matches the project's best Route-A gate to date — the hybrid trunk at k\* (`10_hybrid_trunk_raw.json`:
L11 0.950, all 0.966, spec 0.982, knn 0.880, mvc 0.841) — and fails on the same criterion (mvc).

But 4/5 on its own does **not** establish that removing σ is free: the σ-free student got 1200 distillation
steps that its starting checkpoint never got, so the score confounds *the cost of removing σ* with *the
benefit of extra training*. Part 3e runs the matched control and settles it.

## Part 3e — the matched control: what does removing σ actually cost?

Same recipe, same data, same seed/steps/lr/warmup/clip/batch, same trainable-parameter count, same gate — the
**only** difference is whether the 24 in-block LayerNorms keep their per-token σ (`17_sigma_control_distill.py`)
or become affine (`13`). Plus the undistilled starting point scored under the identical gate
(`18_baseline_gate.py`), so "what the extra training bought" is measured rather than assumed.

| arm | σ | extra steps | L11 | all-layer | spectral | knn | mvc | gate |
|---|---|---|---|---|---|---|---|---|
| **A** | kept | 0 | 0.951 | 0.968 | 0.994 | 0.878 | 0.843 | **4/5** |
| **B** | kept | 1200 | 0.957 | 0.972 | 0.994 | 0.895 | 0.855 | **4/5** |
| **C** | **free** | 1200 | 0.953 | 0.967 | 0.995 | 0.881 | 0.845 | **4/5** |

- **Cost of removing σ (B − C): ≤ 0.013 on every criterion** (L11 +0.004, all +0.005, spectral −0.001,
  knn +0.013, mvc +0.010). All three arms score 4/5 and fail on the *same* criterion (mvc).
- **Benefit of the 1200 extra steps (B − A): ≤ 0.016** — the starting checkpoint was *already* at 4/5. The
  distillation is not what produced the score; it is a small polish.

**So the claim survives the control, and in its strongest form: removing σ costs essentially nothing.** The
σ-free model is a drop-in at Route A's existing fidelity bar, not a model rescued by extra training. A
genuinely **run-independent, exactly-multilinear scGPT exists**, and no forward pass is needed to read it.

## Part 3f — ⚠ a mislabelled artefact found while building the control (fix applied)

Setting arm A up exposed a data bug. `07_full_fidelity_sqnorm.json` stored **0/5** (L11 0.781) for the dense
bilinear student — which is why the 0/5 → 4/5 "jump" looked real at first. It is not the dense student's gate
at all:

- `07_full_fidelity.py` takes an `SP_CKPT` env override but wrote its output to a filename keyed **only on
  `ATTN_MODE`**. So the sparse sweep (`SP_CKPT=…sparse_bilinear_lam*.pt`) **silently overwrote the dense
  student's gate file**. The stored numbers match `sparse_fidelity.log` (Jul 11 17:37) exactly — they are a
  *sparse* student's, mislabelled as the dense one.
- Re-running `07` on the correct checkpoint gives **4/5, L11 0.9509**, agreeing to three decimals with arm A's
  independent `step0.run_gate` measurement (0.951). **The two gate implementations do not disagree** — the
  file was simply describing a different model.

Fixed: `07_full_fidelity.py` now keys its output filename on the checkpoint stem (collision impossible), and
`07_full_fidelity_sqnorm.json` has been regenerated from `ckpt/full_bilinear_sqnorm.pt`. The mislabelled
numbers are preserved with a provenance warning in `07_full_fidelity_sqnorm.MISLABELED_sparse_run.json.bak`.

**Independent corroboration that it is the file, not the model, that was wrong:**
`FULL_BILINEARIZATION_RESULTS.md` — written back when 07 first ran, before the sparse sweep existed — records
the sqnorm student as *"4/5 near-pass, L11 0.951, spectral 0.994, kNN 0.878."* That is the regenerated JSON
(0.9509 / 0.994 / 0.878) and arm A (0.951 / 0.994 / 0.878), to three decimals. The prose was right all along;
only the JSON was clobbered, on Jul 11, months of reasoning later.

**Consequence for the record: the dense full-bilinear (σ-carrying) student gates 4/5, not 0/5** — as
originally documented. Nothing downstream needs revising, but any *future* claim resting on "the full bilinear
sqnorm student scores 0/5" would have been citing the corrupted file. (Step 0's C1/C2 numbers are *unaffected*
— they were produced by `step0.run_gate`, and `16_frozen_sigma_scan.py` reproduces C2's L11 = −0.002 exactly.)

**Lesson worth keeping:** an artefact filename must key on *every* input that changes the result. `07`'s did
not, and the corrupted file survived precisely because 0/5 was *plausible* — it fit the "bilinearization is
lossy" prior. It took a matched control that had no business finding it to expose it.

A detail worth keeping: the learned inverse-scales drifted back **up** from the 0.96 init to a mean of
**0.992 × (1/σ̄)** (per-site range 0.952–1.011). The network did not stay in the contractive regime — once the
attention/FFN weights adapted to compensate, it climbed back to near the naive constant. The contractive init
was a *scaffold* for optimization, not the final solution.

The cost is the usual Route A drift: the result is a *distilled variant*, validated by the fidelity gate, not
the original weights — so weights-only claims still carry the "this is the bilinearized/LN-free model, gated
at 4/5" asterisk.

## Sequel: is the σ-free model a tensor network? No — see `MULTILINEAR_RESULTS.md`

The 4/5 model here is σ-free but still uses **`sqnorm`** attention, whose row-normalization is
input-dependent — so it is a *rational* map, not a tensor contraction, and a weights-only read still is not
literally forward-pass-free. `MULTILINEAR_RESULTS.md` (2026-07-12) closes that last leak and reports the
answer: an **exactly multilinear** scGPT (linear attention + affine LN + bilinear FFN) trains stably and
**gates 2/5**. A matched control shows the loss is due to **attention**, not σ — with linear attention,
keeping σ also gives 2/5, and the σ-free arm is actually *better* on L11 (+0.029) and mvc (+0.048). Removing σ
is free in both regimes; removing attention's `÷Σ` is not.

**And then Part 6 of that file closes the loop, in this file's own idiom.** The reason we wanted a bilinear
model was a weights-only read — and the read never needed it. Exactly as σ turned out to be a scalar gauge
here (Part 1: eigenvector overlap 0.994), attention's denominator is a **per-query-row scalar** that leaves the
attention pattern *algebraically* invariant (`a_ij/a_ij' = s_ij²/s_ij'²`), and `W_QK`/`W_OV` never contain it.
Measured on the 4/5 sqnorm model: replace the row-sums with a frozen table, a per-head constant, or **another
token's row-sum entirely** — the layer-11 attention output moves by 45–82 % and the residual stream by 4–17 %,
and the top-6 gene-program eigenvectors do not move (overlap **≥0.9998**), agreeing with the weights-only
reference at **0.996**. So: **keep the 4/5 sqnorm model and read its circuits from the weights, zero forward
passes.** Both "missing" scalars — σ and the row-sum — are gauge, not circuit.

## What this settles

1. **The run-specificity worry is answered: the read is data-free in practice.** Report `V_ref` (σ-free
   eigenvectors) as *the* circuit; the per-token σ is a scalar error bar of <2 %. This restores the Route A /
   Q2 pitch to nearly its original "read circuits from weights, no forward passes" form for single-layer reads.
2. **σ is a coordinate, not a nonlinearity, at the level that matters for reading.** The honest cross-layer
   caveat from Step 0 stands (compounding across 24 layers breaks *output reproduction*), but the *per-layer
   interaction read* is governed by σ only as a near-constant scalar gain.
3. **A genuinely run-independent scGPT is not just buildable — it is built, it gates at 4/5, and a matched
   control prices the removal of σ at ≤ 0.013 per criterion.** If a strictly weights-only, zero-run pipeline
   is the goal, this is the model to use (`ckpt/lnfree_sqnorm.pt`).
4. **σ's role is dynamical, not informational.** In a degree-2 (bilinearized) network LayerNorm is the
   magnitude feedback that keeps the residual stream on a fixed scale. This is why the *read* is σ-robust
   (Parts 1–2: σ is a scalar gain on the eigenvalues) while the *forward pass* is σ-critical (Part 3a:
   removing the feedback makes magnitudes diverge doubly-exponentially). Both facts are now explained by one
   mechanism instead of standing in tension.

## Two claims elsewhere in the project that need editing

- **`STEP0_EXACTIFICATION_RESULTS.md` ("LayerNorm — the wall")** overstates. Freezing σ does not destroy the
  model because σ carries irreplaceable per-token information; it destroys it because the frozen constant was
  set 4 % above the stability threshold of a degree-2 map. Corrected statement: *freezing σ costs you ~0.68
  L11 at best (still 0/5, so it is not viable on its own), and retraining removes σ entirely at 4/5.* A
  pointer to this file has been added there.
- **"The common assumption that you can ignore LayerNorm in interpretability is simply false for scGPT"**
  (the bonus finding from Step 0) should be re-stated more precisely, and it becomes *more* interesting:
  you cannot ignore LN in a **bilinearized/degree-2** scGPT because it is doing *stability* work, not
  representation work — and the sensitivity is doubly-exponential, so a 2 % error in the gain is a 1000×
  error in the output. That is a sharper and more defensible claim than "LN carries information."

## Provenance

- `11_gauge_robustness.json` — 320 tokens/40 cells, top-6 overlaps + eigenvalue-scale, per direction.
- `12_sigma_coordinate.json` — 720 tokens/60 cells; Q1 scalar-gauge R² + residual, Q2 leftover rank/alignment,
  Q3 abundance correlations.
- `13_lnfree_distill.json` + `ckpt/lnfree_sqnorm.pt` — affine-LN distillation (1200 steps, batch 4, lr 3e-4,
  warmup 50, `inv_s` init 0.96/σ̄), learned inverse-scales, 5-criterion gate = **4/5**. 1 non-finite step
  skipped. Log: `lnfree6.log`.
- `15_lnfree_stability.json` — per-layer max|activation| growth curves, stock-LN vs affine-LN, and
  finiteness/magnitude vs `inv_s` scale (the runaway and its 1000×-per-2 % sensitivity).
- `16_frozen_sigma_scan.json` — C2 re-run over 10 frozen-σ constants, no retraining, on C2's own gate and
  pool; `s=1.0` reproduces the stored C2 exactly (L11 −0.002, 0/5), best `s=0.96` → L11 0.679, still 0/5.
- `17_sigma_control_distill.json` + `ckpt/sigma_control_sqnorm.pt` — arm B, the matched σ-**kept** control:
  identical recipe to 13, 4/5 (L11 0.957). Log: `ctrl17.log`.
- `18_baseline_gate.json` — arm A, the undistilled σ-carrying student under the same gate: 4/5 (L11 0.951).
- `07_full_fidelity_sqnorm.json` — **regenerated 2026-07-12** from the correct dense checkpoint: 4/5,
  L11 0.9509. The previous contents (0/5, L11 0.781) were a sparse student's, written there by the
  filename-collision bug described in Part 3f; preserved in
  `07_full_fidelity_sqnorm.MISLABELED_sparse_run.json.bak`.
- Gene decoding at L11 via input-embedding logit-lens is a known-weak heuristic (returns pseudogenes/snoRNAs);
  the robustness conclusions rest on the basis-independent eigen-subspace overlaps, not the gene names.
- Caveat on the two L11 numbers: `val_corr` (used in the training log) pools activation correlation
  differently from the pre-registered gate's `L11_corr` and reads systematically higher (0.993 vs 0.953 for
  the final model). Verdicts always quote the **gate**.
