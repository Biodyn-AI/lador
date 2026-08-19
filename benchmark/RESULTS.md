# Route A on the real scGPT — results

Completing `HANDOFF_scgpt_bilinearize.md`: bilinearize scGPT's FFNs, finetune to recover behavior, gate on
behavioral fidelity, then read circuits from the weight tensors. **Bottom line:** the surgery + a behavioral
distillation finetune produce a bilinear scGPT that reproduces the original's activations to r = 0.96–0.99
across all 12 layers (4/5 pre-registered fidelity criteria pass strongly; one out-of-distribution metric
narrowly misses). Reading interaction tensors from those weights shows the FFN interactions are **high-rank
and diffuse (effective rank ≈ 310/512; top-2 eigenmass ≈ 3%)**, *not* the sparse low-rank circuits the
validated reader recovers on synthetic ground truth (99.7%). This is a third, weights-based line of evidence
**corroborating the negative verdict** Route B (activation dictionaries) and the attention-GRN pipeline
already reached: a behaviorally-faithful bilinear scGPT does not carry cleanly-readable gene-level
multiplicative regulatory circuits.

## Pipeline & artefacts (all in `route_a/scgpt/`)
| step | script | output | status |
|---|---|---|---|
| Loader + atlas reproduction | `01_loader_sanity.py` | `01_loader_sanity_result.json` | **PASS** r=1.0, relerr=0 |
| Graft wiring + warm-start | `02_graft_check.py` | `02_graft_check_result.json` | **PASS** wiring relerr=0 |
| Distillation finetune | `03_finetune.py` | `ckpt/bilinear_ffns_final.pt`, `03_loss_curve.json` | converged (val 0.266) |
| Fidelity gate | `04_fidelity.py` | `04_fidelity_result.json` | **4/5 pass** (near-pass) |
| Weights-only circuits | `05_circuits.py` | `05_circuits_result.json` | exploratory (see gate) |

Figures under `route_b/figures/`: `route_a_scgpt_finetune.png`, `route_a_scgpt_fidelity.png`,
`route_a_scgpt_circuits.png`. Key decisions/deviations are in `NOTES_for_primary.md`.

## 1. Loader is exact
The reimplemented loader (`scgpt_io.py`, scGPT built via the pinned `external/scGPT`, checkpoint loaded with
the FlashMHA `Wqkv.`→`in_proj_` rename) reproduces the cached bio-sae L11 activation atlas **bit-for-bit**
(r = 1.000000, relative error 0.0, gene-id match 1.0 over 40 cells / 41k positions). Two correctness
findings: the real FFN activation is **ReLU** (not GELU as the plan/`scgpt_bilinear.py` docstring say), and
torch's fused encoder fast-path would silently bypass a grafted FFN — handled by fully overriding each
layer's forward (verified: flag-off graft reproduces stock scGPT to relerr 0.0).

## 2. Finetune = behavioral distillation (deviation from the handoff, justified)
The handoff proposed scGPT's masked-value MLM objective. Measured empirically, scGPT's MLM head is
**near-degenerate on Tabula Sapiens** (original prediction-vs-true-bin corr = 0.31; MSE 209 ≈ predict-the-mean
197), so "recover the MLM loss" is trivially satisfiable and does not certify fidelity. The objective was
therefore **layerwise distillation**: train only the 12 grafted bilinear FFNs (9.46M params; everything else
frozen and shared with the teacher) to reproduce the original's per-layer encoder outputs on identical
51-bin-quantized inputs. Val distillation loss (per-dim MSE summed over 12 layers) fell **22.5 → 0.27** over
2300 steps (the run was stopped 200 steps short of 2500 but had converged — 0.31→0.27 over the final 700
steps). Per-layer final val MSE 0.012–0.038.

## 3. Fidelity gate — 4/5 pass (held-out cells, never seen in training)
Pre-registered criteria (fixed in `04_fidelity.py` before results), on 250 held-out val cells / 295k positions:

| criterion | value | threshold | pass |
|---|---|---|---|
| L11 activation corr (bilinear vs original) | **0.959** | ≥ 0.95 | ✅ |
| mean all-layer activation corr | **0.972** | ≥ 0.90 | ✅ |
| L11 top-10 PC subspace alignment | **0.981** | ≥ 0.90 | ✅ |
| L11 cell-embedding kNN agreement | **0.907** | ≥ 0.80 | ✅ |
| masked-value decoder-output corr | **0.886** | ≥ 0.90 | ❌ (−0.014) |

Per-layer activation correlation is monotone-ish 0.988 (L0) → 0.959 (L11), all ≥ 0.95. The single miss is
the masked-value decoder agreement (0.886), the **only metric on an input regime not used in training**
(masked inputs) and derived from the near-degenerate decoder — i.e. the noisiest, most out-of-distribution
check. By the pre-registered "all five must pass" rule the gate is **not fully passed**; honestly, the model
is high-fidelity (activation corr 0.96–0.99, spectral 0.98, geometry 0.91) with one strict-threshold
near-miss on a noisy stress test. I did **not** move the threshold.

## 4. Circuits from weights — exact method, diffuse result (EXPLORATORY)
Because the gate is a near-pass (not a validated pass), the weight-reading is reported as **exploratory, not
a validated Q2 result.** For every FFN output channel o, `interaction_tensor(o)` reads B_o = sym(Σ_j
linear2[o,j]·linear1a_j⊗linear1b_j) from the weights (no forward pass) and eigendecomposes it — the reader
validated on synthetic ground truth (`route_a/run_route_a.py`: top-2 eigenmass 0.997, recovers the planted
TF·Cofactor rule).

Applied to the real, finetuned B_o tensors (all 512 channels × 12 layers):

| quantity | synthetic control | real bilinear scGPT (L11) |
|---|---|---|
| top-2 eigenmass | 0.997 | **0.027** |
| effective rank of B_o | ~2 | **≈ 310 / 512** |
| indefinite (mixed-sign) | yes | 100% of channels |
| off-diagonal (interaction) energy | — | ≈ 1.0 |

Every channel is indefinite with near-full off-diagonal energy, but the interaction mass is spread over
~300 dimensions (top-2 carries ≈3%). **There is no sparse, low-rank, gene-localized multiplicative circuit
to read off an output direction** — the multiplicative structure is distributed. The strongest-norm L11
channel (o=281) has eigenvalues [0.93, 0.57, −0.44, 0.36, 0.32, 0.32, …] — a long, slowly-decaying,
sign-mixed spectrum, not a clean rank-2 AND/OR gate.

**Interpretation & triangulation.** The reading method is exact and works (synthetic control passes); its
application to a behaviorally-faithful bilinear scGPT shows the model's FFN interactions are high-rank and
diffuse. This adds a **weights-based** line of evidence to the same negative verdict reached by Route B
(interaction latents largely not novel/regulatory) and the attention-GRN pipeline — exact weight reading of
scGPT does not surface clean causal regulatory logic.

**Caveat.** Diffuseness is a property of *this* default faithful bilinearization (warm-started branch B, clean
-input distillation, no sparsity pressure on B). A bilinearization trained with an explicit low-rank/sparsity
prior on the interaction tensors, or on far more data, might concentrate the structure; the present result
shows the *unregularized* faithful surrogate yields diffuse circuits, and should not be read as proof that
scGPT contains *no* localized multiplicative computation.

## How to reproduce
```sh
P=~/anaconda3/envs/bio_mech_interp/bin/python           # env with scGPT deps + torch 2.3.1/MPS
export PYTORCH_ENABLE_MPS_FALLBACK=1
$P 01_loader_sanity.py            # atlas reproduction  (r=1.0)
$P 02_graft_check.py              # graft wiring        (relerr=0)
FT_STEPS=2500 $P 03_finetune.py   # distillation        (resumable; ckpt/state.pt)
FID_CELLS=250 $P 04_fidelity.py   # fidelity gate       (held-out)
$P 05_circuits.py                 # weights-only circuits
```
Data/weights live outside the repo (paths in `scgpt_io.py`); ship code + JSON + figures only.
