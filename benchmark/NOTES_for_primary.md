# Route A scGPT bilinearization — notes for the primary instance

Working dir for the `HANDOFF_scgpt_bilinearize.md` task. Self-contained; imports (does not rewrite)
`route_a/scgpt_bilinear.py` and does not touch other routes or the shared core.

## Environment (decision)
Used the existing **`bio_mech_interp` conda env** (`~/anaconda3/envs/bio_mech_interp/bin/python`) instead of
building a fresh `.venv_scgpt`. That env already has the *exact* working scGPT dependency chain
(torch 2.3.1 + MPS, torchtext, scanpy, anndata, h5py) that bio-sae used to produce the cached L11 atlas — so
it reproduces the atlas bit-for-bit and dodges the torchtext/Apple-Silicon install pain entirely. scGPT is
imported from the pinned `external/scGPT` via `sys.path.insert` (not pip-installed), matching bio-sae.
Run scripts with `PYTORCH_ENABLE_MPS_FALLBACK=1`.

## Verified facts (this session)
- **Loader reproduces the cached L11 atlas exactly** (`01_loader_sanity.py`): r=1.0, relerr=0, gene-id
  match=1.0 over 40 cells / 41k positions. The loader + tokenizer are correct.
- **Original FFN activation is ReLU, not GELU.** The Route A plan and `scgpt_bilinear.py` docstring say GELU;
  the constructed model uses the torch-default `nn.TransformerEncoderLayer` whose activation is **ReLU**. The
  bilinear surgery replaces the whole FFN, so this doesn't affect the graft — but the docs are wrong.
- **torch's fused encoder-layer fast-path would silently bypass a grafted FFN.** `bilinear_graft.py` fully
  overrides each layer's `forward` (plain-Python post-norm) so the bilinear FFN always runs. Wiring check
  (`02_graft_check.py`): with the override but bilinear OFF, output matches stock scGPT to relerr 0.0.
- **Warm-start deviation** (bilinear ON, no finetune): L11 corr to original = 0.39, relerr = 1.12. Expected —
  warm start drops the ReLU (branch B ≈ constant gate → FFN ≈ linear2∘linear1). This is the gap finetuning
  must close.

## Input regime (decision): raw for the atlas check, 51-binned for training
bio-sae fed **raw log-normalized values** into `value_encoder` (NOT 51-binned) — that's what the L11 atlas /
Route B are built on, so the loader check uses raw values. But scGPT was *trained* on **51-bin quantile**
values (`args.json`: input_style=binned, n_bins=51), and on raw values the model is badly off-distribution
(masked-value MSE 853 raw vs 209 binned). Training/fidelity therefore use scGPT's real 51-bin regime
(`scgpt_io.tokenize_cell_scgpt(..., n_bins=51)`, binning copied verbatim from `external/scGPT/preprocess.py`).
Circuit reading (step 6) is **weights-only**, so it is independent of the input regime.

## Objective (decision): behavioral distillation, not masked-value MLM
The handoff suggests finetuning on scGPT's masked-value objective "until val loss recovers to near the
original's." Measured empirically, scGPT's MLM head (`decoder.fc` = ExprDecoder) is **near-degenerate on
Tabula Sapiens**: original pred-vs-true-bin corr = 0.31, MSE 209 ≈ predict-the-mean (197). So "recover the
MLM loss" is trivially satisfiable (predict the mean) and does NOT certify behavioral fidelity — the wrong
bar for this checkpoint.

Instead the objective is **layerwise distillation**: train only the grafted bilinear FFNs to reproduce the
ORIGINAL model's per-layer encoder outputs on identical (binned) inputs. This directly targets the handoff's
real goal (a behavioral-fidelity gate) and is the standard way to recover behavior after an architecture
swap. Independence of the gate is preserved by evaluating on **held-out cells** and on **properties not in
the training loss** (masked-value decoder agreement under masking; the biological TF-vs-target signal).

## Files
- `scgpt_io.py` — model build + checkpoint load + tokenizer (+ optional binning) + per-cell encode w/ hooks.
- `bilinear_graft.py` — graft warm-started BilinearFFN onto all 12 layers; forced Python forward.
- `finetune_lib.py` — ExprDecoder head, masked-value batching, distillation loss.
- `01_loader_sanity.py` / `02_graft_check.py` — the two passing correctness gates above.
- `03_finetune.py` — distillation finetune (resumable), loss curve.
- `04_fidelity.py` — the fidelity report (bilinear vs original on held-out cells).
- `05_circuits.py` — weight-derived interaction tensors + eigendecomposition (only if fidelity passes).
