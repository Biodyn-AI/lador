# Perturbation-data noise, and curated GRN database performance — where everything is

**Index of all material this project has produced on two questions:**

* **A.** How reproducible are single-cell perturbation datasets?
* **B.** How well do curated GRN databases predict perturbation?

Written 2026-08-16. Every path and number below was checked against the files, not recalled.
The authoritative record is `codebase/route_a/scgpt/BENCHMARK.md`; line numbers are given so each
claim can be read in its original context with its caveats.

---

## A. Perturbation datasets are far noisier than anyone reports

### A1. The foundational measurement — BENCHMARK.md line 1690

Replogle's `obs/gene_transcript` field contains the same gene hit by **two independent guide sets**
(`A1BG_P1`, `A1BG_P2`) — 789 such genes in K562, 136 in RPE1. That is the correct replicate for
"the response to knocking down gene X". They agree at:

| | K562 (789 genes) | RPE1 (136 genes) |
|---|---|---|
| raw response profile | **r = +0.0099** | +0.0828 |
| after removing gene responsiveness a(h) | +0.0051 | +0.0322 |
| mismatched (shuffled) control | +0.0047 | — |
| retrieval AUROC, matched vs 200 mismatches | **0.5438** | — |

**The attenuation ceiling for any method is sqrt(reliability) ~ 0.07 (K562), 0.18 (RPE1).** Matched
r 0.0099 against a mismatched control of 0.0047 means that at this measurement precision, "the
response to knocking down gene X" is barely a well-defined quantity.

Variance decomposition: the interaction term is 96% (K562) / 80% (RPE1) of response variance, and
~99% of that is noise. Learnable perturbation-specific signal is **~0.5% of total variance in K562**.

### A2. The six-dataset survey — BENCHMARK.md line 1743, `runpod_scale/dataset_reliability.py`

Same metric everywhere: split a perturbation's cells (or its two guides) in half, take each half's
mean profile minus control, correlate over the top 4,000 expressed genes. **Residualised** = after
removing the shared perturbation profile, i.e. the perturbation-specific part.

| dataset | cells | perts | cell-split | guide-split | residualised | **ceiling** |
|---|---|---|---|---|---|---|
| **Adamson** | 68,603 | 86 | 0.945 | — | **+0.820** | **0.91** |
| dixit_7_days | 33,013 | 10 | 0.532 | 0.429 | +0.249 | 0.50 |
| shifrut | 52,236 | 20 | 0.506 | 0.361 | +0.206 | 0.45 |
| dixit (13 d) | 19,268 | 10 | 0.243 | 0.146 | +0.059 | 0.24 |
| Replogle RPE1 | pseudobulk | 2,394 | — | 0.083 | +0.032 | 0.18 |
| **Replogle K562** | pseudobulk | 9,867 | — | **0.0099** | **+0.005** | **0.07** |

Norman was measured separately and is the second best: cell-split 0.763, **guide-split 0.808,
ceiling 0.899** (`runs/grn_benchmark/rel_norman.json`).

**Reliability spans 160x across datasets, it is a property of the DATASET not the method, and it
hard-caps every model evaluated on it. Replogle — the field's most-used benchmark — is the worst of
the six.**

### A3. Depth is not the fix — BENCHMARK.md line 1910

Subsampling Adamson's cells per perturbation: **10 Adamson cells (0.216) are ~40x more reliable than
Replogle at 100-200 cells (0.005).** More sequencing does not rescue a low-reliability screen.

### A4. Why it matters for method comparison — BENCHMARK.md line 1779

The SAME co-expression baseline scores **fold 5.24 on Adamson vs 1.13-1.48 on Replogle** — a ~4x
swing from changing only the dataset, larger than any method difference measured anywhere in this
project.

### A5. The shared-response trap — BENCHMARK.md lines 1779, 1818

High reliability is not the same as a well-posed task. In Adamson, two DIFFERENT perturbations
correlate at 0.586 raw (0.115 residualised) because nearly all of them hit the unfolded-protein
response. Co-expression's permuted-identity control there is 0.346 against a real 0.400 — **86% of
its score is perturbation-agnostic.** Always report the permuted-identity gain, not the raw score.

### A6. Files

| what | where |
|---|---|
| the survey script | `codebase/route_a/scgpt/runpod_scale/dataset_reliability.py` |
| module-level version | `.../module_reliability.py`, `runs/grn_benchmark/module_reliability.json` |
| per-dataset results | `runs/grn_benchmark/rel_{adamson,norman,dixit,dixit_7_days,shifrut}.json` |
| Replogle diagnosis | `runs/grn_benchmark/perturb_diag_k562.json` |
| the residual decomposition | `.../perturb_residual.py`, `runs/grn_benchmark/perturb_residual_{k562,rpe1}.json` |
| logs | `runs/grn_benchmark/rel_norman.log`, `module_rel.log` |
| memory | `target-is-not-reproducible.md` |

---

## B. Curated GRN databases: membership fails, sign works

### B1. First pass — no TF-target database predicts perturbation — BENCHMARK.md line 1148

`runpod_scale/db_perturb.py`, results `runs/grn_benchmark/db_perturb_k562.json`. Twelve databases
pulled live from OmniPath, scored against Replogle K562 genome-scale Perturb-seq:

| database | perturbed TFs | edges | RAW AUROC | enrichment p−q |
|---|---|---|---|---|
| DoRothEA level A (highest confidence) | 70 | 6,080 | 0.5007 | 0.15 pp |
| DoRothEA level D (lowest) | 318 | 244,289 | 0.5011 | 0.23 pp |
| CollecTRI | 448 | 62,404 | 0.5004 | 0.08 pp |
| TRRUST | 139 | 12,833 | 0.5002 | 0.04 pp |
| ExTRI | 409 | 56,860 | 0.5004 | 0.08 pp |
| TFactS | 47 | 4,939 | 0.5009 | 0.17 pp |
| RegNetwork | 38 | 2,993 | 0.5008 | 0.17 pp |
| NTNU curated | 153 | 16,309 | 0.5004 | 0.07 pp |
| our union (DoRothEA+TRRUST) | 360 | 272,846 | 0.5013 | 0.26 pp |

Enrichment of annotated targets among top-decile responders vs the bottom half: **0.03 to 0.26
percentage points**, across eight independent resources. Confidence tiers do not order.

**⚠️ This test is not interpretable as written.** It ran on Replogle K562, whose ceiling is 0.07
(section A1). A score of 0.50 there is a statement about the ruler, not about the database. It was
redone properly — see B2.

### B2. Redone on reliable data (2026-08-16) — BENCHMARK.md line 2572

`runpod_scale/netdb_lib.py` (signed-graph loaders), `netdb_perturb.py` (the test),
`netdb_summary.py` (pooling), `netdb_signclass.py` (per-class breakdown).
Databases downloaded to `data/netdb/`: SIGNOR 40,719 rows, OmniPath signed causal 138,485,
OmniPath transcriptional 131,398.

Five datasets whose responses reproduce. **Adamson had to be excluded — only 8 of its 86
perturbations appear in any of these databases**, because it perturbs translation and ER machinery,
which signalling and TF resources do not curate. That is a real selection effect: the perturbations
these databases can score are the well-studied ones.

**Membership ("are the annotated targets the big responders?") is dead.** Excess over a
permuted-source control, pooled over five datasets: **+0.0002 to +0.0011 AUROC**. Two intervals
exclude zero and both are meaningless in size.

**Direction ("which WAY does the target move?") survives, for the hand-curated resources only.**
Excess over a SIGN-SHUFFLE control, which preserves the same targets, the same measured changes and
the same mix of + and − signs, destroying only which sign goes with which target:

| database | pooled excess | 95% CI | edges | % signed |
|---|---|---|---|---|
| **SIGNOR** | **+0.0732** | [+0.024, +0.122] | 18,583 | 97.4 |
| **DoRothEA level A** | **+0.0291** | [+0.007, +0.051] | 6,080 | 96.9 |
| OmniPath signed causal | −0.0048 | [−0.032, +0.023] | 137,397 | 77.6 |
| OmniPath transcriptional | +0.0021 | [−0.020, +0.024] | 128,859 | 49.7 |
| UNION 3-step signed | **−0.0071** | [−0.010, −0.004] | — | — |

The two smallest, most heavily signed, hand-curated resources win. Every large aggregated layer gives
nothing. **Multi-step signed propagation is significantly negative** — composing signs along paths
adds more error than information.

The sign-shuffle control is what makes this trustworthy: raw, DoRothEA A scores 0.725 on Papalexi,
but its shuffled control scores 0.703, because most curated edges are activating and most responses
are downward.

### B3. The earlier sign result it replicates — BENCHMARK.md line 2475

`runpod_scale/sign_test.py`, `runs/grn_benchmark/sign_{k562,rpe1}.json` (2026-08-10). Found the sign
channel positive on Replogle first, and named SIGNOR as the next step. Balancing-free 2x2:

| | activation→up | inhibition→up | odds ratio | p |
|---|---|---|---|---|
| K562 top 10% | 0.504 (n=722) | 0.702 (n=114) | 2.31 | 7.7e-5 |
| RPE1 top 10% | 0.374 (n=163) | 0.708 (n=24) | 4.06 | 3.3e-3 |

**Its "inhibition only" sub-claim does NOT replicate** (BENCHMARK.md line 2728,
`netdb_signclass.py`): pooled odds ratio over 12 dataset x database combinations is
**0.98 [0.86, 1.10]**, 6 of 12 favouring inhibition. The aggregate sign result stands; that
mechanistic explanation for it does not.

### B4. The two things that beat the databases

* **Gene-intrinsic responsiveness** — one number per gene, ignores which gene you perturbed. Scores
  0.755 (shifrut) and 0.670 (norman) on the residual where every database scores 0.500. NOT novel:
  Crow et al. 2019 PNAS "DE prior" is the same construction (memory `responsiveness-prior-not-novel`).
* **Popularity / degree** — 0.619 (shifrut), 0.566 (norman). See `popularity-as-method` and the
  retraction in `degree-confound-retraction`.

### B5. The benchmark-disagreement result — BENCHMARK.md line 1278

DoRothEA annotation recovery and measured perturbation **rank GRN methods in opposite orders**:
co-expression 0.067 vs our model 0.167 on annotation; 2.99 vs 1.53 on perturbation. Memory
`benchmarks-rank-methods-oppositely`.

### B6. Files

| what | where |
|---|---|
| first pass (12 OmniPath DBs) | `.../db_perturb.py`, `runs/grn_benchmark/db_perturb_k562.json` |
| the 2026-08-16 test | `.../netdb_lib.py`, `netdb_perturb.py`, `netdb_summary.py`, `netdb_signclass.py` |
| its results | `runs/grn_benchmark/netdb_{papalexi,norman,dixit7,dixit13,shifrut}.json` |
| pooled table | `runs/grn_benchmark/netdb_summary.txt` |
| per-class breakdown | `runs/grn_benchmark/netdb_signclass.json` |
| logs | `runs/grn_benchmark/netdb_final.log`, `netdb_signclass.log` |
| earlier sign work | `.../sign_test.py`, `signed_probe.py`, `runs/grn_benchmark/sign_{k562,rpe1}.json` |
| raw databases | `data/netdb/{signor_human,omnipath_signed,omnipath_tf}.tsv` |
| memory | `curated-db-sign-survives.md`, `sign-channel-positive.md`, `benchmarks-rank-methods-oppositely.md`, `perturbation-residual-negative.md` |

---

## The two headlines, in plain words

**Perturbation datasets differ in reliability by 160x, and nobody reports it.** Two independent guide
sets against the same gene in Replogle K562 agree at r = 0.0099. That caps any method at about 0.07.
Adamson reaches 0.82. Which dataset you pick changes a baseline more than which method you pick —
about 4x versus anything method choice has bought in this project. Ten Adamson cells beat two hundred
Replogle cells, so it is not a sequencing-depth problem.

**Curated databases cannot tell you which genes respond, but the hand-curated ones can tell you which
way.** Membership is flat at chance across twelve resources and five datasets. Sign works: SIGNOR is
about 7 percentage points better than its own marginal, replicated across four datasets. The small,
carefully signed resources beat the big aggregated ones, and chaining signs across several steps makes
things actively worse.
