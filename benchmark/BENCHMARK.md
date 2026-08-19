> # ⚠️ READ `CONCLUSIONS.md` FIRST
>
> This file is the **chronological working record**: every experiment in the order it was run,
> including retractions and corrections that were later themselves revised. It is kept unedited so the
> reasoning is auditable, but **it is not the current position** and several statements in it are
> superseded.
>
> In particular, two statements below overstate the negative and are corrected in `CONCLUSIONS.md` §5:
> *"our model does not lead on GRN inference"* (written about one setup where the confidence intervals
> overlap — unresolved, not lost) and *"our models are not best at perturbation"* (true for top-20
> enrichment, false for whole-ranking AUROC, where our models lead every runnable method).
>
> Numbers here also mix ground truths, metrics and nulls. `CONCLUSIONS.md` §0 explains which is which.

> # 🛑 CRITICAL — 2026-08-08: A THIRD CONFOUND WAS NEVER GATED, AND IT CARRIES MOST OF THE SIGNAL
>
> **Target DEGREE in the model's own score matrix** — the column main effect, `deg(h) = Σ_g S(g,h)` —
> was never controlled. Scoring it as a probe (an IDENTICAL row for every TF, i.e. zero TF-specific
> information) gives **0.6416**, versus ours314M's 0.6297. **Paired, our model does NOT beat it:
> Δ −0.0119 [−0.0250, +0.0013] n.s., winning on only 38% of TFs.**
>
> Why it was missed: per-TF AUROC removes the TF main effect (a row constant) but NOT the target main
> effect. Degree IS the target main effect. The 2-D null controls co-expression and abundance, both
> properties of the DATA; degree is a property of the MODEL'S OUTPUT and no gate ever tested it.
>
> Under a **3-D matched null (co-expression + abundance + degree)** every model collapses:
>
> | model | 2-D (registered) | degree-only | **3-D** |
> |---|---|---|---|
> | ours314M FFN | 0.6297 | 0.6416 | **0.5199** |
> | ours1.13B FFN | 0.6429 | 0.6741 | **0.5059** |
> | scGPT attention | 0.6140 | 0.6163 | **0.5295** |
> | ours314M attention | 0.5699 | 0.5899 | **0.4987** |
> | pearson | 0.5080 | 0.5744 | 0.5109 |
>
> Gates under 3-D matching: co-expression 0.504–0.510, abundance 0.486–0.498, degree 0.503–0.515 (the
> degree gate is not perfectly closed, so the 3-D values are if anything OPTIMISTIC).
>
> **CONSEQUENCES.**
> 1. **The ranking REVERSES.** scGPT (0.5295) > ours314M (0.5199) > ours1.13B (0.5059). Every
>    "ours beats scGPT" claim in this file is suspect until re-run under the 3-D null.
> 2. **It explains the annotation/causation dissociation.** The 1.13B has the HIGHEST degree-only score
>    (0.6741) and collapses the furthest — its DoRothEA gain was largely centrality, and centrality
>    transfers poorly to perturbation. Same story, one cause.
> 3. **It is not merely annotation bias.** One could argue DoRothEA's well-studied genes are targets of
>    many TFs, so controlling degree over-controls. But on **Replogle — measured perturbation, no
>    curation provenance — degree-only scores 0.5943 on RPE1 against our model's 0.5800.** A TF-agnostic
>    score beats the model on the causal benchmark too. That is not curation bias.
> 4. **Graph propagation is explained away.** `(I − αA_tt)⁻¹A` improved everything monotonically in α,
>    but the degree control matches or beats it at every point — at high α the random walk converges to
>    its stationary distribution, identical for every TF.
>
> **DO NOT quote any 2-D number from this file as evidence of TF-specific regulatory inference until it
> has been re-run under the 3-D null.** The 2-D numbers answer "can the model rank a TF's targets above
> matched non-targets"; only the 3-D numbers answer "does it do so in a TF-SPECIFIC way", which is what
> GRN inference claims. `runpod_scale/graph_propagate.py` contains the degree control.

# The GRN benchmark — one fixed setup, every model, every probe

**This is the canonical evaluation. Do not invent another one.** Results produced any other way are not
comparable and must not be put in the same table. This file exists because the project repeatedly
produced numbers on drifting setups (different gene pools, different nulls, different estimators,
different tokenizers) and then compared them anyway.

## The fixed setup

| | |
|---|---|
| **Data** | `data/aging/aging_setty_schema.h5ad` — RAW integer counts, 19,823 cells x 33,538 genes |
| **Cells** | 600, sampled with `SEED = 20260801` (fixed; never resample) |
| **Pool** | 4,951 targets x 87 TFs |
| **Ground truth** | ENETS2 (`enets2_edges.tsv`), chromatin/general factors excluded (`EXCLUDE_TFS`) |
| **Nulls** | 1-D = co-expression matched · **2-D = co-expression + log-occurrence matched (headline)** |
| **Null test** | 500-permutation label test |
| **Artifact** | `native600.npz` — the frozen benchmark input |

**Why raw counts.** Every model must tokenize the SAME cells the way it was trained. The older eval
cache stored per-cell QUANTILE bins over the top-512 genes by raw expression, which destroys absolute
expression — Geneformer's `expression / gene_median` ranking is unrecoverable from it. Feeding our
tokenization to another model measures the tokenizer, not the model.

**Why this pool.** A gene is in the pool only if it is (a) in the dataset, (b) in scGPT's vocab, (c) in
the shared Geneformer/MaxToki 20,275-token Ensembl vocab, and (d) expressed in >= 10 of the 600 cells.
So every model can score every pair. Geneformer and MaxToki share an identical tokenizer, so one
Ensembl tokenization serves both.

## Native tokenization per family

| family | encoding |
|---|---|
| ours / GPL / scGPT | `scale_lib.tokenize_csr_row` — top-512 by raw expression, per-cell quantile bins |
| Geneformer / MaxToki | counts to 10k, divided by corpus gene median, ranked descending, top-512 Ensembl tokens |

Sequence length is matched at 512 for every model so context length is not a confound; the ORDERING
stays native. Consequence to remember: the two families therefore see DIFFERENT gene sets per cell
(top-512 by raw expression vs by median-normalised expression). That is inherent to doing it correctly.

## Reporting rules (non-negotiable)

1. **Layered probes (attention, FFN) report DEPTH-FAIR EXCESS** = `best_layer − E[best of N | null]`.
   Never a raw best layer alone — it is a max over N draws, so deeper models win for free.
2. **Unlayered probes (cosine) report AUROC directly** (N=1, so excess = AUROC − 0.5).
3. **Always quote `layers z>2`** alongside excess — concentration matters as much as peak.
4. **The across-layer average is only for probe COMBINATION**, never as a headline. It assumes signal
   is uniform over depth, which is false, and it has reversed a ranking.
5. **Both null gates must be reported and must be ~0.5.** If either leaks, the run is invalid.
6. FFN-interaction exists ONLY for bilinear architectures (ours, GPL). scGPT, Geneformer, MaxToki and
   STATE have standard FFNs — that cell is empty, not zero.

## Reproduce

```bash
python runpod_scale/native_prep.py \
  --h5ad .../aging_setty_schema.h5ad --cells 600 \
  --vocab vocab.json --enets2 enets2_edges.tsv --out native600.npz

python runpod_scale/cross_model_attention.py --prep native600.npz --vocab vocab.json --out attn.json
python runpod_scale/score_2d.py --setup ... --npz-glob ... --cache ... --vocab ...   # strict null
python runpod_scale/combine_2d.py --setup ... --npz-glob ... --cache ... --vocab ... # combination
```


### BREADTH SCAN — all 13 checkpoints, 2-D strict null (registered retroactively 2026-08-06)

The frozen 600-cell ENETS2 setup at the top of this file, every probe each architecture exposes.
**This ran on 2026-08-02 and was never written down** — the npz artifacts were in a temp dir that has
since been cleared, and the numbers survived only in the session transcript. Recorded here so that
cannot happen again. Absolute AUROC, chance = 0.5000. **Gates PASS: co-expression 0.5005, abundance
0.5004.**

| model | cosine | attn best | *E[best of N]* | z>2 | FFN best | *E[best of N]* | z>2 |
|---|---|---|---|---|---|---|---|
| **ours314M** | 0.5011 | 0.5689 | *0.5395* | 5/24 | **0.5958** | *0.5395* | **6/24** |
| Geneformer-30M | **0.5495** | 0.5402 | *0.5355* | 1/18 | — | — | — |
| scGPT | **0.5489** | 0.5661 | *0.5333* | 3/12 | — | — | — |
| ours52M/71k | 0.4953 | **0.5706** | *0.5290* | 2/8 | 0.5198 | *0.5282* | 0/8 |
| MaxToki-1B | 0.5366 | 0.5083 | *0.5369* | 0/20 | — | — | — |
| Geneformer-V2-104M | 0.5366 | 0.5480 | *0.5314* | 2/12 | — | — | — |
| MaxToki-217M | 0.5332 | 0.5126 | *0.5308* | 0/11 | — | — | — |
| GPL-3M | 0.5229 | 0.5024 | *0.5287* | 0/8 | 0.5221 | *0.5287* | 0/8 |
| STATE-SE-600M | 0.5223 | 0.5216 | *0.5129* | 3/16 | — | — | — |
| GPL-OPT52M | 0.5166 | 0.5113 | *0.5280* | 0/8 | 0.5206 | *0.5287* | 0/8 |
| UCE-100M (4L) | n/a | 0.5252 | *0.5097* | 1/4 | — | — | — |
| GPL-71k | 0.5153 | 0.5236 | *0.5290* | 0/8 | 0.5239 | *0.5290* | 0/8 |
| GPL-1M | 0.5143 | 0.5292 | *0.5284* | 0/8 | 0.5259 | *0.5285* | 0/8 |

* **5 of 13 attention results sit BELOW their own null ceiling** — MaxToki-1B, MaxToki-217M, GPL-3M,
  GPL-OPT52M, GPL-71k. MaxToki-1B's 0.5083 against E[best of 20] = 0.5369: twenty layers of pure noise
  would beat it. Their "positive" AUROCs are layer selection, not signal.
* **The highest RAW attention number is ours52M/71k's 0.5706**, above ours314M (0.5689) and scGPT
  (0.5661) — on 8 layers against 24 and 12, so its ceiling is only 0.5290 and it lands mid-table on
  excess. This row is the concrete reason rule 1 exists.
* **The null ceiling scales with depth exactly as predicted:** 0.5097 (4L) → 0.5290 (8L) → 0.5333 (12L)
  → 0.5395 (24L). A 24-layer model is handed ~0.03 AUROC free.
* **In the FFN column only ours314M clears its ceiling** (0.5958 vs 0.5395, 6/24 layers significant);
  every GPL variant's FFN is below its own null.
* **Cosine splits the families**: Geneformer-30M 0.5495 and scGPT 0.5489 lead; ours are at/below chance
  (0.5011, 0.4953). Published SCFMs put regulatory structure in the EMBEDDING, ours in the COMPUTATION.
* ⚠️ **NOT comparable to the DoRothEA tables below** (600 vs 2,500 cells, 4,951×87 vs 11,741×654,
  ENETS2 vs DoRothEA∪TRRUST). Only 52 TFs survive pairing on ENETS2 — nothing here separates two
  models significantly. It is a breadth scan, not a head-to-head.

## Registered result — paired head-to-head (2026-08-03)

DoRothEA∪TRRUST ground truth · 2,500 cells · **176 paired TFs** · 5,000-resample bootstrap.
Paired: identical TFs and matched pairs for every model (validity = AND over model coverage), with
probe/layer selection recomputed INSIDE each resample so the CI carries the selection variance.
**Gates PASS**: co-expression 0.5052 (z=+0.54), abundance 0.4967 (z=−0.35).

| model | best-extraction excess | 95% CI | via | peak AUROC |
|---|---|---|---|---|
| **ours314M** | **+0.1120** | [+0.0928, +0.1313] | **bilinear FFN** | **0.6297** |
| scGPT | +0.0990 | [+0.0790, +0.1184] | attention | 0.6140 |
| Geneformer-30M | +0.0785 | [+0.0616, +0.0969] | attention | 0.5931 |

| pair | Δ | 95% CI | verdict |
|---|---|---|---|
| ours314M vs Geneformer-30M | +0.0335 | [+0.0135, +0.0535] | **SIGNIFICANT** (survives Bonferroni/3) |
| ours314M vs scGPT | +0.0130 | [−0.0099, +0.0362] | n.s. |
| Geneformer-30M vs scGPT | −0.0205 | [−0.0417, +0.0014] | n.s. |

Robust to dropping hub TFs (>30% positives): +0.1138 / +0.0986 / +0.0801, identical verdicts.

**Read it as:** ours314M *matches scGPT and beats Geneformer-30M via a bilinear FFN interaction they
do not have* — trained on 22M cells, LESS than scGPT (33M), Geneformer-30M (30M), Geneformer-V2
(104M) or MaxToki (175M). On **attention**, the probe all three share, ours314M is THIRD (+0.0498 vs
scGPT +0.0991, Geneformer +0.0751). Without the FFN it is +0.0550 and significantly BEHIND both.

**TF COUNT, NOT CELL COUNT, IS THE POWER CONSTRAINT.** AUROC is a mean over per-TF AUROCs, so TFs are
the replicates. On ENETS2 only 52 TFs survive pairing and NOTHING separates the three (CI half-width
±0.029 vs gaps of 0.002–0.016). Report ENETS2 and DoRothEA∪TRRUST SIDE BY SIDE — they disagree, and
DoRothEA contains co-expression-inferred edges (circularity risk the 2-D matching does not fully
remove, since it controls the co-expression VALUE in these cells, not the edge's provenance).
The GT file is `dorothea_trrust_union_immune.tsv`; the `_immune` label is unexplained.


### ours314M vs scGPT — SIGNIFICANT (2026-08-03, registered)

Pairing on the two models being compared (ours∩scGPT coverage — they share a tokenizer, so their
coverage is IDENTICAL and the pairing is exact). Restricting further to Geneformer's coverage is an
arbitrary third-party constraint for this comparison and costs 21% of the TFs (212 -> 176).
**Gates PASS on this mask**: co-expression 0.5033 (z=+0.54), abundance 0.4946 (z=−0.67).

| model | excess | 95% CI | via | peak AUROC |
|---|---|---|---|---|
| **ours314M** | **+0.1348** | [+0.1185, +0.1511] | bilinear FFN | **0.6508** |
| scGPT | +0.1031 | [+0.0855, +0.1202] | attention | 0.6163 |

**Δ = +0.0317 [+0.0130, +0.0507], P(ours>scGPT) = 0.999 — SIGNIFICANT on THIS dataset** (212 TFs).

⚠️ **REPLICATION ON A SECOND TISSUE (gut, 2026-08-04) IS PARTIAL — the significance does NOT
generalise.** Gates on the gut pool pass (co-expression 0.5009, abundance 0.4886).

| | aging (212 TFs) | gut (145 TFs) |
|---|---|---|
| ours314M | +0.1348 [+0.1185, +0.1511] | +0.1118 [+0.0923, +0.1324] |
| scGPT | +0.1031 [+0.0855, +0.1202] | +0.0959 [+0.0755, +0.1172] |
| **Δ** | **+0.0317 [+0.0130, +0.0507] SIG** | **+0.0159 [−0.0062, +0.0406] n.s.** |

REPLICATES: both models' absolute levels; which probe wins each (ours FFN 0.6508/0.6266, scGPT
attention 0.6163/0.6130); the DIRECTION (P(ours>scGPT)=0.917 on gut).
DOES NOT REPLICATE: the significance — the margin halves and the CI crosses zero.

**POOLED ACROSS BOTH TISSUES (357 (dataset,TF) units, global probe/layer selection recomputed inside
each resample):**

| model | excess | 95% CI |
|---|---|---|
| **ours314M** | **+0.1225** | [+0.1098, +0.1355] |
| scGPT | +0.0986 | [+0.0855, +0.1118] |

**Δ = +0.0240 [+0.0094, +0.0386], P=0.999 — SIGNIFICANT across tissues.**

**Correct claim: pooled over aging + gut, ours314M significantly outperforms scGPT (Δ +0.024), via a
bilinear FFN interaction scGPT lacks. Per-tissue it is significant on aging (+0.0317) and not on gut
(+0.0159).**

⚠️ **n=2 TISSUES CANNOT ESTABLISH GENERALISATION.** The pooled bootstrap resamples (dataset,TF) units
as exchangeable, which propagates WITHIN-tissue noise but cannot estimate BETWEEN-tissue variance —
and the per-tissue effects differ by 2x. The proper random-effects analogue is a CLUSTER bootstrap
over datasets, which is not estimable from two clusters. State "across aging and gut", never
"across tissues" generally. A third tissue (lung_airway, on disk) is the cheap next step.

ROBUSTNESS — the advantage is NOT a high-abundance/housekeeping artifact; it GROWS without them:

| pairs | TFs | ours | scGPT | Δ | 95% CI | |
|---|---|---|---|---|---|---|
| all ours∩scGPT | 212 | +0.1348 | +0.1031 | +0.0317 | [+0.0130, +0.0507] | SIG |
| excl. top-10% abundance | 148 | +0.1438 | +0.0965 | +0.0472 | [+0.0208, +0.0746] | SIG |
| excl. top-25% abundance | 95 | +0.1127 | +0.0740 | +0.0387 | [+0.0085, +0.0663] | SIG |

scGPT is the one that leans on abundant genes (0.1031 -> 0.0740 when the top quartile is dropped);
ours314M holds. Note the 3-model mask gives Δ +0.0130 (n.s.) — the comparison IS sensitive to which
pairs are included, so always state the mask.


### vs CLASSICAL / SOTA GRN inference (2026-08-04, registered)

Same 2,500 cells, same 11,741-target × 654-TF pool, same 212 paired TFs. Classical methods run on the
expression matrix only (log1p-CPM from raw counts). TWO rulers: RAW AUROC (what the GRN literature
quotes) and 2-D matched (co-expression + abundance controlled).

| method | kind | RAW AUROC | matched | excess |
|---|---|---|---|---|
| **ours314M : FFN** | model | **0.6606** | **0.6508** | **+0.1348** |
| **scGPT : attention** | model | **0.6387** | 0.6163 | +0.1030 |
| ours314M : attention | model | 0.5937 | 0.5896 | +0.0736 |
| pearson (co-expression) | classical | 0.5557 | 0.5099 | +0.0099 |
| scGPT : cosine | model | 0.5438 | 0.5240 | +0.0235 |
| GRNBoost2 @200 trees | classical | 0.5247 | 0.4965 | −0.0035 |
| GENIE3 @200 trees | classical | 0.5157 | 0.4634 | −0.0366 |
| partial correlation | classical | 0.5031 | 0.4846 | −0.0154 |
| ours314M : cosine | model | 0.5029 | 0.5037 | +0.0035 |

* Models beat the best classical method by **~0.11 raw AUROC**, on the literature's own metric.
* **Neither tree ensemble beats plain Pearson** (GENIE3 0.5157, GRNBoost2 0.5247 vs 0.5557). This
  REPRODUCES BEELINE (Pratapa 2020, Nat Methods): on real scRNA-seq these methods sit near random and
  correlation is a stubborn baseline. Our GENIE3 is inside the published 0.50–0.60 band, so the setup
  is not handicapping it.
* **The two rulers separate the families.** Every classical method collapses to ≤0.51 matched (three
  go BELOW chance) because co-expression is what they compute. ours314M barely moves
  (0.6606 → 0.6508): its signal is essentially ORTHOGONAL to co-expression.
* **GENIE3 is CONVERGED**: 30 → 200 trees moves raw AUROC by −0.0019 (edge weights change, r=0.81,
  but their RANKING does not). The canonical 1000-tree run (~2.4 h) buys nothing — do not rerun it.
* AUROCs are NOT comparable across papers (different data/ground truth/gene sets). The valid claim is
  "on these cells with this ground truth", not "0.66 beats the literature's 0.59".

Cost note: GENIE3 @200 = 27.8 min, GRNBoost2 @200 = 47 min on 10 cores (`classical_grn.py`).
Inverting the parallelism (single-threaded trees + one pool over targets) gave NO speedup — the cores
were already saturated; tree count is the only lever.


### SIX-TISSUE REPLICATION — ours314M > scGPT GENERALISES (2026-08-04, registered)

Six tissues, DoRothEA∪TRRUST, 2,500 cells each (lung 3,600), paired bootstrap per tissue with
probe/layer selection recomputed inside every resample.

| tissue | TFs | ours314M | scGPT | Δ | 95% CI | |
|---|---|---|---|---|---|---|
| aging | 212 | 0.1348 | 0.1031 | +0.0317 | [+0.0130, +0.0507] | SIG |
| gut | 145 | 0.1118 | 0.0959 | +0.0159 | [−0.0062, +0.0406] | n.s. |
| lung | 259 | 0.0896 | 0.0417 | +0.0479 | [+0.0307, +0.0649] | SIG |
| agingmds | 213 | 0.1380 | 0.0875 | +0.0505 | [+0.0313, +0.0705] | SIG |
| cd34 | 201 | 0.1283 | 0.0662 | **+0.0621** | [+0.0411, +0.0833] | SIG |
| pancreas | 145 | 0.1338 | 0.0886 | +0.0452 | [+0.0233, +0.0659] | SIG |

* **POOLED (1,175 dataset×TF units): Δ +0.0383 [+0.0295, +0.0470] — SIGNIFICANT**
* **RANDOM-EFFECTS over 6 tissues (the "new tissue" question): Δ +0.0422 [+0.0252, +0.0592] —
  SIGNIFICANT, 6/6 same sign, 5/6 individually significant.** This is the test that FAILED at n=3
  (t_crit df=2 = 4.303); at n=6 t_crit = 2.571 and the interval clears zero.
* **LEAVE-ONE-TISSUE-OUT: significant in all six**, incl. dropping agingmds (possible donor overlap
  with aging) and cd34 (largest effect). No single tissue carries the result.
* CD34 was pre-flagged as a weak-signal substrate; it gave the LARGEST effect (+0.0621), i.e. the
  prior caveat was wrong in the model's favour.

**PSEUDO-REPLICATION AVOIDED:** `_setty_sub` and `setty_xstate` are the SAME Setty hematopoiesis data
as `setty19_cd34_bm` (both 2,515 x 14,319 subsets). Only one was used. Counting them separately
would have inflated n without adding information. Excluded for non-integer counts / no symbol
overlap: k562, LARRY, fetal_gut; endocrinogenesis errored.

**Claim now defensible: pooled and per-tissue, ours314M significantly outperforms scGPT on GRN
recovery (Δ ≈ +0.04), consistently across six tissues, via a bilinear FFN interaction scGPT lacks.**
Still true that on ATTENTION (the shared probe) scGPT is competitive; the advantage is the FFN.
Still true that ENETS2 (52 TFs) shows nothing — the ground truth matters.


### ⭐ HELD-OUT CAUSAL VALIDATION — Replogle CRISPRi (2026-08-04, registered)

The first test in this project that is NOT association-against-annotation. Edges inferred on
aging/gut/lung tissue are asked to predict which genes actually MOVE when a TF is knocked down, in
two cell lines the models never saw for this purpose. The evaluated object is the EDGE SCORE MATRIX,
so foundation models, co-expression and GENIE3 compete on identical terms.

Protocol (pre-registered before looking at results): layer fixed on the DoRothEA benchmark and NEVER
chosen on Replogle · positives = top decile of |knockdown effect| · negatives matched on the SCREEN'S
OWN co-expression + abundance · bootstrap over TFs.

| method | K562 genome-wide (460 TFs) | RPE1 essential (130 TFs) |
|---|---|---|
| **ours314M · FFN** | **0.5315** [0.5282, 0.5348] | **0.5800** [0.5722, 0.5878] |
| scGPT · attention | 0.5233 [0.5204, 0.5264] | 0.5707 [0.5636, 0.5779] |
| ours314M · attention | 0.5228 [0.5199, 0.5257] | 0.5648 [0.5588, 0.5708] |
| pearson | 0.5112 [0.5091, 0.5132] | 0.5352 [0.5299, 0.5405] |
| GENIE3 | 0.4966 [0.4948, 0.4984] | 0.4990 [0.4939, 0.5043] |
| ours314M · cosine | 0.5009 | 0.4985 |
| partial correlation | 0.4966 | 0.4926 |
| scGPT · cosine | 0.4931 | 0.4855 |

* **IDENTICAL ordering in two independent cell lines**, with our FFN's CI excluding scGPT's in both.
* **GENIE3 is at/below chance on causal prediction in both** while our FFN reaches 0.58 on RPE1 —
  a larger gap than on the association benchmark.
* This VINDICATES the DoRothEA result: the ranking is not an artifact of literature-curation bias,
  it transfers to perturbation.
* Absolute effects are modest (0.53–0.58) because knockdown response is dominated by INDIRECT
  cascades; no direct-edge method should be expected to do much better. Small-but-real.

**TWO TRAPS THIS NEARLY FELL INTO — both would have produced a false positive:**
1. The 201-perturbation subset (`state_st_activations`) yields only 11 usable TFs, mostly core
   transcription machinery (ELL, GTF2A1, UPF1/2, SMG6) — everything sat at chance. That null was
   LOW POWER, not absence of effect. Use the FULL screens (figshare 20029387, the *_bulk_* files:
   K562_gwps 0.37 GB, rpe1 0.10 GB — NOT the 66 GB single-cell versions).
2. Choosing the best layer PER TF on the test data gave ours314M 0.5382 vs 0.5083 fixed — 0.03 of
   pure selection. LOTO layer selection on Replogle scores 0.4877, i.e. no layer is consistently
   better for this task, so the fixed-from-DoRothEA layer is correct and not a handicap.

**DATA GOTCHA:** the bulk matrices contain `inf` entries (~0.01%). They propagate NaN through the
z-scoring and silently wipe out EVERY TF's matched set (0 TFs, all-NaN output). Filter non-finite
genes first. Also legacy anndata layout: gene names live in `var/__categories/gene_name` + integer
codes, and the perturbed gene is field 1 of `obs/gene_transcript` ("0_A1BG_P1_ENSG...").

### OPERATING CHARACTERISTIC — what the AUROC actually buys (2026-08-06, registered)

`runpod_scale/roc_shape.py`. Regenerated the aging/2,500-cell prep + probes from scratch and
**reproduced every registered AUROC exactly** (ours FFN 0.6508 L9, ours attention 0.5896 L12, ours
cosine 0.5037, scGPT attention 0.6163 L4, scGPT cosine 0.5240, pearson 0.5099 — 212 TFs, 18,299
matched pairs). The scalar was then decomposed into the curve it comes from.

| method | AUROC | TPR@FPR1% | @5% | @10% | mean TPR over FPR≤10% |
|---|---|---|---|---|---|
| **ours314M FFN** | **0.6508** | 0.148 | **0.194** | **0.263** | **0.1961** |
| scGPT attention | 0.6163 | 0.124 | 0.163 | 0.227 | 0.1665 |
| ours314M attention | 0.5896 | 0.133 | 0.166 | 0.228 | 0.1704 |
| pearson | 0.5099 | 0.053 | 0.074 | 0.110 | 0.0761 |

**Chance for the last column is 0.05, NOT 0.5** — it is a mean height over FPR∈[0,0.1], not a
rescaled area. Easy to misreport.

* **The error is overwhelmingly FALSE-NEGATIVE dominated.** Recovering 26% of true edges already costs
  a 10% false-positive rate on co-expression+abundance-matched negatives. There is no threshold that
  gives both.
* **But the ranking is early-rising, not diffuse.** Against a binormal ROC with the same AUROC
  (d′ = √2·Φ⁻¹(AUC) = 0.548) — i.e. what a uniform shift of every edge would produce — the real curve
  is **1.42× at FPR 5%** and 1.13× at 10%. A confidently-detected subset exists.
* **Real-prevalence precision (full unmatched pool, 132 TFs with ≥10 annotated targets, base rate
  6.4%):** top-10 per TF 16.3% precision / 3.2% recall / **2.55×** enrichment; top-50 14.1% / 12.1% /
  2.20×; top-500 9.2% / 58.0% / 1.44×. **Enrichment ceiling is ~2.5×.** This is a ranking that
  concentrates true edges at the top, not a classifier that can be thresholded into a clean network.

⚠️ **DO NOT READ THE ROC BELOW FPR ≈ 0.05.** The median TF has only **22** matched negatives (min 3,
max 3189), so the vertically-averaged curve there is interpolation between (0,0) and the first real
point. Taken at face value it claims 6.9× over the diffuse reference at FPR 0.005 — an artifact.
The interpolation-free version of the same claim is the **clean-hit rate** = fraction of positives
outranking EVERY matched negative for their TF: **ours FFN 14.5%, scGPT 12.1%, pearson 5.1%, chance
6.8%, null 95th pct 8.1%** — so ours is a real **2.14×**, and pearson is below chance. Quote this
statistic, not the low-FPR curve.

### IMPROVING THE PROBE ON THE EXISTING MODEL (2026-08-06, registered)

Four attempts to beat the 0.6508 FFN probe without scaling the model. Same frozen setup, same 2-D
matched sets, 212 TFs. **One wins, one is null, two are refuted.** Reps regenerated from scratch
reproduced the registered 0.6508 at L9 exactly, so all four sit on a verified baseline.

| idea | script | result | verdict |
|---|---|---|---|
| **6 · combine across a probe's LAYERS** | `crosslayer_loto.py` | **0.6698** vs 0.6508 | **WIN, Δ +0.0191 [+0.0061, +0.0320], P=0.998, 65% of TFs** |
| 4 · context-stratified reps (15 clusters) | `context_reps.py` | 0.6676 vs 0.6623 | NULL — parity |
| 1 · in-silico knockdown | `insilico_ko.py` | 0.5276 vs 0.6382 | real but far behind |
| 5 · centre reps before normalising | `context_reps.py` | 0.5672 vs 0.6508 | REFUTED |
| 3 · per-target column contrast | inline | 0.5529 vs 0.6508 | REFUTED |

**IDEA 6 — the one that works. IT IS NOT AN FFN METHOD.** It takes ANY stack of per-layer score
matrices and combines them; it was first tested on ours314M's FFN stack only because that is ours314M's
best probe. It applies unchanged to any model's ATTENTION stack (scGPT 12 layers, Geneformer-30M 18,
MaxToki-1B 20, GPL 8) — see the big-substrate table below, where every model gets it. It does NOT
apply to cosine, which is unlayered (N=1, nothing to combine). Mechanism: z-score each layer's scores
within each TF's matched set (a no-op for a single layer, since per-TF AUROC is invariant to monotone
within-row transforms; it only puts the layers on a common scale), then fit one logistic weight per
layer LEAVE-ONE-TF-OUT. Strongest regularisation
won (C=0.01). Both sides of the comparison are LOTO-honest, and the LOTO layer choice picked L9 for
every held-out TF, so the honest baseline equals the registered 0.6508 with no selection to subtract.
**The UNIFORM mean across layers is catastrophic (0.5690)** — most layers are noise, and the gain comes
specifically from learning which to trust. Note this readout is SUPERVISED (LOTO); it must not be put
in the same column as the unsupervised probes without that label. **Not yet replicated on a second
tissue or on Replogle — do that before promoting it to the headline.**

**⭐ IDEA 6 REPLICATES ACROSS SIX TISSUES (2026-08-07).** `combiner_tissues.py`. Each tissue gets its
own prep (2,500 cells, DoRothEA∪TRRUST), its own ours314M FFN tensor, its own 2-D matched sets, and
its own LOTO-fitted combiner. Baseline on both sides is the LEAVE-ONE-TF-OUT best layer, not the
circular one. **All 12 gates pass** (co-expression 0.4984–0.5080, abundance 0.4886–0.5007).

| tissue | TFs | best layer (honest) | + combiner | Δ | 95% CI | |
|---|---|---|---|---|---|---|
| aging | 212 | 0.6508 | 0.6698 | +0.0191 | [+0.0061, +0.0320] | SIG |
| gut | 145 | 0.5985 | 0.6635 | **+0.0650** | [+0.0422, +0.0901] | SIG |
| lung | 237 | 0.5958 | 0.6064 | +0.0106 | [−0.0038, +0.0253] | n.s. |
| pancreas | 145 | 0.6533 | 0.6712 | +0.0178 | [+0.0028, +0.0324] | SIG |
| agingmds | 213 | 0.6378 | 0.6666 | +0.0288 | [+0.0158, +0.0417] | SIG |
| cd34 | 201 | 0.6361 | 0.6663 | +0.0302 | [+0.0141, +0.0466] | SIG |

* **POOLED (1,153 tissue×TF units): +0.0267 [+0.0203, +0.0332] SIG**
* **RANDOM EFFECTS (n=6, t_crit 2.571): +0.0286 [+0.0083, +0.0488] SIG — 6/6 same sign, 5/6
  individually significant.** As with the ours-vs-scGPT six-tissue result, this test was **n.s. at
  n=4** (+0.0281 [−0.0114, +0.0677], t_crit 3.182) and cleared only at n=6. Tissue count is again the
  binding constraint, not effect size.
* **LEAVE-ONE-TISSUE-OUT: significant in all six** (+0.0213 … +0.0322). No single tissue carries it —
  including dropping gut, the +0.0650 outlier.
* Between-tissue spread is 6x (lung +0.0106 to gut +0.0650), which is why the pooled CI is much
  tighter than the random-effects CI. **Quote the random-effects number for "will it hold on a new
  tissue"; the pooled one propagates within-tissue noise only.**

**Caveat unchanged: this is a SUPERVISED (LOTO-fitted) readout** and must be labelled as such rather
than placed in the same column as the unsupervised probes. **Still not run on Replogle** — the causal
test is the remaining axis.

**IDEA 4 — null, and the first reading of it was WRONG.** Raw numbers (context_max 0.6410,
context_mean 0.6460 vs global 0.6508) looked like a clear negative. They were a coverage artifact:
each context matrix is only estimable where both genes appear in >=3 cells of that cluster (3–25% of
pairs per context), and zero-filling the rest creates ties that deflate AUROC. Restricted to pairs
where the context matrices are defined (93.9% of benchmark-valid pairs, 187 TFs): global 0.6623,
context max 0.6621 (Δ −0.0002), context mean 0.6676 (**Δ +0.0054 [−0.0002, +0.0114], does NOT clear
zero**). Verdict: parity. The dilution hypothesis is not supported, but neither is "context is worse".
ALWAYS coverage-match before reading a per-context comparison.

**IDEAS 5 AND 3 — two variants of the same wrong intuition.** Both assumed that a dominant shared
component (the mean gene direction; the per-target mean response) is an abundance-carrying nuisance
worth removing. Both destroy the signal: centring gives 0.5672 at its best layer and 0.4945 averaged
over layers — mostly BELOW chance; per-target contrast gives 0.5529. A gene that responds to many TFs
really is more often an annotated target. Do not "clean" these matrices.

**IDEA 1 — low power first, then honest.** The headline run returned 0.5103 with 3% coverage: a
256-cell panel cannot observe most (TF,target) pairs, so 97% of the matrix was zeros and the AUROC was
computed on ties — the same uninformative-null trap as the 201-perturbation Replogle subset. Re-scored
on the pairs it actually measured (74 TFs, 3,003 pairs): |Δŷ| **0.5276 [0.5041, 0.5500]**, above
chance, against **0.6382 [0.6076, 0.6681]** for the weight-read FFN on those identical pairs. Signed
Δŷ is at chance (0.5062), so the direction of response carries nothing. Reading the weights beats
simulating the model by ~0.11 — a bigger panel would sharpen the estimate but would have to close a
very large gap.

**REUSABLE:** `context_reps.py --reps-cache` stores the accumulated per-gene contextual reps (24
layers global + 15 contexts at L9, pool+TF genes only, ~2 GB). The forward pass is ~30 min and is
identical for every downstream variant, so any new rep-space idea is now minutes of work.
**MEMORY TRAP:** holding the 24-layer rep tables on the accelerator during the matrix phase thrashed
this box at ~7 min/layer; moving them to CPU and paging one in at a time restored ~1.5 min/layer.

### ⭐ BREADTH SCAN REDONE ON THE BIG SUBSTRATE (2026-08-06) — CORRECTS THE ENETS2 SCAN

The 600-cell ENETS2 breadth scan re-run on the canonical 2,500-cell / 11,741×654 / DoRothEA∪TRRUST
setup, so it is finally comparable to every other number in this file. Same 2-D strict null. AND-mask
over all 10 models → **176 paired TFs, 11,943 pairs. Gates PASS: co-expression 0.5052, abundance
0.4967** (identical to the registered 3-model mask). `score_allmodels.py`; ours314M's FFN reproduces
the registered 0.6297 for this mask exactly.

| model | cosine | attn best | *E[best of N]* | z>2 | FFN best | **+ idea-6 combiner** |
|---|---|---|---|---|---|---|
| **ours314M** | 0.5127 | 0.5699 | *0.5189* | 9/24 | **0.6297** | **0.6419** (ffn) |
| gpl1M | 0.4985 | 0.6026 | *0.5138* | 6/8 | — | **0.6452** (attn) |
| MaxToki-1B | 0.5129 | 0.5925 | *0.5181* | 12/20 | — | 0.6286 |
| scGPT | 0.5001 | 0.6140 | *0.5163* | 6/12 | — | 0.6277 |
| Geneformer-V2-104M | 0.5120 | 0.6098 | *0.5162* | 10/12 | — | 0.6206 |
| gpl71k | 0.5123 | 0.5677 | *0.5139* | 1/8 | — | 0.6117 |
| Geneformer-30M | **0.5337** | 0.5931 | *0.5181* | 18/18 | — | 0.6076 |
| ours52M/71k | 0.4958 | 0.5602 | *0.5139* | 3/8 | 0.5482 | 0.5995 (attn) |
| gpl3M | 0.5018 | 0.5597 | *0.5138* | 5/8 | — | 0.5885 |
| MaxToki-217M | 0.5252 | 0.5532 | *0.5155* | 5/11 | — | 0.5706 |

**1. THE "BELOW THEIR OWN NULL" RESULT WAS A PROPERTY OF THE ENETS2 SUBSTRATE, NOT OF THE MODELS.**
On 600-cell ENETS2, MaxToki-1B (0/20 layers z>2), MaxToki-217M (0/11), gpl3M, gpl71k and gpl-OPT52M
(0/8) all sat below their null ceiling. Here **every one of them is alive**: MaxToki-1B 0.5925 with
12/20 significant layers, gpl1M 0.6026 with 6/8. Null ceilings fell from 0.529–0.539 to 0.514–0.519
because 176 TFs and 11,943 pairs tighten the null. Do NOT repeat "5 of 13 attention results are below
their own null" without naming ENETS2.

**2. THE FIELD COMPRESSES.** On ENETS2 ours314M's 0.5958 led by a wide margin. Here the top six sit
between 0.60 and 0.65 and are mostly statistically indistinguishable.

**3. IDEA 6 HELPS EVERY MODEL AND THEREFORE IS NOT A COMPETITIVE ADVANTAGE.** Lifts: gpl71k +0.0441,
gpl1M +0.0426, ours52M +0.0393, MaxToki-1B +0.0361, gpl3M +0.0289, MaxToki-217M +0.0174,
scGPT +0.0137, Geneformer-30M +0.0145, Geneformer-V2 +0.0109, **ours314M only +0.0123**. The lift is
LARGEST for the models we were ahead of, so applying it fairly ERODES our lead rather than extending
it. Idea 6 is a better readout of any layered probe, not evidence about ours314M.

**4. ⚠️ THE GPL ROWS WERE INVALID — FOUND AND FIXED 2026-08-06. ours314M IS FIRST.**
`cross_model_attention.OursAdapterNative.attn` hand-rolls a transformer block and, for kind="gpl",
omitted BOTH RoPE-on-rank and the causal mask. GPLTensor has NO value embedding, so RoPE is the ONLY
channel through which expression reaches a GPL model — dropping it meant NO EXPRESSION ENTERED, and
what was scored is the static, context-free bilinear form `e_g^T Wq^T Wk e_h` on the trained gene
embeddings. Real quantity, but not the model's attention and not comparable to any other row.
**This defect is pre-existing: every GPL number in the ENETS2 breadth scan carries it too.**
`gpl_attn_fixed.py` runs the true forward; its `--mode buggy` reproduces the defective path exactly
(0.6026 / 0.6452), which is how the diagnosis was confirmed.

| gpl1M | attn best | + combiner |
|---|---|---|
| buggy path | 0.6026 | 0.6452 |
| **correct forward** | 0.5649 | **0.6049** |

Paired correct − buggy: **−0.0403 [−0.0591, −0.0208]**. gpl1M falls from 1st to 6th.

**CORRECTED leaderboard** (176 TFs, best readout + combiner): ours314M ffn **0.6419** · MaxToki-1B
0.6286 · scGPT 0.6277 · Geneformer-V2 0.6206 · Geneformer-30M 0.6076 · gpl1M 0.6049 · ours52M 0.5995 ·
gpl3M 0.5920 · gpl71k 0.5713 · MaxToki-217M 0.5706.

| comparison | Δ | 95% CI | |
|---|---|---|---|
| ours314M − MaxToki-1B | +0.0134 | [−0.0058, +0.0333] | n.s. |
| ours314M − scGPT | +0.0142 | [−0.0119, +0.0395] | n.s. |
| ours314M − Geneformer-V2-104M | +0.0213 | [−0.0039, +0.0452] | n.s. |
| ours314M − Geneformer-30M | +0.0343 | [+0.0069, +0.0600] | **SIG** |
| ours314M − gpl1M (corrected) | +0.0370 | [+0.0105, +0.0631] | **SIG** |
| ours314M − ours52M / gpl3M / gpl71k / MaxToki-217M | +0.042 … +0.071 | all exclude 0 | **SIG** |

*"Matches scGPT and beats Geneformer-30M"* survives, and ours314M is top of the corrected board —
though not significantly ahead of MaxToki-1B, scGPT or Geneformer-V2.
**Idea 6's "helps everyone" conclusion SURVIVES the fix**: corrected gpl1M still lifts +0.0401.
**No support for "the GPL objective is specially good at GRN extraction"** — corrected gpl1M (0.6049)
sits beside ours52M (0.5995), i.e. it is a small-model number, and the GPL family shows no monotone
trend with training data (gpl71k 0.5769 plain > gpl1M 0.5649), though steps differ so that is
confounded. A matched GPL-vs-masked-value comparison at equal size/data/steps is still not done.

**5. Still true:** the advantage is entirely the FFN — on plain attention ours314M is 8th of 10
(0.5699). Geneformer-30M still leads cosine (0.5337) with ours near chance, so the
embedding-vs-computation split holds.

⚠️ **CHECKPOINT-IDENTITY CAVEAT ON GPL.** The 2026-08-02 GPL checkpoints lived in a cleared temp dir;
these came from `gpl_tensor/results/` under different filenames (`gpl_tensor_1M.pt` vs `gpl1M.pt`).
They load cleanly, but they are not verified to be the same weights. gpl1M topping the table is the
single result here most in need of confirmation. gpl-OPT52M no longer exists anywhere on disk, and
GPL FFN was not re-run (its RoPE forward is incompatible with `ffn_gpu`'s fast path) — those cells are
NOT RUN, not zero.

### ⭐ EXPRESSION-FREE EXTRACTION, AND THE FULL GPL FAMILY (2026-08-06)

The GPL adapter bug (above) turned out to define a PROBE, not just an error: running a model with
expression removed and reading its attention/FFN. `exprfree_attn.py`, `gpl_attn_fixed.py --mode buggy`,
`gpl_ffn.py --values off|static`. All numbers below: canonical checkpoints pulled from RunPod volume
`tahf5gce04` (`g3/ck/*`, `opt/ck/*`), 176 paired TFs, same mask and gates as the 10-model table.

**IT IS NOT A GENERALLY BETTER PROBE — it is architecture-specific.**

| model · probe | expr-AWARE | expr-FREE | static-emb | paired Δ (free − aware) |
|---|---|---|---|---|
| ours314M · attention | 0.6005 | 0.5652 | — | **−0.0353 [−0.0579, −0.0115] SIG (HURTS)** |
| **ours314M · FFN** | **0.6419** | 0.6237 | 0.5838 | −0.0182 [−0.0396, +0.0031] n.s. (also negative) |
| ours52M · attention | 0.5995 | 0.6108 | — | +0.0113 [−0.0030, +0.0252] n.s. |
| ours52M · FFN | 0.5364 | 0.5516 | 0.5447 | +0.0152 [−0.0030, +0.0330] n.s. |
| GPL · attention (4 ckpts) | — | — | — | **+0.034 … +0.085, SIG in 4/4 (HELPS)** |

**FAIRNESS CHECK PASSED — the ours314M vs gpl1M tie is not an artifact of an unfair comparison.**
ours314M was given every variant GPL got. Its best remains the EXPRESSION-AWARE FFN (0.6419);
expression-free is worse on both probes (SIG on attention, negative-but-n.s. on FFN). So
gpl1M FFN-exprfree 0.6449 vs ours314M's best 0.6419 = **−0.0030 [−0.0260, +0.0190] n.s.** stands.
(Against ours314M's own expression-free FFN it would be −0.0212 n.s. — still a tie, just a worse
baseline, which is why the aware variant is the right one to quote.)

Mechanism: GPLTensor has NO value embedding, so expression reaches it only through RoPE-on-rank.
Removing RoPE removes expression AND the rank rotation that apparently obscures gene-gene affinity in
the attention readout. Our models take expression as an additive input embedding, so removing it is a
genuine ablation and costs accuracy.

**FULL CANONICAL GPL MATRIX (with layer combiner):**

| checkpoint | attn EF | attn TRUE | FFN static | **FFN EF** | FFN TRUE |
|---|---|---|---|---|---|
| gpl71k | 0.6001 | 0.5540 | 0.5739 | 0.6014 | 0.6053 |
| **gpl1M** | 0.6353 | 0.5774 | 0.5507 | **0.6449** | 0.5443 |
| gpl3M | 0.5992 | 0.5653 | 0.5097 | 0.6357 | 0.5908 |
| gplOPT52M (4.17M cells) | 0.6212 | 0.5362 | 0.5622 | 0.5930 | 0.6038 |
| **UNTRAINED** | 0.5428 | — | 0.4895 | 0.5054 | — |

1. **BEST GPL TIES ours314M.** gpl1M FFN-exprfree 0.6449 vs ours314M FFN 0.6419:
   **Δ −0.0030 [−0.0263, +0.0195] n.s.** An 8-layer d512 model trained on 1M cells matches a 314M-param
   model trained on 22M. **Independently replicated**: the LOCAL gpl_tensor_1M.pt (verified by hash to
   be DIFFERENT weights from canonical `c1000000`) gave 0.6452 by the same probe.
2. **The signal is from TRAINING**: every trained checkpoint beats the untrained control by
   +0.088 … +0.140, all SIG. But note **the untrained floor is 0.5428 (attn) / 0.5054 (FFN), not
   0.5000** — quote effects against the untrained control, not against chance.
3. **NO DATA SCALING — this kills the "scale GPL up" thesis.** 71k→1M +0.0436 SIG, then
   1M→3M −0.0092 n.s., 3M→OPT52M(4.17M cells) **−0.0427 SIG**. Performance PEAKS AT 1M CELLS and
   declines. The compute-optimal 52M variant is the *worst* of the four on the best probe.
4. **It is NOT just the tied-head embeddings.** FFN static (x_g = gene_emb, no forward, no cells) gives
   0.5097–0.5739, far below expr-free 0.5930–0.6449. The expression-free forward pass does real work.
5. FFN-exprfree > FFN-true on 2/4 checkpoints only; the expression-free advantage is consistent for
   ATTENTION (4/4) and mixed for the FFN.

⚠️ **8 DISTINCT GPL CHECKPOINTS EXIST**, and local ≠ canonical (sha256-verified):
`gpl_tensor/results/{71k,71k2,1M,3M}.pt` are separate training runs from volume `g3/ck/gpl_tensor_c*`
and `opt/ck/gpl_tensor_opt52M.pt`. State which set any GPL number came from.

### ⭐⭐ ours1.13B — SCALING WORKS (2026-08-08, registered)

The 1.13B trained on the YCluster (d=2048, L=24, heads=16, dff=4096, **96.6M cells / 46.5B tokens =
40 tok/param**, masked-value, bf16, `best_val_corr=0.6131`) scored on the SAME six tissues as
ours314M. Run on the cluster (`ffn_gpu_lowmem.py` + `score113.py`, GPU 1); only per-TF arrays came
back. **`scale_lib.py` and `vocab.json` are md5-identical to the local copies**, and the preps +
validity masks were SHIPPED rather than recomputed — the 1.13B shares the tokenizer with
ours314M/scGPT so coverage is identical, which makes this an **exactly paired** comparison on the same
TFs and the same matched pairs. All 12 gates pass (co-expression 0.4984–0.5080, abundance 0.4886–0.5007).

| tissue | TFs | best layer (honest) | *E[best of N]* | excess | z>2 | **+ combiner** |
|---|---|---|---|---|---|---|
| aging | 212 | 0.6498 | *0.5161* | +0.1337 | 12/24 | **0.6907** |
| gut | 145 | 0.6554 | *0.5211* | +0.1343 | 15/24 | **0.6931** |
| lung | 237 | 0.5967 | *0.5147* | +0.0819 | 13/24 | 0.6191 |
| pancreas | 145 | 0.6471 | *0.5196* | +0.1275 | 11/24 | **0.6973** |
| agingmds | 213 | 0.6560 | *0.5158* | +0.1402 | 12/24 | **0.6897** |
| **cd34** | 201 | **0.6831** | *0.5134* | **+0.1698** | 11/24 | **0.7121** |

**PAIRED 1.13B − ours314M (both with the combiner, identical TFs and pairs):**

| tissue | 314M | 1.13B | Δ | 95% CI | |
|---|---|---|---|---|---|
| aging | 0.6698 | 0.6907 | +0.0209 | [+0.0071, +0.0348] | SIG |
| gut | 0.6635 | 0.6931 | +0.0295 | [+0.0113, +0.0468] | SIG |
| lung | 0.6064 | 0.6191 | +0.0128 | [−0.0012, +0.0261] | n.s. |
| pancreas | 0.6712 | 0.6973 | +0.0261 | [+0.0097, +0.0412] | SIG |
| agingmds | 0.6666 | 0.6897 | +0.0231 | [+0.0090, +0.0368] | SIG |
| cd34 | 0.6663 | 0.7121 | +0.0458 | [+0.0336, +0.0585] | SIG |

* **POOLED (1,153 units): +0.0257 [+0.0199, +0.0317] SIG**
* **RANDOM EFFECTS (n=6): +0.0264 [+0.0148, +0.0380] SIG — 6/6 same sign, 5/6 individually SIG.**
  Unlike every earlier random-effects test in this file, this one cleared without needing n=6 to
  rescue it; the effect is larger and more uniform than the ours-vs-scGPT margin.
* **0.7121 on cd34 is the highest number anywhere in this project.**
* **IDEA 6 TRANSFERS AND GROWS**: combiner lift on the 1.13B averages **+0.0356** vs +0.0286 on the
  314M. It is not a small-model crutch.
* **Signal spreads with depth**: 11–15 of 24 layers clear z>2, against 9/24 for the 314M on aging.
* 3.6x params and 4.4x training cells buys +0.026 matched AUROC. Modest in absolute terms, but
  consistent in sign across all six tissues.

⚠️ **SHARED-BOX INCIDENT (learn from this).** The first attempt used the stock `ffn_gpu.py`, which
loads the 4.5 GB checkpoint to host RAM, builds a SECOND full CPU copy in `ScratchSCGPT(...)`, then
`.to(dev)`, and never frees `ck` — ~9 GB peak on a 31 GB box already at 20 GB. The OOM killer took
**three processes including a co-tenant's `attn_grn` job**. `ffn_gpu_lowmem.py` builds inside
`with torch.device(dev)`, loads with `map_location=dev`, frees the state dict, streams layers through
a disk-backed array, and **refuses to start below `--min-free-gb`**. Peak host RAM < 2 GB. The
YCLUSTER handoff warned about exactly this (gotcha #2); the warning was not heeded the first time.

### ⚠️⚠️ THE 1.13B WINS ON ANNOTATION AND LOSES ON CAUSATION (2026-08-08, registered)

The held-out CRISPRi test re-run with the 1.13B added, identical protocol (layer fixed on DoRothEA and
NEVER on Replogle · positives = top decile of |knockdown effect| · negatives matched on the screen's
own co-expression + abundance · bootstrap over TFs). ours314M reproduces its registered values
**exactly** (K562-gwps 0.5315, RPE1 0.5800), so the pipeline is verified.

| method | K562 genome-wide (460 TFs) | K562 essential (114 TFs) | RPE1 (130 TFs) |
|---|---|---|---|
| **ours314M · FFN** | **0.5315** | **0.5925** | **0.5800** |
| scGPT · attention | 0.5233 | 0.5837 | 0.5707 |
| ours314M · attention | 0.5228 | 0.5701 | 0.5648 |
| **ours1.13B · FFN** | 0.5154 | 0.5372 | 0.5345 |
| pearson | 0.5112 | 0.5272 | 0.5352 |
| ours314M · cosine | 0.5009 | 0.4999 | 0.4985 |

**THE 1.13B IS THIRD-TO-LAST AMONG THE MODEL PROBES ON ALL THREE SCREENS**, barely above Pearson and
far below the 314M it beats by +0.026 on the DoRothEA benchmark. On RPE1 it does not even beat Pearson.

**IT IS NOT A LAYER-TRANSFER ARTIFACT.** Per-layer causal profile on RPE1:

| | DoRothEA-fixed | best-on-Replogle (INFLATED, diagnostic only) | layers > 0.55 |
|---|---|---|---|
| ours314M | L9 → 0.5800 | L9 → 0.5800 | **4/24** |
| ours1.13B | L5 → 0.5345 | L6 → 0.5350 | **0/24** |

**No layer of the 1.13B anywhere in its depth exceeds 0.55**, and its best-on-Replogle layer beats its
DoRothEA-fixed layer by only +0.0005 — so the protocol is not penalising it. For the 314M the
DoRothEA-chosen layer IS the Replogle-best layer, i.e. its layer selection transfers perfectly.

**WHAT THIS MEANS.** Scaling 314M → 1.13B improved recovery of *curated annotations* (+0.0264 RE,
6/6 datasets) while REDUCING recovery of *measured perturbation response*. The two benchmarks
dissociate, and the causal one is the benchmark with no curation provenance — it is the harder claim.
Any "scaling works" statement must be qualified: **it works on the association benchmark and does not
transfer to the causal one.** Candidate explanations, none tested: the 1.13B may have learned
annotation-shaped regularities (DoRothEA contains co-expression-derived edges) rather than causal
structure; or 96.6M census cells may shift it toward corpus statistics and away from perturbation
response. Testing this is the obvious next step and it is NOT done.

⚠️ **K562-essential used `K562_essential_raw_bulk_01.h5ad` (RAW)**, the only essential-screen bulk
variant on figshare; the K562-gwps and RPE1 numbers use the NORMALIZED bulk files and reproduce the
registered values exactly. Do not compare this K562-essential column to the earlier 0.5762 from the
threshold-sensitivity run, which used a different file.

## Known limits

* MaxToki is trained on MULTI-CELL trajectories; here it gets single-cell prompts (stage-1 style,
  which the project notes call legitimate but recommend testing in both modes). A null attention
  result for MaxToki may be an out-of-distribution artifact — flag it, do not report it as settled.
* STATE: no foundation-model checkpoint located locally, only probe/SAE run artifacts.
* Numbers here are NOT comparable to the older census-based table (2,193 x 44 pool). That table is
  superseded for cross-model claims; see `COMPARISON_TABLE.md`.

---

## Registered result — TASK-LEVEL cross-model table (2026-08-09)

`runpod_scale/structure_budget.py`, aging prep, results in `runs/grn_benchmark/sb_cross.json`.
**No nulls, no matched negatives, no z-scores.** Prompted by the objection that controls answer a
CREDIT question while users of a GRN method have a PERFORMANCE question. Two directions, because
per-TF AUROC is structurally blind to the second:

* **D1 forward** "give me TF g's targets" -> **P@20**
* **D2 reverse** "what regulates gene h?" -> rank all 654 TFs, **hit@10**
* **distinct** = union of every TF's top-20 list. Exposes degeneracy that AUROC cannot see.

126 held-out TFs; layered probes chose their layer on the other 125 (split-half — no free best-of-N).
Base rate 0.060.

| method | AUROCraw | AUROC3D | P@20 | lift | hit@10 | distinct | RUNNABLE |
|---|---|---|---|---|---|---|---|
| both degrees (answer key) | 0.851 | 0.500 | **0.640** | 10.6x | **0.979** | 20 | **NO** |
| ours1.13B FFN L3 | 0.618 | 0.490 | **0.202** | 3.34x | 0.150 | **258** | yes |
| scGPT cosine | 0.528 | 0.532 | 0.125 | 2.07x | 0.177 | 2,001 | yes |
| ours314M FFN L9 | 0.620 | 0.521 | 0.123 | 2.03x | **0.300** | 667 | yes |
| scGPT attn L5 | 0.521 | 0.516 | 0.104 | 1.71x | 0.224 | 698 | yes |
| Geneformer-30M attn L0 | 0.474 | 0.508 | 0.092 | 1.52x | 0.225 | 1,639 | yes |
| co-expression \|r\| | 0.534 | 0.518 | 0.067 | 1.12x | 0.184 | 1,387 | yes |
| Geneformer-30M cosine | 0.547 | 0.534 | 0.066 | 1.10x | 0.177 | 2,272 | yes |
| Geneformer-V2 cosine | 0.502 | 0.535 | 0.063 | 1.04x | 0.175 | 2,226 | yes |
| Geneformer-V2 attn L0 | 0.476 | 0.509 | 0.062 | 1.02x | 0.188 | 1,700 | yes |
| random | 0.501 | 0.502 | 0.052 | 0.86x | 0.166 | 2,265 | yes |

PENDING: MaxToki-217M, MaxToki-1B, ours52M_71k still extracting; no CIs on the task metrics yet.

**1. THE DEGREE ROW IS THE ANSWER KEY, NOT A METHOD.** in-deg(h) and out-deg(g) are counted FROM
DoRothEA, so they can only be computed where the network is already known. Replace them with degrees
ESTIMATED from expression — what you would actually have — and it collapses: **P@20 0.618 -> 0.089,
hit@10 0.979 -> 0.099** (full-TF run, `structure_budget_D.json`). This is an APPLICABILITY argument,
not a statistical control, and it is the correct answer to "a trivial baseline solved it".

**2. THE TWO DIRECTIONS PICK DIFFERENT WINNERS.** Forward: ours1.13B (0.202) >> scGPT cosine (0.125)
~ ours314M (0.123). Reverse: ours314M (0.300) >> Geneformer-30M attn (0.225) ~ scGPT attn (0.224).
**ours1.13B FAILS the reverse task at 0.150, BELOW random's 0.166**, on only 258 distinct genes — the
most concentrated real method in the table. **Scaling 314M -> 1.13B bought CONCENTRATION, not
regulation**: naming a small popular set wins P@20 and destroys hit@10, which is the same degeneracy
that makes pure popularity score 0.640 forward / 0.093 reverse. Consistent with the 1.13B's
annotation-win/causation-loss dissociation and its 3-D collapse to 0.490.

**3. GENEFORMER IS THE WEAKEST SCFM HERE.** Both variants are at random on D1 (1.02-1.10x cosine),
their attention has BELOW-CHANCE raw AUROC, and split-half selection lands on **layer 0** — the
signature of no informative layer. V2-104M is worse than 30M on every column.

**4. scGPT IS A GENUINE COMPETITOR** — understated by the AUROC-only view. Its cosine ties ours314M
on D1 (0.125 vs 0.123, within noise) and it has the best AUROC-3D in the table (0.532). It loses D2
(0.177 vs 0.300).

**5. AUROC AND THE TASK DISAGREE BY CONSTRUCTION.** TF out-degree scores AUROC 0.500 (a coin flip)
yet hit@10 0.979; popularity scores AUROC 0.851 yet hit@10 0.093, WORSE than random. Per-TF AUROC is
computed inside one TF's row, so out-degree ties every pair and is invisible, while in-degree varies
maximally and saturates it. **Never quote AUROC alone again — pair it with P@20 and hit@10.**

**CAVEAT:** single split-half draw; P@20 gaps under ~0.02 are not resolvable (ours314M vs scGPT
cosine is a TIE). TF-level cluster bootstrap still owed, especially for the 314M/1.13B reversal.

### Addendum (2026-08-09) — IDEA 6 ON THE TASK METRICS: layer combination is the biggest single gain

`structure_budget.py --mats-dir ...` (combiner on by default; `--no-combine` to disable).
Two variants per layered probe. **uniform** = plain mean of per-TF z-scores, touches NO labels.
**supervised** = one weight per layer (logistic, C=0.01) fitted on the 125 layer-selection TFs and
applied to the 126 reporting TFs — the same label budget the single-layer baseline already spends.

| method | P@20 | lift | hit@10 | distinct |
|---|---|---|---|---|
| **ours1.13B FFN COMBINED-sup** | **0.231** | **3.82x** | 0.290 | 123 |
| ours1.13B FFN L3 | 0.202 | 3.34x | 0.150 | 258 |
| **ours314M FFN COMBINED-sup** | 0.190 | 3.15x | 0.293 | 251 |
| ours314M FFN L9 | 0.123 | 2.03x | 0.300 | 667 |
| **MaxToki-217M attn COMBINED-sup** | 0.066 | 1.10x | **0.410** | 1,547 |
| Geneformer-30M attn COMBINED-sup | 0.076 | 1.25x | 0.360 | 952 |
| Geneformer-V2 attn COMBINED-sup | 0.069 | 1.15x | 0.349 | 1,073 |
| ours314M FFN COMBINED-uniform | 0.092 | 1.52x | 0.319 | 1,391 |
| scGPT attn COMBINED-uniform | 0.076 | 1.26x | 0.315 | 880 |
| ours1.13B FFN COMBINED-uniform | 0.074 | 1.22x | 0.311 | 1,902 |
| MaxToki-217M attn L0 | 0.070 | 1.16x | 0.162 | 1,770 |

**1. COMBINING BEATS BEST-LAYER, LARGELY.** ours314M forward 0.123 -> **0.190 (+54%)**; ours1.13B
0.202 -> **0.231**. Best runnable forward method in the project.

**2. THE REVERSE TASK IS WON BY ATTENTION, AND NOT BY US.** MaxToki-217M attn COMBINED-sup **0.410**
vs our best 0.300. Combined ATTENTION beats combined FFN on D2 for every model. This inverts the
single-layer picture, where MaxToki-217M attn L0 scored 0.162 — BELOW random.

**3. THE LABEL-FREE VARIANT WORKS.** COMBINED-uniform uses no labels at all and still lifts D2
everywhere: MaxToki 0.162->0.289, ours1.13B 0.150->0.311, Geneformer-30M 0.225->0.299. Free.

**4. MECHANISM: combining SPREADS predictions** (distinct genes rises), which costs D1 and buys D2.
Single-layer selection was silently purchasing concentration. Concentration and coverage trade off,
and the two tasks sit on opposite sides of that trade.

**5. AUROC-3D DOES NOT MOVE — every combined variant stays ~0.50.** Task performance and
null-relative performance move INDEPENDENTLY. Do not use one to predict the other.

**LAYER SELECTION, for the record:** all layers tried, best chosen by **P@20 on 125 TFs**, reported
on the other 126 (`pick_layer_splithalf`). Honest, but the criterion is the FORWARD task and the same
layer is then reused for hit@10 — there is no reason those coincide, and Geneformer/MaxToki both
landing on **layer 0** while combining doubles their D2 is the evidence it mattered.
`COMBINED-supervised` is a TRAINED method; keep it in a separate category from the unsupervised probes.

### Addendum 2 (2026-08-09) — ours1.13B ATTENTION added, CROSS-PROBE tested, CIs added

**ours1.13B attention was missing** (only its FFN survived locally). Extracted on the YCluster from
`/data/ckpt_mirror_1p13B.pt` with `runpod_scale/ours_attn.py` — a standalone copy of the ours-path of
`cross_model_attention.py`, needed because that script loads Geneformer pickles at module scope and
cannot run on the cluster. Forward and accumulate() are copied verbatim so the matrix is comparable.

**CIs: P@20 bootstraps over TFs, hit@10 over TARGET GENES** (the units of independence for each).

| method | AUROCraw | AU3D | P@20 [95% CI] | hit@10 [95% CI] | distinct |
|---|---|---|---|---|---|
| ours1.13B FFN COMB-sup | 0.628 | 0.498 | **0.231 [0.190,0.277]** | 0.290 [0.282,0.299] | 123 |
| ours1.13B [attn+ffn] XPROBE-sup | **0.633** | 0.501 | 0.222 [0.182,0.262] | 0.309 [0.300,0.317] | 404 |
| ours314M FFN COMB-sup | 0.615 | 0.504 | 0.190 [0.154,0.232] | 0.293 [0.284,0.301] | 251 |
| ours1.13B attn COMB-sup | 0.547 | 0.507 | 0.149 [0.117,0.183] | **0.434 [0.425,0.442]** | 1,066 |
| MaxToki-217M attn COMB-sup | 0.534 | 0.503 | 0.066 [0.045,0.089] | 0.410 [0.403,0.419] | 1,547 |
| co-expression | 0.534 | 0.518 | 0.067 [0.045,0.090] | 0.184 [0.177,0.191] | 1,387 |
| random | 0.501 | 0.502 | 0.052 [0.034,0.071] | 0.166 [0.159,0.173] | 2,265 |

**1. REVERSE WINNER IS REAL: ours1.13B attn COMB-sup 0.434 [0.425,0.442] vs MaxToki-217M 0.410
[0.403,0.419] — NON-OVERLAPPING.**

**2. THE FORWARD TOP IS A TIE — DO NOT CLAIM 1.13B > 314M.** 0.231 [0.190,0.277] vs 0.190
[0.154,0.232] vs XPROBE 0.222 [0.182,0.262] all overlap heavily. 126 TFs cannot separate them. What
IS solid: all three beat co-expression (0.067) and random (0.052). An earlier draft of this file
implied a 1.13B forward win; that is RETRACTED to a tie.

**3. CROSS-PROBE (attn+FFN, 48 layers) COMPROMISES, IT DOES NOT SYNTHESISE.** It lands between the
two single probes on BOTH tasks. Mechanism: one weight vector produces ONE ranking, and the tasks
want opposite things — forward wants concentration (FFN-comb, 123 distinct), reverse wants spread
(attn-comb, 1,066). XPROBE sits at 404, exactly in between. **Use the probe that matches the
question; do not look for one score.** NOTE it does take the highest AUROC in the whole table
(0.633) — another case of AUROC and the task disagreeing.
*Untested and cheap:* the supervised combiner is fitted with a logistic objective on edge labels,
which is effectively a FORWARD objective. Fitting layer weights against a REVERSE objective (rank TFs
for a held-out gene) is a different optimisation and might beat attention-alone at 0.434.

**4. AUROC-3D IS FLAT (~0.50) ACROSS THE ENTIRE RUNNABLE HALF while task performance varies 8-fold.**

---

## Registered result — MULTI-TISSUE REPLICATION, frozen transfer (2026-08-09)

`runpod_scale/replicate_score.py` + `runpod_scale/reverse_boost.py`. Results in
`runs/grn_benchmark/repl_*.json`, `reverse_boost.json`, cluster `/data/{repl,rev}_1p13B.json`.

**Protocol.** Layer choice and combiner weights fitted on ONE tissue and applied UNCHANGED to the
held-out tissues, then random effects across tissues. Refitting per tissue would only show a method
can be re-tuned; freezing tests TRANSFER. Transfer is well defined despite each tissue having its own
pool (lung 757x14615, cd34 495x8945) because a combiner is n_layers scalars — a property of the
MODEL, not the tissue. Scored on all TFs with >=20 targets (194-289 per tissue).

**LUNG IS THE BETTER FITTING TISSUE.** ours314M FFN forward-combined: fit-aging 0.139 [0.097,0.182]
-> **fit-lung 0.158 [0.131,0.185]** — higher mean, CI half as wide, every tissue 0.134-0.190. Lung is
the largest pool (289 usable TFs) so it is the most to learn from. Lung looked like "the hard tissue"
to SCORE and is the best to FIT on.

### Headline, after replication (frozen lung fit, random effects)

| task | method | score | vs scGPT cosine |
|---|---|---|---|
| **FORWARD P@20** | ours1.13B FFN fwd-combined (4 tis) | **0.178 [0.128,0.227]** | 0.113 [0.105,0.121] |
| **FORWARD P@20** | ours314M FFN fwd-combined (5 tis) | **0.158 [0.131,0.185]** | non-overlapping WIN |
| **REVERSE hit@10** | **ours314M FFN layer 9** (5 tis) | **0.515 [0.453,0.577]** | 0.355 [0.337,0.372] WIN |
| REVERSE hit@10 | ours1.13B FFN topk-mean-rank | 0.393 [0.289,0.497] | overlapping — tie |
| REVERSE hit@10 | ours1.13B attn single L11 | 0.358 [0.352,0.365] | tie |

**1. BOTH HEADLINE CLAIMS SURVIVE REPLICATION, non-overlapping vs scGPT on both directions.**
This is the strongest positive the project has.

**2. SCALING 314M -> 1.13B BUYS NOTHING UNDER REPLICATION — AND LOSES THE REVERSE TASK.**
Forward 0.178 [0.128,0.227] vs 0.158 [0.131,0.185] = TIE (overlapping, and the 1.13B CI is wider on
one fewer tissue). Reverse **0.393 vs 0.515 — the 314M WINS**, and the 1.13B falls to scGPT's level.
The single-tissue aging table had 1.13B best on BOTH directions; **that is now retracted.** Consistent
with the 1.13B's 3-D collapse to 0.490 and its 123-distinct-gene concentration.

**3. THE TWO TASKS ARE NEARLY MUTUALLY EXCLUSIVE WITHIN ONE MODEL.** ours314M FFN L9 scores 0.515
reverse and **0.061 forward** — barely above random's 0.052. rev-combined gets 0.121 forward but 0.303
reverse. Not just different probes for different directions: different LAYERS of the SAME probe, and
the trade is severe. **Ship two methods, never one score.**

**4. THE REVERSE-OBJECTIVE COMBINER HELPS THE COMBINER BUT LOSES TO A SINGLE LAYER.** Fitting layer
weights against a reverse (column-ranking) objective lifts hit@10 0.282 -> 0.368, confirming the
forward logistic objective was the cause. But nothing beats single-layer L9 at 0.515.

**5. RANK AGGREGATION FAILS.** min-rank (union, aligned with hit@10 being a coverage metric) beats
mean-rank for EVERY model — 314M FFN 0.355 vs 0.340, attn 0.346 vs 0.339, MaxToki 0.309 vs 0.305 —
but only by ~0.01, and no scheme beats the best single layer. **Cross-model ensembling HURTS**
(0.354, below 314M FFN alone) — diversity does not help when the diverse members are worse.

**6. scGPT cosine is the STABILITY reference**: P@20 0.103-0.118 and hit@10 0.331-0.369 across five
very different tissues, tightest CIs in the table, and invariant to fitting tissue (it has no
parameters). We beat it on means; it beats us on consistency.

**7. CORRECTION.** An earlier note said the 0.501/0.515 reverse number "is not reproducible by any
rule". WRONG — ranking layers directly by hit@10 on lung puts **L9 first**; it is both the best
forward and best reverse layer there and transfers. The "reverse selection picked L23" came from the
reverse fitter's internal scan on a differently-sampled gene subset (near-tie). The result is
principled.

**CAVEATS:** 1.13B FFN is 4 tissues not 5 (no aging FFN on the cluster). P@20 was measured on TFs with
>=20 targets, which are ~3x denser than the full panel (median out-degree 378 vs 5) — but LIFT is
HIGHER on sparse TFs (5.94x/5.98x low/mid vs 2.37x hubs), so the method helps most where the prior is
weakest.

### Addendum 3 (2026-08-09) — FITTING-TISSUE SWEEP. Two corrections to Addendum/replication above.

`runpod_scale/reverse_boost.py` run with EVERY tissue as the fit tissue in turn, each evaluated on
the OTHER five (fit tissue always excluded from its own evaluation). Prompted by the observation that
the 314M had been given a fit-tissue choice (aging -> lung) that the 1.13B never got — a real tuning
asymmetry. Logs: `runs/grn_benchmark/sweep_314M.log`, cluster `~/bt/sweep_1p13B.log`.

**ours314M FFN — reverse hit@10 by fit tissue**

| method | aging | agingmds | gut | lung | pancreas | cd34 | mean | worst |
|---|---|---|---|---|---|---|---|---|
| **topk-min-rank** | 0.545 | 0.552 | 0.418 | 0.460 | 0.558 | 0.515 | **0.508** | **0.418** |
| topk-mean-rank | 0.590 | 0.580 | 0.380 | 0.332 | 0.486 | 0.524 | 0.482 | 0.332 |
| single-fwd | 0.254 | 0.208 | 0.257 | 0.515 | 0.493 | 0.510 | 0.373 | 0.208 |
| min-rank | 0.369 | 0.380 | 0.377 | 0.355 | 0.376 | 0.346 | 0.367 | 0.346 |
| rev-combined | 0.369 | 0.375 | 0.307 | 0.303 | 0.322 | 0.394 | 0.345 | 0.303 |

**CORRECTION 1 — "RANK AGGREGATION FAILS" IS RETRACTED.** That verdict came from the ONE fit tissue
(lung) where topk-min-rank (0.460) happened to lose to single-fwd (0.515). Across all six,
**topk-min-rank is best by mean AND by worst case**, and beats scGPT's 0.355 in EVERY column. The
union-of-layers operator works; it was dismissed on a single draw.

**CORRECTION 2 — THE 0.515 HEADLINE WAS A FIT-TISSUE LOTTERY.** The same method fitted elsewhere gives
0.254 (aging), 0.208 (agingmds) — range 0.208-0.515. **Quote topk-min-rank 0.508 mean / 0.418 worst
case instead**: lower peak, far more robust, never below scGPT.
**METHOD RULE THIS ESTABLISHES: choose a configuration by its mean AND worst case ACROSS fit tissues,
never by its best single number. A single-fit-tissue comparison is a lottery ticket, not a result.**

**SCALE INVERSION CONFIRMED — it was NOT a tuning artifact.** Best robust configuration per model:
* ours314M FFN topk-min-rank **0.508** mean / 0.418 worst
* ours1.13B FFN topk-min-rank **0.388** mean / 0.365 worst
* ours1.13B attn min-rank 0.359 mean (rev-combined has mean 0.463 but collapses to 0.306 on lung —
  unusable)
**The 314M beats the 1.13B at ALL SIX fitting tissues.** The concern that the 1.13B was under-tuned
is tested and ruled out.

**WHY, mechanistically — the per-layer profiles differ in KIND.**
* ours1.13B FFN is PEAKED: hit@10 by layer 0.210 (L0) to 0.415 (L7), band at L6-L7.
* ours1.13B ATTENTION is FLAT: every one of 24 layers in 0.327-0.355, spread 0.028. **There is
  nothing to find by searching attention layers in the 1.13B** — which is why every aggregation
  scheme returns ~0.34 for it.
* The 1.13B is also more STABLE across fit tissues (range 0.033) than the 314M (0.140) — it
  stabilises at a LOWER level. Scaling spread a weaker signal uniformly over depth instead of
  concentrating a stronger one.

PENDING: the forward task was only ever measured at ONE fit tissue; sweeps running on both models
(`fwd_314M.log`, cluster `fwd_1p13B.log`), with the 1.13B now on all five tissues via the newly
computed `aging_1p13B_ffn.npz`.

### Addendum 4 (2026-08-09) — FORWARD sweep. Scaling HELPS forward and HURTS reverse.

Forward P@20 by fit tissue, random effects over the other five. 1.13B now on all five held-out
tissues via the newly computed `aging_1p13B_ffn.npz`. Logs `fwd_314M.log`, cluster `fwd_1p13B.log`.

| method | aging | agingmds | gut | lung | pancreas | cd34 | mean | worst |
|---|---|---|---|---|---|---|---|---|
| **ours1.13B FFN combined** | 0.163 | 0.166 | 0.171 | 0.178 | 0.157 | 0.166 | **0.167** | **0.157** |
| ours314M FFN combined | 0.139 | 0.143 | 0.155 | 0.158 | 0.154 | 0.148 | 0.150 | 0.139 |
| ours314M FFN single | — | — | — | — | — | — | 0.101 | 0.094 |
| ours1.13B FFN single | — | — | — | — | — | — | 0.158 | 0.145 |
| scGPT cosine | 0.111 | 0.111 | 0.114 | 0.113 | 0.113 | 0.111 | 0.112 | 0.111 |

**"FORWARD IS A TIE" IS RETRACTED — THE 1.13B WINS FORWARD AT ALL SIX FIT TISSUES** (+0.017 mean,
~11%; its WORST 0.157 ~ the 314M's BEST 0.158). The earlier tie compared a 4-tissue 1.13B number to a
5-tissue 314M number at one fit tissue.

**THE SCALING RESULT IS A DISSOCIATION, NOT A FAILURE:**

| task | 314M | 1.13B | scaling |
|---|---|---|---|
| FORWARD P@20 | 0.150 | **0.167** | **HELPS** — all 6 fit tissues |
| REVERSE hit@10 | **0.508** | 0.388 | **HURTS** — all 6 fit tissues |

**MECHANISM.** The bigger model SPREADS signal uniformly over depth instead of concentrating it
(1.13B attention flat across 24 layers, 0.327-0.355; its FFN peak 0.415 below the 314M's). Forward
POOLS all layers via the combiner, so broad-but-uniform is what it wants — hence the 1.13B's small
combined-vs-single gap (0.167 vs 0.158) versus the 314M's large one (0.150 vs 0.101). Reverse needs
ONE strong concentrated layer, which the 1.13B lacks.
**SHIP THE 1.13B FOR FORWARD, THE 314M FOR REVERSE.** Both beat scGPT at every fit tissue.

---

## Registered result — PERTURBATION RESIDUAL TEST (2026-08-09). NEGATIVE, replicated.

`runpod_scale/perturb_residual.py`. `runs/grn_benchmark/perturb_residual_{rpe1,k562}.json`.
The gating experiment for the whole perturbation programme. Decompose measured CRISPRi response as
`dE(g->h) = a(h) responsiveness + b(g) strength + c(g,h) TF-SPECIFIC + noise`, strip a and b by
z-scoring genes then perturbations, and ask whether the model ranks c. Positives = top-decile
|residual| per TF, negatives = bottom half, per-TF AUROC, cluster bootstrap over TFs. Ground truth is
MEASURED, so no curation/degree/annotation objection applies.

| predictor | RPE1 raw | RPE1 **residual** | K562 raw | K562 **residual** |
|---|---|---|---|---|
| responsiveness a(h) | **0.7813** | 0.4670 | **0.5626** | 0.4697 |
| **ours314M FFN combined** | 0.6117 | **0.4914 [0.4849,0.4975]** | 0.5239 | **0.4920 [0.4894,0.4946]** |
| co-expression | 0.5512 | 0.4988 | 0.5079 | 0.4991 |
| popularity indeg(h) | 0.5234 | 0.5000 | 0.5066 | 0.4978 |
| random | 0.5022 | 0.5007 | 0.5004 | 0.5003 |

150 TFs (RPE1) + 470 TFs (K562) = **620 TFs, two cell lines, same answer.**

**THE MODEL HAS NO TF-SPECIFIC PERTURBATION SIGNAL.** Raw 0.6117/0.5239 collapses to
**0.4914 / 0.4920 — at or marginally BELOW chance, CI excluding 0.5 in both lines.**
**The entire apparent perturbation performance is the gene-intrinsic responsiveness term a(h).**
This finally explains the registered 0.5800 Replogle number: it was a(h), not regulation.

**Sanity checks all pass** (the residualisation did what it claims): random 0.5007/0.5003;
responsiveness a(h) collapses 0.7813 -> 0.4670 under its own removal; popularity 0.5234 -> 0.5000.

**CONSEQUENCE — the pre-registered criterion fires.** Fitting/optimising a model-derived GRN against
CRISPR data (and graph propagation on top of it) is NOT worth building: there is no TF-specific
component in the model's scores for the supervision to latch onto. Do not spend compute there.

**THE SCIENTIFIC STATEMENT THIS SUPPORTS — annotation, not causation.** The same model that WINS
DoRothEA edge recovery (forward P@20 0.167 vs scGPT 0.112, six fit tissues) has EXACTLY ZERO
TF-specific signal in measured perturbation. The GRN signal is annotation-shaped. Consistent with the
directed-hierarchy Tier-1.1 null (0.4968 on 105,570 K562 pairs) and with the annotation/causation
dissociation registered earlier — now cleanly localised to the a(h) term.

**BUG FOUND, affecting an earlier registered number.** Replogle `obs/gene_transcript` is
`<libid>_<SYMBOL>_<P1|P1P2>_<ENSG>` (e.g. `10005_ZBTB4_P1_ENSG00000174282`), NOT a bare symbol.
`structure_budget.part_c`'s self-knockdown exclusion matched raw strings against gene symbols and so
**never fired**. Impact on the 0.8165 cross-cell-line number is ~1/7049 genes — negligible, but the
control was not actually applied. Always split field 1.

### Addendum 5 (2026-08-09) — THE ANNOTATION/CAUSATION CONTRADICTION IS RESOLVED: THE GROUND TRUTH IS THE PROBLEM

Diagnostic prompted by the obvious objection: how can a model WIN DoRothEA edge recovery and score
ZERO on measured perturbation? Answer — test whether **DoRothEA itself** predicts perturbation.
`perturb_residual.py`, K562, 470 TFs, `runs/grn_benchmark/perturb_diag_k562.json`.

| predictor | raw \|dE\| | residual |
|---|---|---|
| **DoRothEA edge (THE GROUND TRUTH)** | **0.5010 [0.5006,0.5014]** | **0.5006 [0.5002,0.5010]** |
| ours314M FFN combined | 0.5239 | 0.4920 |
| responsiveness a(h) | 0.5626 | 0.4697 |
| co-expression | 0.5079 | 0.4991 |
| random | 0.5004 | 0.5003 |

**DoRothEA SCORES 0.5010 AT PREDICTING REAL KNOCKDOWN RESPONSE — CHANCE, on the RAW response, on
470 TFs.** For a binary predictor AUROC = 0.5 + (p-q)/2, so genes that actually respond to knocking
down a TF are enriched for that TF's annotated targets by ~0.2 PERCENTAGE POINTS.

**THE CHAIN IS CONSISTENT, THERE IS NO CONTRADICTION:** DoRothEA does not predict knockdown -> our
model reproduces DoRothEA -> our model should not predict knockdown -> it does not (0.4920).
The model is not broken and the perturbation test is not mis-specified.
**Our model (0.5239 raw) BEATS ITS OWN GROUND TRUTH (0.5010) at predicting real perturbation** —
though only via a(h); the annotation captures neither.

**Escape routes closed.** Weaker residual (a(h) only, b(g) left in): identical numbers. Top-25%
STRONGEST perturbations only (109 TFs, knockdown definitely worked): everything 0.50-0.52. Not a
power problem, not weak knockdown.

**WHY:** DoRothEA is built from BINDING (ChIP-seq, motifs, literature). Binding and function are
decoupled — a TF occupies thousands of promoters and removing it changes almost none of them
(redundancy, buffering, cofactor requirements), while what DOES change is mostly INDIRECT cascade.
Known qualitatively (Cusanovich 2014 and others); the contribution here is the NUMBER, at 470 TFs
against genome-scale Perturb-seq.

**FIELD-LEVEL CONSEQUENCE.** Every method benchmarked on DoRothEA — ours, scGPT, Geneformer, SCENIC,
GENIE3, the whole BEELINE lineage — is optimising toward a target with no measurable relationship to
perturbation outcome. **Our "win" and our "failure" are the same fact seen twice.**

**WHAT TO DO INSTEAD: stop using curated annotation as ground truth.** Train and evaluate against
MEASURED perturbation. ~620 TFs of real labels are already on this disk. Nothing measured here says a
model CANNOT learn that — only that a model trained on masked expression and scored against binding
annotations does not.

### Addendum 6 (2026-08-09) — LEARNED PROBE on frozen representations. Trace signal, not usable.

`runpod_scale/dump_reps.py` + `runpod_scale/perturb_probe.py`. K562, ours314M, cd34 reps (24 x 8,945
x 1,024). Motivation: the shipped probe is ONE hand-designed readout (a norm of a bilinear
cross-term); its 0.4920 rules out that FUNCTION, not the vectors. Low-rank bilinear probe
`s(g,h)=(U'x_g).(V'x_h)`, r=32, trained on the perturbation residual. **Three-way TF split** (282
train / 94 val / 94 test) — never by gene, so a held-out TF's only route to generalisation is the
representation.

| layer | TEST | PERM-TF control | **PAIRED gain [95% CI]** |
|---|---|---|---|
| L6 | 0.5214 | 0.5149 | **+0.0065 [+0.0002,+0.0145]** sig |
| L7 | 0.5229 | 0.5135 | +0.0094 [-0.0005,+0.0206] **n.s.** |
| L9 | 0.5258 | 0.5148 | **+0.0110 [+0.0017,+0.0226]** sig |

baselines on the identical test TFs: a(h) 0.4686, co-expression 0.4978, random 0.4991.
All 24 layers cleared 0.5 in the first pass (0.5099-0.5247) — consistent, not selection.

**1. THE READOUT WAS PART OF THE PROBLEM.** Learned 0.526 vs hand-designed 0.4920. Training the
readout recovers signal the bilinear NORM discarded.

**2. BUT ~85% OF IT IS NOT TF-SPECIFIC.** The TF-IDENTITY PERMUTATION control — score a test TF's
genes with a DIFFERENT test TF's vector, everything else identical — still gets **0.515**. That is
leftover per-gene responsiveness the double z-score did not fully remove, and the probe found it.
**Without this control the 0.526 would have been reported as a positive.**

**3. THE GENUINE TF-SPECIFIC EFFECT IS +0.006 to +0.011 AUROC**, 2/3 layers significant with lower
bounds +0.0002/+0.0017 — would not survive correction over 24 layers. **Real, traceable, unusable.**

**REVISED CLAIM:** not "the representations are empty" but "the representations hold ~1 AUROC point of
TF-specific perturbation information, and the shipped probe read none of it." Both negative for
building; the second is accurate.

**SHARPENS ADDENDUM 5:** DoRothEA scores 0.5010 at predicting perturbation; the model's learned
readout gets 0.526 raw / +0.011 TF-specific. **The model carries MORE perturbation-relevant
information than the annotation it is benchmarked against** — a trace versus none.

**STOP THE PERTURBATION LINE.** Step 2 (fine-tuning, GPU-days) would be chasing a +0.01 effect against
a literature (Ahlmann-Eltze 2025) that says it fails. Not a good bet.
**METHOD RULE ADDED: any learned pair-probe MUST ship a permutation control on the ROW identity.**
A trained bilinear probe will happily learn a per-gene score and present it as an interaction.

### Addendum 7 (2026-08-09) — IT IS NOT DoRothEA. NO CURATED TF-TARGET DATABASE PREDICTS PERTURBATION.

`runpod_scale/db_perturb.py`, K562 genome-scale Perturb-seq, `runs/grn_benchmark/db_perturb_k562.json`.
Databases pulled live from OmniPath (CollecTRI + DoRothEA with A-E confidence levels; sub-resources
split out of the `sources` column). Tests the obvious objection to Addendum 5: maybe DoRothEA is just
a bad database.

| database | perturbed TFs | edges | RAW AUROC | enrichment p-q |
|---|---|---|---|---|
| **DoRothEA level A** (highest conf) | 70 | 6,080 | 0.5007 | **0.15 pp** |
| DoRothEA level B | 48 | 9,037 | 0.5003 | 0.05 pp |
| DoRothEA level C | 259 | 17,169 | 0.5001 | 0.03 pp |
| DoRothEA level D (lowest conf) | 318 | 244,289 | 0.5011 | 0.23 pp |
| **CollecTRI** (modern successor) | 448 | 62,404 | 0.5004 | 0.08 pp |
| TRRUST | 139 | 12,833 | 0.5002 | 0.04 pp |
| ExTRI | 409 | 56,860 | 0.5004 | 0.08 pp |
| TFactS | 47 | 4,939 | 0.5009 | 0.17 pp |
| RegNetwork | 38 | 2,993 | 0.5008 | 0.17 pp |
| NTNU curated | 153 | 16,309 | 0.5004 | 0.07 pp |
| our union (DoRothEA+TRRUST) | 360 | 272,846 | 0.5013 | 0.26 pp |

Residual column is 0.4999-0.5010 throughout. `p-q` = how much more often an annotated target appears
among top-decile responders than among the bottom half: **0.03 to 0.26 PERCENTAGE POINTS**, across
EIGHT independent resources.

**1. GENERALISES THE FINDING FROM ONE DATABASE TO THE CLASS.** Curated TF-target annotation does not
predict what happens when the TF is removed. Not a DoRothEA defect.

**2. CONFIDENCE TIERS RUN THE WRONG WAY.** Level A (manual curation + multiple evidence lines — the
tier everyone filters to) 0.5007 < level D (lowest confidence, largest) 0.5011. What little signal
exists tracks EDGE COUNT, not evidence quality: our 272k-edge union scores highest of all (0.5013)
purely by covering more genes. **Filtering to high-confidence edges does not help and mildly hurts.**

**3. CollecTRI DOES NOT FIX IT.** Actively maintained successor to DoRothEA, purpose-built to improve
on it, and the best-powered row here (448 perturbed TFs): 0.5004.

**4. CONTEXT FOR OUR OWN NUMBERS.** Learned probe 0.526 raw / +0.011 TF-specific (Addendum 6) against
EVERY curated database at 0.500. The model is not underperforming the annotation — it is the only
thing in this comparison carrying any perturbation-relevant signal at all.

Caveats: K562 CRISPRi only; databases are pan-tissue while the readout is one cell line; |dE| is
unsigned so activation and repression are pooled. RPE1 replication not yet run.

---

## 🛑 RETRACTION (2026-08-09) — ADDENDA 5 AND 7 ARE WRONG. METRIC ARTIFACT.

**Addendum 5 ("DoRothEA scores 0.5010 at predicting knockdown — chance") and Addendum 7 ("no curated
database predicts perturbation") are RETRACTED.** Both rest on per-TF AUROC of a SPARSE BINARY
predictor, which is mechanically pinned near 0.5 and whose ceiling I never computed.

**Two errors:**
1. **NO CEILING.** For DoRothEA A the median ACHIEVABLE AUROC given sparsity is **0.5070**, not 1.0.
   Observed 0.5005 is ~7% of the achievable range, not "zero out of one".
2. **NO COVERAGE CHECK.** DoRothEA A has a median of **4 annotated targets per TF, 1 of them measured**
   in Replogle (31.5% coverage). Most TFs were a single-gene test — no per-TF power at all.

**CORRECTED with a properly powered POOLED statistic** — over all annotated (TF,target) pairs, what
fraction of targets land in the top decile of |dE| for their own TF? Null = 10%.

| database | pairs | % in top decile | **fold** | 95% CI |
|---|---|---|---|---|
| **DoRothEA A** | 2,452 | 13.66% | **1.37** | [1.23,1.50] |
| CollecTRI | 15,934 | 11.65% | 1.16 | [1.11,1.21] |
| TRRUST | 2,898 | 11.46% | 1.15 | [1.03,1.26] |
| DoRothEA B | 4,387 | 10.78% | 1.08 | [0.99,1.17] |
| DoRothEA C | 9,079 | 10.61% | 1.06 | [1.00,1.12] |
| DoRothEA D | 119,752 | 10.41% | 1.04 | [1.02,1.06] |
| our union | 135,467 | 10.49% | 1.05 | [1.03,1.07] |

**CURATED DATABASES DO CARRY SIGNAL.** DoRothEA A is enriched **1.37x**, CI clear of 1.0.
**CONFIDENCE TIERS ORDER CORRECTLY: A 1.37 > B 1.08 > C 1.06 > D 1.04** — the OPPOSITE of Addendum 7's
claim, which was the AUROC artifact talking.

**NOT NOVEL EITHER.** [Garcia-Alonso et al., Genome Research 2019](https://genome.cshlp.org/content/29/8/1363)
— the DoRothEA paper itself — benchmarks TF-target resources against TF-perturbation experiments.
**KnockTF** exists specifically as a TF knockdown/knockout expression database for benchmarking
regulons, and CollecTRI/DoRothEA/ChIP-Atlas/TRRUST/RegNetwork have been compared on it. The
binding-vs-function gap is Cusanovich et al. So the "field-level finding" framing was wrong twice
over: wrong statistically AND already covered.

**WHAT SURVIVES, AND IT IS ACTIONABLE.** **OUR ground truth is the union, which is 88% level-D edges
and only 1.05x enriched.** Had we benchmarked on DoRothEA A (1.37x) we would have had a target ~7x
more predictive of real perturbation. **RE-RUN THE WHOLE GRN BENCHMARK ON DoRothEA LEVEL A ONLY.**
Model rankings were established against a ground truth that is itself near-uninformative about
function; they may not survive, or may improve.
**METHOD RULE: for a SPARSE BINARY predictor never quote AUROC without its sparsity ceiling. Prefer a
pooled fold-enrichment against an explicit null. And always report target COVERAGE in the readout
gene space before interpreting any per-TF metric.**

### Addendum 8 (2026-08-09) — THE PROBE ON THE ENRICHMENT METRIC. Model ~ co-expression < DoRothEA A.

Applying the corrected metric to the MODEL, not just the databases, so both sit on one scale:
of the pairs a method NOMINATES, what fraction land in the top decile of |dE| for their own TF?
Null 10%. K562, 470 perturbed TFs, ours314M FFN combined (weights frozen on lung).
NOTE the AUROC ceiling critique applies to a BINARY SPARSE predictor (a database); a continuous
probe is not ceiling-limited the same way — but the comparison is only fair on one metric.

| method | K | pairs | % top decile | fold | 95% CI |
|---|---|---|---|---|---|
| **DoRothEA A (matched K)** | — | 806 | 13.28% | **1.33** | [1.10,1.58] |
| **ours314M (K matched to A)** | — | 806 | 11.91% | **1.19** | [0.97,1.41] |
| co-expression | 20 | 9,400 | 12.51% | 1.25 | [1.19,1.32] |
| ours314M FFN | 20 | 9,400 | 11.70% | 1.17 | [1.11,1.23] |
| ours314M FFN | 100 | 47,000 | 11.57% | 1.16 | [1.13,1.19] |
| co-expression | 100 | 47,000 | 11.27% | 1.13 | [1.10,1.15] |
| **ours314M FFN** | 500 | 235,000 | 11.40% | **1.14** | [1.13,1.15] |
| co-expression | 500 | 235,000 | 10.50% | 1.05 | [1.04,1.06] |
| random | any | — | ~9.7% | 0.97 | [0.94,1.00] |

**1. RETRACTED: "the model carries MORE perturbation-relevant information than the annotation"**
(Addendum 7 closing note). At MATCHED K, **DoRothEA A 1.33 vs ours 1.19** — overlapping, but the
database is nominally ahead and its CI excludes 1.0 while ours does not (lower bound 0.97). The
earlier claim was an artifact of comparing a ceiling-limited binary predictor against a continuous one.

**2. CONFIRMED: the probe IS genuinely enriched** — 1.14x at K=500, CI [1.13,1.15], vs random 0.98.
So real perturbation signal exists in the probe; the residual test's 0.4920 was the same sparse-metric
problem seen from the other side. **Addendum 6's "trace signal" reading was too pessimistic.**

**3. THE MODEL BEATS CO-EXPRESSION ONLY IN THE BROAD RANKING, AND LOSES AT THE TOP.**
K=20: co-exp 1.25 > ours 1.17. K=100: 1.16 vs 1.13. K=500: **1.14 vs 1.05**. The advantage GROWS with
K. **Practically this matters: for a top-20 shortlist — the actual use case — plain co-expression is
as good or better.**

**NET: everything carries a weak signal, nothing carries a strong one.** DoRothEA A 1.33, ours
1.14-1.19, co-expression 1.05-1.25, random 1.00. Differences between methods are small relative to
how far all of them are from usable.

---

## Registered result — PERTURBATION ENRICHMENT, all models, both cell lines (2026-08-09)

`runpod_scale/enrich_bench.py`. `runs/grn_benchmark/enrich_{k562,rpe1}.json`. Metric: of the (TF,gene)
pairs a method NOMINATES, what fraction land in the top decile of |dE| for their own TF? Null 10%.
No AUROC ceiling; a continuous probe and a binary database sit on the same scale. K562 scored on the
cd34 prep (haematopoietic, matched), RPE1 on gut (epithelial). Combiner weights fit on DoRothEA on the
same tissue — no leakage, since the EVALUATION target is perturbation.

**K562 (470 perturbed TFs)** | **RPE1 (gut prep)** — fold enrichment

| method | K562 matched | K20 | K100 | K500 | RPE1 matched | K20 | K100 | K500 |
|---|---|---|---|---|---|---|---|---|
| **co-expression** | **1.48** | **1.25** | 1.13 | 1.05 | **3.25** | **2.99** | **2.46** | 1.75 |
| **scGPT attn** | 1.27 | 1.22 | **1.14** | 1.05 | 2.36 | 2.71 | 2.44 | **1.96** |
| DoRothEA A (ref) | 1.33 | — | — | — | 2.21 | — | — | — |
| ours1.13B FFN | 1.00 | 1.10 | 1.15 | **1.13** | 1.78 | 1.10 | 1.38 | 1.45 |
| ours314M FFN | 0.96 | 1.08 | 1.09 | 1.10 | 1.63 | 1.53 | 1.61 | 1.64 |
| scGPT cosine | 1.00 | 0.93 | 0.96 | 0.94 | 1.68 | 1.26 | 1.23 | 1.07 |
| random | 0.84 | 0.97 | 0.95 | 0.97 | 1.05 | 0.97 | 0.96 | 0.99 |

**1. OUR MODELS ARE NOT BEST AT PERTURBATION — CO-EXPRESSION AND scGPT ATTENTION ARE.** True in BOTH
cell lines and strongest where it matters (top of the ranking): RPE1 K=20 co-expression **2.99** vs
ours314M 1.53; K562 matched-K co-expression 1.48 while BOTH our models sit at chance (0.96, 1.00).
**RETRACTS Addendum 8's closing note ("the model is the only thing carrying perturbation signal") —
that was an artifact of never running co-expression and scGPT on this metric.**

**2. WE LEAD ONLY IN THE BROAD TAIL.** K562 K=500: ours1.13B 1.13 [1.12,1.14] vs co-expression 1.05.
Real and tight, but K=500 is the least useful regime — nobody tests 500 candidates.

**3. SCALING DOES NOT RESOLVE.** K562 favours 1.13B (1.13 vs 1.10); RPE1 favours 314M (1.64 vs 1.45).

**4. THE TWO BENCHMARKS RANK METHODS IN OPPOSITE ORDERS — the sharpest form of the annotation/causation
result.** Co-expression scores **0.067** on forward DoRothEA P@20 where ours314M gets **0.167**; and
**2.99** on RPE1 perturbation where ours314M gets **1.53**. Not "our model fails" — the two targets
DISAGREE ABOUT WHO IS GOOD. Any claim of the form "method X infers regulatory networks" is
target-dependent, and the field reports only the annotation target.

Sanity: random 0.95-1.05 throughout; DoRothEA A reproduces its 1.33 on K562. Absolute folds are not
comparable ACROSS cell lines (different gene pools/panel sizes) — only the ordering within a line is.

---

## 🛑 RETRACTION (2026-08-09) — "OURS BEATS scGPT" DOES NOT SURVIVE A CLEANER GROUND TRUTH

Our ground truth was the DoRothEA+TRRUST union: **88% DoRothEA level-D, enriched only 1.04-1.05x for
real perturbation** (level A is 1.37x). Re-ran the benchmark on **A+B+C** (drops level D; level A
alone is too thin — 19-45 TFs with >=20 targets vs 194-289 for the union; A+B+C keeps 134-210).
`replicate_score.py --gt-omnipath ... --gt-levels A,B,C`; `runs/grn_benchmark/gt_{union,ABC}.json`,
`revABC.json`.

**FORWARD P@20 — random effects over 5 held-out tissues, frozen lung fit**

| method | union GT | lift | **A+B+C GT** | lift |
|---|---|---|---|---|
| **scGPT cosine** | 0.1128 [0.1049,0.1208] | 2.13x | **0.0630 [0.0564,0.0696]** | **6.89x** |
| **ours314M FFN** | **0.1583 [0.1311,0.1854]** | 2.98x | 0.0494 [0.0347,0.0641] | 5.38x |
| scGPT attn | 0.1003 [0.0831,0.1175] | 1.89x | 0.0355 [0.0246,0.0463] | 3.87x |

**REVERSE hit@10 under A+B+C:** scGPT attn rev-combined **0.216 [0.177,0.254]** ~ ours314M
topk-mean-rank **0.211 [0.169,0.253]** ~ ours314M topk-min-rank 0.203 — **PARITY.**

**1. THE HEADLINE IS RETRACTED.** On the union, ours314M beat scGPT on forward with non-overlapping
CIs (0.158 vs 0.113) and on reverse (0.508 vs 0.355). On A+B+C the forward ordering REVERSES (scGPT
nominally ahead, CIs overlapping) and reverse flattens to a TIE. **The win was specific to the
level-D bulk — the part of the annotation with essentially no relationship to function.**

**2. LIFT RISES FOR EVERYONE** (scGPT 2.13x -> 6.89x, ours 2.98x -> 5.38x). Absolute P@20 falls
because there are far fewer true edges, but every method does much better RELATIVE TO CHANCE against
the cleaner target. **A+B+C is a harder but more informative benchmark and should be the default.**

**3. CONSISTENT WITH THE PERTURBATION RESULT.** scGPT/co-expression beat us on measured perturbation
in both cell lines, and scGPT also beats us on the HIGH-CONFIDENCE annotation. Our advantage lived
entirely in the low-confidence bulk. The two findings now AGREE rather than conflict.

**BUG FIXED (could have corrupted earlier runs):** in `replicate_score.py`, `rev_c`/`rev_s` were only
assigned inside the `if layered:` branch. An unlayered spec (e.g. scGPT cosine) either CRASHED if it
ran first, or SILENTLY INHERITED the previous spec's array if a layered one ran first. Now reset per
tissue/spec. Any earlier run mixing layered and unlayered specs should be treated as suspect.

**CONSEQUENCE: every model ranking registered before this addendum was measured against the weak
union target and must be re-derived on A+B+C before use.**

### Addendum 9 (2026-08-09) — 1.13B UNDER A+B+C. THE SCALING RESULT ALSO DOES NOT SURVIVE.

Cluster run, all 5 held-out tissues, frozen lung fit. `/data/gt_1p13B_{union,ABC}.json`.

**FORWARD P@20 — random effects**

| method | union GT | **A+B+C GT** |
|---|---|---|
| **scGPT cosine** | 0.1128 [0.1049,0.1208] | **0.0630 [0.0564,0.0696]** |
| ours314M FFN | 0.1583 [0.1311,0.1854] | 0.0494 [0.0347,0.0641] |
| **ours1.13B FFN** | **0.1780 [0.1450,0.2120]** | 0.0470 [0.0360,0.0580] |
| ours1.13B attn | 0.1080 [0.0880,0.1290] | 0.0470 [0.0340,0.0600] |
| scGPT attn | 0.1003 [0.0831,0.1175] | 0.0355 [0.0246,0.0463] |

**REVERSE hit@10 under A+B+C:** scGPT cosine **0.2502 [0.2361,0.2644]** > scGPT attn 0.216 >
ours314M 0.211 > ours1.13B attn 0.180 > ours1.13B FFN 0.128.

**1. scGPT IS THE BETTER METHOD ON BOTH TASKS against the higher-confidence target.** Forward 0.063
vs our 0.047-0.049; reverse 0.250 vs our best ~0.21.

**2. "SCALING HELPS FORWARD" IS RETRACTED.** Union: 1.13B 0.178 > 314M 0.158 at ALL SIX fit tissues.
A+B+C: **0.047 vs 0.049 — identical.** The scaling benefit lived entirely in the level-D bulk.

**3. THE SCALING DISSOCIATION (helps forward / hurts reverse) IS RETRACTED** — a property of the weak
target, not of the models.

**WHAT SURVIVES THE SESSION.** Almost none of the positives; the negatives are the durable part:
* curated annotation carries weak perturbation signal (DoRothEA A 1.37x, D 1.04x) and **our benchmark
  target was 88% level D**;
* on MEASURED perturbation, co-expression and scGPT beat us in both cell lines
  (`benchmarks-rank-methods-oppositely`);
* on HIGH-CONFIDENCE annotation, scGPT beats us on both directions;
* only the **bilinear-FFN directed hierarchy** is unchallenged — no prior art, immune to the degree
  confound by construction — but weak (0.551) with no causal content.

**BOTTOM LINE: our model does not lead on GRN inference.** It led on a benchmark whose ground truth
was dominated by the least reliable tier of a curated database, and the lead disappears when that
tier is removed. Every pre-Addendum-9 ranking in this file is conditioned on the weak target.

### Addendum 10 (2026-08-09) — DO THE WEAK SIGNALS COMBINE? NO. REDUNDANT, AND DILUTING.

`runpod_scale/combine_perturb.py`, `runs/grn_benchmark/combine_{k562,rpe1}.json`. Logistic combiner
over per-TF PERCENTILE features (DoRothEA A membership, co-expression, ours314M/1.13B FFN, scGPT
attn/cosine), **fit on 60% of TFs, evaluated on HELD-OUT TFs**, scored with the same fold-enrichment
metric so combiner and parts are directly comparable on the same test TFs.

| method | K562 K20 | K562 K100 | RPE1 K20 | RPE1 K100 |
|---|---|---|---|---|
| **scGPT attn** | **1.32** [1.21,1.43] | **1.16** [1.12,1.21] | **2.71** [2.45,2.97] | **2.37** [2.26,2.48] |
| co-expression | 1.23 | 1.10 | 2.62 | 2.10 |
| ours314M FFN | 1.10 | 1.12 | 1.63 | 1.60 |
| ours1.13B FFN | 1.10 | 1.15 | 1.17 | 1.39 |
| DoRothEA A | 1.10 | 0.99 | 1.02 | 0.96 |
| scGPT cosine | 0.99 | 1.00 | 1.14 | 1.13 |
| DB + co-expression | 1.24 | 1.10 | 2.60 | 2.10 |
| DB + models | 1.09 | 1.11 | 1.71 | 1.89 |
| ALL FEATURES | 1.22 | 1.17 | 2.06 | 1.88 |

**1. COMBINING NEVER BEATS THE BEST SINGLE FEATURE** in either cell line at either K, and on RPE1 it
actively HURTS (scGPT attn alone 2.71 vs everything-combined 2.06). Held-out TFs, so this is not
overfitting — **the features are REDUNDANT.** They all read the same weak thing (co-regulation with
the TF), so pooling adds nothing and the weak members dilute the strong one.

**2. scGPT ATTENTION IS THE SINGLE BEST PERTURBATION PREDICTOR** — both cell lines, both K. Not ours.

**3. DoRothEA A COLLAPSES AT FIXED K** — 1.10 (K562) and 0.96-1.02 (RPE1) versus 1.33/2.21 at
matched-K. Matched-K gives it only a handful of high-confidence picks; forced to name 20 or 100
targets it runs out and the extras are noise. **Its apparent strength was partly a COVERAGE effect:
good on the few genes it commits to, nothing to say beyond them.** Quote matched-K and fixed-K
together or the number is misleading.

**THE PERTURBATION LINE IS CLOSED FROM THREE DIRECTIONS:** the model alone does not predict it
(Addendum 6), a trained readout on its representations barely does (+0.011), and the model combined
with database + co-expression does not beat scGPT attention alone. Each was worth testing; each is
negative.

### Addendum 11 (2026-08-09) — NETWORK SET OPERATIONS (cascade/prune). Interpolates, never exceeds.

`runpod_scale/network_ops.py`, `runs/grn_benchmark/netops_rpe1.json`. Addendum 10 fitted a weighted
SUM of scores, which cannot express "use the database's edges first, then extend" — the curated net
and the model have different SHAPES (DB commits to ~4 genes/TF and is good on them; the model ranks
everything and is mediocre at the head). Tested at a fixed budget of K nominations per TF.

**RPE1, K=20** — extender = ours314M FFN:
db-only **1.94** [1.37,2.51] (only 175 preds) > CASCADE db->model 1.71 > PRUNE 1.63 > model-only 1.32.
**RPE1, K=20** — extender = co-expression:
co-expression alone **2.79** [2.34,3.24] > PRUNE 2.61 > CASCADE db->model 2.32 > db-only 1.94.
K=50 same ordering. **NO strategy beat both its parts, in any configuration.**

**THE MECHANISM — a cascade helps only if the DB core is MORE precise than the extender's head:**
* vs our model (head 1.32): DB edges (1.94) ARE better -> cascade lifts 1.32 -> 1.71. Real gain, but
  still below db-only.
* vs co-expression (head 2.79): DB edges are WORSE -> putting them first DISPLACES better picks and
  drags 2.79 -> 2.32.

**GENERAL CONCLUSION: the operations move along a PRECISION/COVERAGE FRONTIER without moving the
frontier.** The DB and the model are not carrying orthogonal information about different edges — they
rank the SAME quantity (co-regulation with the TF) at different precision and coverage. Set ops
rearrange which end of one ranking the budget is spent on; they cannot create information neither
source has. This is the mechanism behind Addendum 10's redundancy result, not just a restatement.

**THE USABLE TRADE-OFF:** a few high-confidence edges per TF -> **DoRothEA A (1.94x, ~4 genes/TF)**;
20+ per TF -> **co-expression (2.79x, unlimited coverage)**. Our model is dominated in both regimes.

**CAVEAT: RPE1 only.** K562 not run; the two lines have disagreed on ordering before.

---

## Registered result — THE FFN WEIGHT PROBE IS OFF-MANIFOLD (2026-08-09, circuits fork)

**Structural fact, verified in `scale_lib.py`:** `BilinearFFN.forward(x) = linear2(linear1a(x) *
linear1b(x))` is POSITION-WISE, and `Block.forward` mixes positions ONLY through attention. So
**attention is the sole gene->gene channel in this architecture.** But the shipped probe computes
`ag[:,None,:] * B[None]` — `linear1a(x_g) (*) linear1b(x_h)` — feeding TWO DIFFERENT GENES into the
two branches of a position-wise layer. **The model never performs that computation.**

**Empirical confirmation.** Ran `insilico_ko.py` (knock each TF to the lowest bin, re-run the full
forward, measure |dyhat| for every other gene) on cd34 and lung, then correlated it with the weight
probe per TF:

| | annotation A+B+C (lift) | perturbation K562 (matched K) | rho vs FFN probe |
|---|---|---|---|
| ours314M FFN weight probe | **4.88-7.36x** | 0.96 | — |
| **in-silico KO (full causal sim)** | **1.23-1.38x** | **1.18** | **+0.015 / -0.021** |
| scGPT cosine | 6.48-6.83x | — | — |
| co-expression | — | 1.48 | +0.04 / +0.34 |

**1. THE WEIGHT PROBE AND THE MODEL'S ACTUAL CAUSAL BEHAVIOUR ARE UNCORRELATED** — per-TF Spearman
**+0.015** (cd34, 136 TFs) and **-0.021** (lung, 112 TFs). If the cross-term captured anything the
model computes, knocking g down and watching h move would agree with it. It agrees with NOTHING.
**Our best-scoring probe reads a quantity the forward pass never evaluates.**

**2. THE MODEL'S REAL CAUSAL BEHAVIOUR DOES NOT ENCODE THE ANNOTATION** — in-silico KO lift 1.23-1.38x
on A+B+C (0.99-1.26x on the union, i.e. chance) vs the weight probe's 4.88-7.36x. What "recovers
DoRothEA" is a static weight statistic, not the model's computation.

**3. BUT THE CAUSAL READOUT WINS WHERE CAUSALITY IS MEASURED** — perturbation matched-K: in-silico KO
**1.18** vs weight probe **0.96**. The ordering FLIPS with the target, now visible WITHIN ONE MODEL
depending only on how it is read out. (Both still below co-expression 1.48.)

**WHAT THIS DOES NOT SETTLE.** In-silico KO is an END-TO-END causal readout, not a circuit
decomposition: it measures the TOTAL effect of knocking down g, summed over all paths. A decomposition
can isolate a SUBSET of paths that is cleaner than the total (the direct 1-step attention path may
carry structure that indirect cascade washes out). **1.18 is NOT an upper bound on a path-level
method.** The circuit programme survives.

**IMPLICATION FOR EVERY PRIOR FFN RESULT IN THIS FILE:** the bilinear cross-term family — including
the directed-hierarchy result, which used one half of it — is a weight statistic with no demonstrated
correspondence to the model's computation. Treat "the model encodes X" claims from it as claims about
the WEIGHTS, never about what the model does.

### Addendum 12 (2026-08-09) — CO-EXPRESSION AS THE BASE. Nothing improves it. Combining is CLOSED.

`runpod_scale/coexp_base.py`. Addendum 11 always used the DB as the base — wrong way round, since
co-expression is the strongest component. Here co-expression shortlists M candidates and the model (or
DB) picks the best K=20 within it — an easier job than ranking ~8,000 genes, and NOT expressible as a
weighted sum (the model can never promote a gene co-expression did not shortlist).

RPE1, K=20, baseline co-expression alone **2.99**:
coexp-200 -> scGPTattn 3.13 · scGPTattn-200 -> coexp 3.12 · coexp-50 INT scGPTattn-50 3.10 ·
coexp-50 -> DB-then-coexp 2.98 · coexp + DB promoted 2.94 · **coexp-200 -> ours314M 2.54** ·
ours314M-50 -> coexp 1.93. All CIs overlap the baseline; our model actively DEGRADES it.

**PAIRED test (the correct statistic — overlapping CIs are not a test) of the best variant
(coexp-200 filtered by scGPT attention) vs co-expression alone:**
* **RPE1, 149 TFs: +0.104 fold [-0.198,+0.406] n.s.**
* **K562, 470 TFs: -0.011 fold [-0.101,+0.078] n.s.** — well powered, estimate is essentially ZERO.
The apparent +0.14 on RPE1 was noise.

**COMBINING IS NOW CLOSED FROM THREE INDEPENDENT DIRECTIONS:**
1. weighted score blending (Addendum 10) — never beats the best single feature;
2. DB-first cascades/pruning (Addendum 11) — interpolates, never exceeds;
3. co-expression-first filtering (here) — paired gain indistinguishable from zero.

**WHY, and it is the same reason each time:** these methods are not describing DIFFERENT edges. They
all estimate ONE quantity — how strongly gene h moves with TF g — at different accuracies.
Co-expression estimates it best; the model and the DB are noisier estimates of the same thing, so
mixing them can only add noise. Combining requires complementary information, and there is none.

**BOTTOM LINE FOR PERTURBATION PREDICTION: plain gene-gene co-expression beats a foundation model, a
curated database, and every combination of the three.**

---

## Registered result — CIRCUIT PATHS (2026-08-09, circuits fork). Method correct, ceiling low.

`runpod_scale/circuit_paths.py`. Scores the path the model ACTUALLY has, through the only channel
that can carry gene->gene influence (attention):

    edge(g->h) = sum_L sum_heads a^{L,head}_{h<-g} * < grad_{ao^L_h} yhat_h , W_O W_V x_g >

attention = did info move; OV = WHAT moved; decoder gradient = did it matter for predicting h.
**Direct path isolated by DETACHING attention outputs of all layers after L**, so gradient reaches
layer L only through position-local ops — which also sidesteps post-LN (no clean residual stream to
decompose by hand; autograd handles the LayerNorms). 24 layers, 128 cells, cd34 + lung.
**2-step composition** g -(L1)-> m -(L2)-> h over all L1<L2, SIGNED so inhibition-of-inhibition
composes correctly; 495 genes serve as intermediates.

**STRUCTURAL WINS OVER THE SHIPPED PROBE**
* **Natively DIRECTED**: TF-TF |S-S^T|/|S| = **1.30** (1-step), **1.20** (2-step), vs the shipped
  symmetrised cross-term's **0.0000 exactly**.
* **SIGNED**: 59.6% negative — activation vs repression, which no previous probe had.

**VALIDATION — the two independent causal readouts AGREE, and neither agrees with the weight probe**
(per-TF Spearman, 129 TFs, cd34):

| pair | rho |
|---|---|
| **CIRCUIT vs in-silico KO** | **+0.397** |
| CIRCUIT vs scGPT attn | +0.164 |
| CIRCUIT vs FFN weight probe | +0.099 |
| CIRCUIT vs co-expression | +0.096 |
| in-silico KO vs FFN weight probe | **+0.015** |

Path attribution and full-model simulation converge (+0.40) — so the circuit computation is CORRECT.
Both are orthogonal to the weight statistic, confirming [[ffn-probe-is-off-manifold]].

**PERFORMANCE — K562 perturbation enrichment (fold over chance)**

| method | matched K | K=20 | K=100 |
|---|---|---|---|
| co-expression | **1.48** | **1.25** | 1.13 |
| DoRothEA A | 1.33 | — | — |
| scGPT attn | 1.27 | 1.23 | **1.14** |
| **CIRCUIT 2-step** | **1.19** | **1.12** | **1.11** |
| in-silico KO | 1.18 | 1.10 | 1.01 |
| **CIRCUIT 1-step** | 1.17 | 1.06 | 1.08 |
| ours314M FFN | 0.96 | 1.08 | 1.09 |
| random | ~1.0 | ~0.98 | ~0.96 |

**1. COMPOSITION HELPS — the graph structure carries real extra information.** 2-step beats 1-step at
EVERY K (1.12 vs 1.06 at K20, 1.11 vs 1.08 at K100), and correlates only +0.29 with it, so it is not
a rescaling. **This is the first evidence in the project that multi-step structure adds anything.**

**2. BUT THE CEILING IS LOW.** Everything the model actually computes — 1-step 1.17, 2-step 1.19,
full simulation 1.18 — clusters at 1.1-1.2, below scGPT attention (1.27) and co-expression (1.48).

**3. THE INTERPRETABLE NEGATIVE.** Three independent causal readouts of the model's computation agree
with each other and all land in the same weak band. **We can now measure what the model genuinely
computes, and what it computes is a weaker version of co-expression, not regulation.** This is a much
stronger negative than any prior one, because it is no longer "maybe we read it wrong": the readout is
validated (+0.40 against an independent causal measurement), directed, signed, and path-decomposed.

**UNTESTED:** annotation (A+B+C) scoring of the circuit edges; lung replication; >2-step paths;
per-head attribution (which heads carry the signal); whether the 2-step gain grows with more steps.

### Addendum — k-STEP COMPOSITION + TF-SPECIFICITY CONTROL (2026-08-09, circuits fork)

k-step paths g -(L1)-> m1 -> ... -> h over strictly increasing layers, SIGNED, DP over layers
(`cd34_circ_k{1..5}.npz`), 495 intermediates. Then the control that decides everything:
**score TF g's genes with a DIFFERENT TF's ranking**, 20 permutations, paired bootstrap over TFs.

**RAW enrichment rises with k (K=20: 1.06 -> 1.12 -> 1.16 -> 1.13 -> 1.18) BUT SO DOES THE
DEGENERACY:** distinct genes in the union of all TFs' top-20 collapses **1,640 -> 799 -> 450 -> 232 ->
129** (co-expression 2,230). Successive composition converges on a dominant mode — "genes that respond
to everything". rho(k vs k-1) rises 0.29 -> 0.76 -> 0.79 -> 0.83 while magnitudes grow: power
iteration. **So the k-trend in RAW score is mostly the degeneracy, not better regulation.**

**THE DECIDING CONTROL — K=100, 470 TFs, 20 permutations, paired bootstrap:**

| method | raw fold | permuted-TF | **TF-specific gain** | 95% CI |
|---|---|---|---|---|
| k=1 circuit | 1.082 | 1.045 | **+0.037** | [+0.008,+0.066] **SIG** |
| k=2 circuit | 1.110 | 1.100 | +0.010 | [-0.019,+0.040] n.s. |
| k=3 circuit | 1.135 | 1.098 | **+0.037** | [+0.010,+0.066] **SIG** |
| k=5 circuit | 1.155 | 1.116 | **+0.039** | [+0.012,+0.066] **SIG** |
| co-expression | **1.127** | 1.119 | +0.009 | [-0.027,+0.045] n.s. |
| scGPT attn | 1.089 | 1.088 | +0.001 | [-0.031,+0.036] n.s. |

**THE CIRCUIT EDGES ARE THE ONLY METHODS WITH RESOLVABLE TF-SPECIFIC SIGNAL. CO-EXPRESSION AND scGPT
ATTENTION HAVE NONE.** Co-expression wins RAW (1.127) but its permuted baseline is 1.119 — **99% of
its performance is TF-AGNOSTIC.** It predicts WHICH GENES RESPOND, not which TF you asked about. The
circuit is the reverse: lower raw score, genuinely distinguishes TFs.
**The TF-specificity ordering is the REVERSE of the raw-enrichment ordering** — the distinction this
project has circled all session, with the circuit on the right side of it for the first time.

**CAVEATS, MANDATORY WHEN QUOTING.** Effect is small (+0.04 fold ~ 0.4 percentage points of hit rate).
**k=2 is n.s. (+0.010) while k=1/3/5 are SIG — noise floor ~±0.03, so the k-TREND IS NOT RELIABLE**;
do not claim more steps help. 6 methods, 3 significant — modest against multiple comparisons. One cell
line, one tissue prep. **The same test at K=20 found NOTHING significant including co-expression**, so
this rests entirely on K=100 power. What raises it above noise is the PATTERN: the TF-specificity
ordering inverts the raw ordering consistently across three independent k values.

**NEXT:** replicate on RPE1 and on lung (`lung_circuit314M.npz` exists); test whether combining
co-expression (raw strength) with circuit (TF-specificity) beats either — the first combination in
this project with a mechanistic reason to be COMPLEMENTARY rather than redundant.

### 🛑 RETRACTION — THE CIRCUIT TF-SPECIFICITY RESULT DOES NOT REPLICATE (2026-08-09)

The previous addendum reported circuit edges as **the only method with resolvable TF-specific signal**
(+0.037..+0.043 SIG on cd34/K562, while co-expression showed +0.009 n.s.). Replicated across three
tissue preps x two cell lines with `circuit_combine.py` (K=100, 20 permutations, paired bootstrap).

**TF-specific gain (raw − permuted-TF), circuit k=1:**

| prep / line | circuit k=1 | co-expression |
|---|---|---|
| cd34 / K562 | **+0.037 SIG** | +0.005 |
| lung / K562 | **−0.012** | +0.038 |
| gut / K562 | +0.038 (lo −0.002) | −0.003 |
| lung / RPE1 | +0.006 | +0.051 |
| gut / RPE1 | +0.017 | +0.181 |

**RANDOM EFFECTS over the 5 combinations:**
* circuit k=1 **+0.0172 [−0.0092, +0.0436] n.s.**, positive in 4/5
* co-expression **+0.0544 [−0.0378, +0.1466] n.s.**, positive in 4/5
* K562 only: circuit +0.021 [−0.050, +0.092] n.s.

**1. RETRACTED: "circuit edges are the only method with TF-specific signal."** Pooled, the circuit's
gain is n.s., and **co-expression's pooled estimate (+0.054) is LARGER than the circuit's (+0.017)** —
the reverse of the single-prep conclusion. cd34/K562 was one draw of five; lung/K562 is negative.

**2. WHAT SURVIVES.** The raw-enrichment observation holds in 2/3 K562 preps: circuit k=5 beats
co-expression on RAW at K=100 (cd34 1.155 vs 1.127; gut 1.330 vs 1.255) — but NOT on lung, and not on
RPE1 (gut/RPE1 co-expression 2.459 vs circuit 2.193). No consistent winner.

**3. COMBINATION FAILS TOO — a fourth independent closure.** co-expression + circuit, tried as
weighted sum (w = 0.25/0.5/1.0), product, and coexp-shortlist-then-circuit-rerank (M = 200/500):
**every variant lands between its parents on raw (1.111-1.131 vs circuit k=5's 1.155) and DILUTES
TF-specificity (+0.004..+0.023, all n.s., vs +0.037/+0.043 SIG).** The mechanistic argument for
complementarity — that the permutation control proved they measure different things — did not hold up
once the TF-specificity itself failed to replicate.

**METHOD LESSON, THE SESSION'S RECURRING ONE:** a single prep x cell-line combination is one draw.
The cd34/K562 result had 470 TFs, 20 permutations, a paired bootstrap and a CI clear of zero, and it
still did not replicate. **Require replication across preps AND cell lines before believing any
TF-specificity claim at this effect size (~0.04 fold = 0.4 pp of hit rate).**

---

## 🔴 FOUNDATIONAL RESULT (2026-08-10) — THE TARGET IS BARELY REPRODUCIBLE. THIS EXPLAINS EVERYTHING.

Asked from first principles why models do not learn regulation. Measured the reproducibility of the
thing every method in this project has been trying to predict. Replogle `obs/gene_transcript` contains
the SAME gene targeted by TWO independent guide sets (`A1BG_P1`, `A1BG_P2`) — 789 such genes in K562,
136 in RPE1. That is the correct replicate for "the response to knocking down gene X".

**SPLIT-HALF REPRODUCIBILITY, matched gene / different guide set:**

| | K562 (789 genes) | RPE1 (136 genes) |
|---|---|---|
| RAW response profile | **r = +0.0099** | +0.0828 |
| after removing a(h) | +0.0051 | +0.0322 |
| after removing a(h)+b(g) | +0.0051 | +0.0322 |
| mismatched (shuffled) control | +0.0047 | — |
| retrieval AUROC (matched vs 200 mismatches) | **0.5438** | — |
| top-10%-effect subset only | +0.0186 | −0.056 |

**1. THE RESPONSE TO KNOCKING DOWN A SPECIFIC GENE IS ALMOST NOT REPRODUCIBLE.** Matched r 0.0099 vs
mismatched 0.0047; retrieval AUROC 0.544. **At this measurement precision "the response to knocking
down gene X" is barely a well-defined quantity.**

**2. THE ATTENUATION CEILING FOR ANY MODEL: r_max ~ sqrt(reliability) = 0.07 (K562), 0.18 (RPE1).**
No method, however good, can correlate better than that with a held-out measurement. **Every weak
result in this file — 1.1-1.5x enrichment, AUROC 0.50-0.55 — is consistent with this ceiling.**

**3. VARIANCE DECOMPOSITION: the interaction term is 96% (K562) / 80% (RPE1) of the response variance,
and ~99% of THAT is noise.** Learnable TF-specific signal is **~0.5% of total variance in K562,
~2.6% in RPE1**.

**4. "MODELS TAKE A SHORTCUT" IS THE WRONG DIAGNOSIS — PREDICTING THE MEAN IS OPTIMAL, NOT LAZY.** The
per-gene and per-perturbation main effects are only 1.3%+2.5% (K562) of variance, so an MSE model is
NOT mostly fitting the mean because the mean is big. It outputs ~the mean because **the residual is
~99% unpredictable and the conditional mean is the Bayes-optimal answer.** Reweighting the loss toward
the residual would amplify noise.

**5. NOT FIXABLE BY CONDITIONING.** Restricting to strong effects does not help (K562 0.005 -> 0.008;
RPE1 0.032 -> -0.11). Binning genes into modules of 10/50 barely helps (0.005 -> 0.010; 0.032 ->
0.036).

**⚠️ 6. CORRECTION TO A REGISTERED RESULT.** The cross-cell-line "TF-specific signal is real and
reproducible at AUROC 0.8165" ([[task-level-eval-reframes-grn]] Part C) matched perturbations on the
FULL id — i.e. **the SAME guide construct in both cell lines, which shares its off-target profile.**
DIFFERENT guides against the same gene agree at r = 0.0099. **That result may reflect guide-level
effects rather than gene-level regulation and should not be cited as evidence that the regulatory
target exists.**

**CONSEQUENCE FOR THE RESEARCH PLAN: this is a DATA problem, not an objective or architecture problem.**
A new loss, a GRN-shaped inductive bias, or a causal architecture all constrain a model toward a
signal that is ~1% reproducible. **Fix the measurement first: find the granularity, aggregation or
dataset where the effect replicates, and report every model against the sqrt(reliability) ceiling
rather than against 1.0.**

### DATASET RELIABILITY SURVEY (2026-08-10) — 160x SPREAD. REPLOGLE IS THE WORST OF SIX.

`runpod_scale/dataset_reliability.py`. Same metric for every dataset: split a perturbation's cells
(or its two guides) into halves, take each half's mean profile minus control, correlate over the
top-4,000 expressed genes. **RESIDUALISED** = after removing the mean perturbation profile, i.e. the
perturbation-SPECIFIC part — necessary because a screen whose perturbations all hit one pathway looks
reliable purely from the shared response (Adamson's mismatched control is 0.586 raw, 0.115 residual).

| dataset | cells | perts | cell-split | guide-split | **residualised** | **ceiling** |
|---|---|---|---|---|---|---|
| **Adamson** | 68,603 | 86 | 0.945 | — | **+0.820** | **0.91** |
| dixit_7_days | 33,013 | 10 | 0.532 | 0.429 | +0.249 | 0.50 |
| shifrut | 52,236 | 20 | 0.506 | 0.361 | +0.206 | 0.45 |
| dixit | 19,268 | 10 | 0.243 | 0.146 | +0.059 | 0.24 |
| Replogle RPE1 | (pseudobulk) | 2,394 | — | 0.083 | +0.032 | 0.18 |
| **Replogle K562** | (pseudobulk) | 9,867 | — | **0.0099** | **+0.005** | **0.07** |

**1. RELIABILITY SPANS TWO ORDERS OF MAGNITUDE (+0.005 to +0.820) AND NOBODY REPORTS IT.** It is a
property of the DATASET, not the method, and it hard-caps every model evaluated on it.

**2. REPLOGLE — the field's most-used perturbation benchmark, and the one this whole project used —
IS THE LEAST RELIABLE OF THE SIX.** Ceiling 0.07 (K562) / 0.18 (RPE1). **Every weak result in this
file was measured against a target that cannot support a strong one.**

**3. ADAMSON HAS A CEILING OF ~0.91.** A model can be meaningfully tested there. If it scores 0.3
against 0.91 that is a real partial success; on K562 the same model cannot exceed 0.07 no matter what.

**CAVEATS.** Adamson is cell-split (optimistic) vs Replogle guide-split (conservative) — not strictly
comparable. Dixit gives both and the ratio is ~0.6, so Adamson's guide-split would be ~0.5, still
~50x Replogle. Adamson is narrow: 86 perturbations, nearly all UPR, with deep per-perturbation
coverage — high reliability but limited scope. Dixit/dixit_7_days have only 10 usable perturbations.
The Replogle rows are guide-split on pseudobulk, so cell-split is not available for them.

**ACTION: re-evaluate every method on Adamson.** It is the only local dataset where the ceiling is
high enough for a result to mean anything. Report all scores as a FRACTION OF THE CEILING, not raw.

### ADAMSON EVALUATION (2026-08-10) — the task IS solvable on reliable data; SPECIFICITY still is not

`runpod_scale/adamson_eval.py`. 68,603 cells, 86 perturbations, 4,888 genes, 24,263 controls.
**Measured ceiling on |Delta|: split-half r = 0.9426 -> a perfect model reaches corr ~0.971.**
Every score also gets a PERTURBATION-IDENTITY permutation control (score p's genes with a DIFFERENT
perturbation's ranking), 20 draws.

| method | corr | perm | **gain** | fold@100 | perm | **gain** | % of ceiling |
|---|---|---|---|---|---|---|---|
| co-expression \|r\| | **0.400** | 0.346 | **+0.054** | **5.24** | 5.09 | +0.15 | **41.2%** |
| model emb cosine | 0.055 | 0.012 | **+0.042** | 1.14 | 1.05 | +0.09 | 5.6% |
| random | 0.013 | 0.011 | +0.001 | 0.99 | 0.95 | +0.04 | 1.3% |

**1. DATASET CHOICE DOMINATES METHOD CHOICE.** The SAME co-expression baseline scores **fold 5.24 on
Adamson vs 1.13-1.48 on Replogle** — a ~4x difference from changing the dataset, larger than any
method difference measured in this entire file. **The reliability survey was actionable: the task is
tractable when the target is measurable, and Replogle was the problem.**

**2. BUT PERTURBATION-SPECIFICITY REMAINS HARD EVEN HERE.** Co-expression's permuted control is 0.346
against a real 0.400 — **86% of its performance is perturbation-AGNOSTIC.** Adamson's perturbations
nearly all hit the UPR, so they share a large common response, and "which genes respond to anything"
carries most of the score. The specific gain is only +0.054 (fold +0.15).

**3. OUR MODEL IS FAR BEHIND ON RAW SCORE BUT PROPORTIONALLY MORE SPECIFIC.** emb cosine corr 0.055
(5.6% of ceiling) vs co-expression 0.400 — but the GAINS are comparable (+0.042 vs +0.054). Almost all
of the model's small signal is perturbation-specific; most of co-expression's larger signal is not.
**Do not over-read this**: the circuit TF-specificity result had the same shape and failed replication
([[ffn-probe-is-off-manifold]]). It needs the same multi-dataset test before it means anything.

**CAVEATS.** Only 2 of 86 Adamson perturbations are TFs in our prep, so the FFN/circuit readouts could
NOT be evaluated — `model emb cosine` is the weakest possible model readout (context-free gene
embeddings). 42 perturbations ARE covered by `cd34_reps314M.npz`, so a contextual/FFN readout is
runnable and UNTESTED. Adamson is narrow (86 UPR perturbations), which is exactly why its permuted
baseline is so high.

**NET: the ceiling framing was correct and useful — it moved a baseline from 1.2 to 5.2 — but it
does not rescue perturbation-SPECIFIC prediction, which stays at gain +0.05 even on the best dataset
available.**

### ADAMSON, FULL MODEL READOUTS (2026-08-10) — attention has real specific signal; the FFN has NONE

Built `adamson_prep.npz` (`runpod_scale/adamson_prep.py`): 2,000 Adamson CONTROL cells tokenized for
our model, **rows = the 74 genes Adamson switched off** (not DoRothEA TFs — only 2 of Adamson's
perturbed genes were in that list, which is why the earlier Adamson run could only use the gene
embedding lookup table). Then ran `ffn_gpu.py`, `ours_attn.py` and `circuit_paths.py` unchanged.
Evaluated with `adamson_model_eval.py`. Layers for FFN/attention chosen on HALF the perturbations and
scored on the other half. **Measured ceiling: split-half r on |Delta| = 0.931 -> a perfect model
reaches ~0.965.**

Paired bootstrap over all 74 perturbations, 20 permutation draws:

| method | raw corr | permuted | **specific gain** | 95% CI | |
|---|---|---|---|---|---|
| co-expression | 0.269 | 0.214 | **+0.0552** | [+0.0188,+0.0931] | **SIG** |
| **attention (L12)** | 0.301 | 0.278 | **+0.0230** | [+0.0028,+0.0421] | **SIG** |
| circuit | 0.220 | 0.209 | +0.0109 | [-0.0074,+0.0278] | n.s. |
| **FFN (L23)** | **0.375** | 0.375 | **-0.0006** | [-0.0210,+0.0173] | **ZERO** |
| random | 0.015 | 0.016 | -0.0010 | [-0.0038,+0.0019] | zero |

**1. THE FFN HAS THE HIGHEST RAW SCORE AND EXACTLY ZERO SPECIFIC SIGNAL.** Real 0.375, permuted
0.375. Give it the WRONG gene's ranking and it scores the same. It is a pure "which genes always
change" detector. **Raw correlation alone would have ranked it first (38% of ceiling) — the
permutation control is the whole result.**

**2. ATTENTION IS THE ONLY MODEL READOUT WITH REAL PERTURBATION-SPECIFIC SIGNAL** (+0.0230, CI clear
of 0). **This is the first time any FFN/attention readout of our model has shown significant
specificity on a well-powered test.** It is ~40% of co-expression's (+0.0552).

**3. THIS MATCHES THE ARCHITECTURE ARGUMENT.** `BilinearFFN` is position-wise; attention is the ONLY
operation that moves information between genes ([[ffn-probe-is-off-manifold]]). The structural claim
predicted the signal would live in attention and not in the FFN cross-term. On the one dataset where
this is measurable, that is exactly what is observed — arrived at independently.

**4. CO-EXPRESSION STILL WINS** on specific signal (+0.0552 vs +0.0230), though the model beats it on
raw correlation.

**CAVEATS.** One dataset, 74 perturbations, nearly all unfolded-protein-response — narrow. Attention's
CI lower bound is +0.0028, close to zero. **The circuit TF-specificity result had this exact shape in
August and failed replication across five prep x cell-line combinations. Replicate on dixit_7_days
and shifrut (ceilings 0.50 and 0.45) before treating the attention result as established.**

### CORRECTION (2026-08-10) — "the model never computes the FFN cross-term" was TOO STRONG

The registered claim was that the bilinear cross-term is a computation the architecture makes
impossible. That is overstated. The correct version:

`ffn(x) = W2(W1a x (*) W1b x)` acts on ONE position's vector. Expand it on a superposition:
`ffn(x_g + x_h) = [g alone] + W2(W1a x_g (*) W1b x_h) + W2(W1a x_h (*) W1b x_g) + [h alone]`.
**The cross terms ARE part of the model's arithmetic** whenever a position's vector actually carries a
mixture of two genes' information — and attention does put gene g's information into position h, so
such mixtures do occur. The probe is not measuring an impossible quantity.

**What is actually wrong with it is narrower.** Attention does not write `x_g` into position h; it
writes `a_{h<-g} * W_O W_V x_g` — scaled by the attention weight and rotated by the OV matrix. The
probe substitutes the raw `x_g`, at full strength, for every gene pair. So it evaluates the cross-term
on a superposition **that never actually occurs**, rather than on one the model cannot represent.

**The empirical results are unchanged, and they are what matter:** correlation with in-silico
knockdown +0.015 / -0.021, and gene-specific gain on Adamson -0.0006 (exactly zero). Whatever the
cross-term measures, it does not track the model's behaviour or the biology. But the MECHANISM should
be stated as "wrong superposition", not "impossible computation".

### 🛑 CORRECTION (2026-08-10) — ON THE PRACTICAL METRIC, NOTHING BEATS RANDOM

The Adamson table was reported with fold-enrichment gains (co-expression +0.32, circuit +0.15,
attention +0.11, FFN +0.03) and no intervals. Bootstrapped, 74 perturbations, 20 permutation draws:

| method | fold gain | 95% CI | |
|---|---|---|---|
| co-expression | +0.162 | [-0.220,+0.565] | n.s. |
| circuit | +0.123 | [-0.086,+0.336] | n.s. |
| attention L12 | +0.077 | [-0.081,+0.246] | n.s. |
| FFN L23 | -0.013 | [-0.191,+0.137] | n.s. |
| random | -0.026 | [-0.097,+0.045] | n.s. |

**PAIRED vs co-expression: every difference n.s., INCLUDING co-expression vs random**
(+0.188 [-0.215,+0.594]).

**ON THE PRACTICAL TASK — "give me 100 candidate genes" — NO METHOD IS PROVABLY BETTER THAN RANDOM**
once the "genes that respond to anything" component is removed.

**THE TWO METRICS DIFFER IN POWER, NOT IN TRUTH.** Correlation uses all 3,397 genes per perturbation;
fold@100 uses 100. On correlation, co-expression (+0.0552 [+0.0188,+0.0931]) and attention
(+0.0230 [+0.0028,+0.0421]) ARE significant. Both metrics ran on the identical 74 perturbations.
So: **real gene-specific signal exists and is measurable with a sensitive metric, but it does not
survive conversion into a usable top-100 shortlist.**

**METHOD LESSON, AGAIN: never report a gain column without intervals.** The fold ordering
(0.32 > 0.15 > 0.11 > 0.03) looked meaningful and is entirely inside the noise. This is the same
error as the sparse-AUROC ceiling and the single-prep circuit result.

### DEPTH IS NOT THE BOTTLENECK (2026-08-10) — 10 Adamson cells beat 200 Replogle cells by 40x

Subsampled Adamson's cells per perturbation and re-measured reliability the same way:

| cells/pert | raw split-half r | perturbation-specific r |
|---|---|---|
| 10 | 0.4317 | **0.2156** |
| 25 | 0.6579 | 0.3879 |
| 50 | 0.7882 | 0.5229 |
| 100 | 0.8807 | 0.6730 |
| 200 | 0.9347 | 0.7705 |

Replogle K562 runs ~100-200 cells/perturbation and gets guide-split 0.0099 / residual 0.005.
**Adamson at TEN cells/perturbation (0.216) is ~40x more reliable than Replogle at 100-200 (0.005).**

**SEQUENCING DEPTH DOES NOT EXPLAIN THE GAP AND CANNOT CLOSE IT.** The difference is WHAT WAS
PERTURBED, not how deeply it was measured. Adamson knocked out genes with large transcriptional
consequences; Replogle knocked out ~10,000 genes genome-wide, and most produce little measurable
change. (Consistent with the earlier finding that restricting Replogle to its strongest-effect
perturbations did NOT help: 0.005 -> 0.008. The weak ones are not a removable subset — the screen is
mostly weak.)

**DESIGN RULE THIS GIVES:** with perturbations that actually do something, **25-50 cells each buys
perturbation-specific reliability of 0.39-0.52** — enough to support a real result. Breadth at low
per-perturbation depth buys nothing if the perturbations are weak. **Choose strong perturbations over
genome-wide coverage.**

### MODULE-LEVEL RESOLUTION (2026-08-10) — real gain, but it does not rescue a bad dataset

`runpod_scale/module_reliability.py`. Modules = k-means on gene co-expression in **Adamson CONTROL
cells** (K562), so the definition never touches the perturbation data being scored, and the same
modules apply to Replogle K562 (also K562). **Random bins of matched sizes** scored alongside — the
control that separates "averaging shrinks noise" from "modules concentrate signal".

| dataset | modules | gene-level | module-level | random bins | **module excess** |
|---|---|---|---|---|---|
| Adamson | 25 | 0.820 | **0.943** | 0.820 | **+0.122** |
| Adamson | 100 | 0.825 | **0.948** | 0.788 | **+0.160** |
| Adamson | 400 | 0.822 | 0.925 | 0.787 | +0.138 |
| Replogle K562 | 25 | 0.0091 | **0.0422** | 0.0037 | **+0.038** |
| Replogle K562 | 100 | 0.0091 | 0.0360 | 0.0146 | +0.021 |
| Replogle K562 | 400 | 0.0091 | 0.0236 | 0.0064 | +0.017 |

**1. AVERAGING ALONE DOES NOTHING.** Random bins on Adamson: 0.820 vs gene-level 0.820, unchanged. On
Replogle they are WORSE than single genes (0.004 vs 0.009). **The earlier arbitrary-bin test that
"barely helped" was measuring exactly this null.**

**2. REAL CO-EXPRESSION MODULES DO CONCENTRATE SIGNAL** — excess over matched random bins +0.12/+0.16
(Adamson), +0.017/+0.038 (Replogle). Coarsest (25 modules) is best on Replogle; 100 on Adamson.

**3. CEILINGS: Replogle 0.095 -> 0.205; Adamson 0.91 -> 0.97.** Module resolution roughly DOUBLES what
is achievable on Replogle — a real gain, and the first thing to improve that dataset at all.

**4. BUT IT DOES NOT RESCUE REPLOGLE.** 0.205 is still too low to support a strong result. Replogle's
problem is not resolution; combined with the depth finding (10 Adamson cells beat 200 Replogle cells),
**its perturbations mostly do not do much, and no post-hoc processing fixes that.**

**RECOMMENDATION: evaluate at module level (~25-100 co-expression modules) as well as gene level, and
always report the module-level ceiling.** It is a strictly better target and nobody uses it.

---

## 🟢 NORMAN COMBINATORIAL PERTURBATIONS (2026-08-10) — a REPRODUCIBLE, WELL-POSED TARGET

`/Users/ihorkendiukhov/biodyn-work/single_cell_mechinterp/data/perturb/norman/
NormanWeissman2019_filtered.h5ad` (scPerturb; 111,445 cells, 33,694 genes; `obs.perturbation`, doubles
written `A_B`, control `control`; `guide_id` present).

**Reliability (same metric as the survey):** 105 singles with >=80 cells; cell-split **0.763**,
guide-split **0.808**, perturbation-specific **0.732** -> ceiling **0.87-0.90**. Guide-split EXCEEDS
cell-split — different guides against the same gene agree strongly, the exact opposite of Replogle
(0.0099). **Norman is better than Adamson for our purposes: comparable reliability, MORE single
perturbations (105 vs 86), broader biology, and it has doubles.**

**THE INTERACTION MEASUREMENT — 115 doubles whose BOTH singles were also measured:**

| quantity | value |
|---|---|
| additivity: corr(measured AB, A+B) | 0.8735 |
| size of the non-additive part, \|\|AB-(A+B)\|\| / \|\|AB\|\| | **0.600** |
| double's own response, split-half | 0.8518 |
| **NON-ADDITIVE (interaction) part, split-half** | **0.6132** |
| **ceiling for predicting interactions** | **0.783** |

**1. GENE-GENE INTERACTION IS DIRECTLY MEASURABLE AND REPRODUCIBLE.** Doubles are largely additive
(0.87), but the leftover is 60% of the response magnitude and it **reproduces at 0.61**. This is the
first target in this project with both a high ceiling AND a direct link to network structure.

**2. WHY THIS IS DIFFERENT FROM EVERYTHING ELSE HERE.** Single-gene screens measure the TOTAL effect
of removing one gene, which mixes direct and indirect paths and (on Replogle) is 99% noise. A double
perturbation measures whether two specific genes interact — which is what a regulatory edge IS —
without inferring it from correlation. **It is the right experiment, and we had never used it.**

**3. IT IS A WELL-POSED PREDICTION TASK NOBODY EVALUATES.** Given genes A and B, predict their
interaction term. Ceiling 0.783, 115 pairs, measured. Contrast Replogle single-gene at 0.07.

**NEXT (untested): can ANY method predict the interaction term?** co-expression, our model's
attention/FFN/circuit, and a random baseline — same permutation control, scored against the 0.783
ceiling. That is the fair test of "does a model know about gene-gene regulation", and it is now
runnable.

### 🔴 NORMAN INTERACTION PREDICTION (2026-08-10) — THE CLEANEST NEGATIVE IN THE PROJECT

`runpod_scale/norman_interaction.py`. Target: for a double perturbation A_B, the interaction
I = dAB - (dA + dB), scored as ||I|| across 94 pairs where BOTH singles were measured and both genes
sit in the model's row/column space. Layer chosen by 2-FOLD CROSS-VALIDATION so all 94 pairs are
evaluated. **Ceiling: interaction strength reproduces between cell halves at r = 0.9664 -> a perfect
method reaches 0.983.**

| method | corr(\|\|I\|\|) | 95% CI | **partial** (holding \|\|dA\|\|, \|\|dB\|\| fixed) | profile |
|---|---|---|---|---|
| FFN (L11/L2) | +0.170 | [-0.046,+0.401] | **-0.042** | 0.049 |
| attention (L7/L12) | +0.095 | [-0.083,+0.385] | +0.018 | 0.056 |
| co-expression | -0.025 | [-0.196,+0.165] | -0.141 | 0.111 |
| random | -0.028 | [-0.203,+0.197] | -0.000 | 0.012 |
| circuit | -0.032 | [-0.074,-0.013] | -0.123 | 0.072 |

**1. NOTHING PREDICTS WHICH GENE PAIRS INTERACT.** Every interval crosses zero. The FFN's +0.170
collapses to **-0.042** once single-perturbation strength is held fixed — it was detecting "these are
big perturbations", not an interaction.

**2. THIS IS THE MOST INFORMATIVE NEGATIVE IN THE FILE, BECAUSE THE DATA IS NOT THE PROBLEM.**
Everywhere else the excuse was measurement noise: Replogle's ceiling is 0.07, so failure there means
nothing. Here the target reproduces at 0.97 and the ceiling is 0.98. **Methods fail against an almost
perfectly measured target.** That removes "the data is too noisy" as an explanation for THIS task.

**3. IT WAS THE BEST-POSED TEST WE COULD CONSTRUCT.** A double perturbation measures directly whether
two specific genes interact — what a regulatory edge means — with no inference from correlation, no
curated database, and no confound from indirect paths. 94 pairs, 2-fold CV, partial correlations,
random control. Everything scores zero.

**CONSEQUENCE FOR THE PROGRAMME.** Combining this with the reliability survey gives a complete split:
* **single-gene response on Replogle** — unmeasurable (ceiling 0.07); failure is uninterpretable
* **single-gene response on Adamson/Norman** — measurable (ceiling 0.87-0.97), and methods capture
  the shared "which genes respond" component but almost no gene-specific component
* **gene-gene interaction on Norman** — near-perfectly measurable (ceiling 0.98), and **methods
  capture NOTHING**

**The last row is the one that closes the question.** Where the measurement is excellent and the
target is exactly a regulatory edge, no method — co-expression, foundation-model FFN, attention, or
circuit paths — does better than chance.

### 🟢 SOMETHING CAN BE TRAINED ON NORMAN (2026-08-10) — and what it learns is SATURATION, not regulation

`runpod_scale/norman_learn_interaction.py`. Framing matters: "predict the response from gene identity"
has 105 examples and is hopeless. Posing the interaction PER GENE gives
115 pairs x 4,000 genes = **460,000 training examples**, with whole PAIRS held out (5-fold, pair-level)
so no gene of an evaluation pair is ever seen in training.
**Ceiling: I-profile split-half 0.6132 -> full-data reliability 0.7602 -> perfect model 0.872.**

| model | corr(pred I, true I) | 95% CI | variance of I explained |
|---|---|---|---|
| additive (I = 0) | 0.000 | — | 0% |
| **sum-only** (linear in dA+dB) | **+0.3742** | [+0.3038,+0.4456] | **19.5%** |
| saturation (+product, min, max, sign) | +0.3788 | [+0.3111,+0.4433] | 19.8% |
| saturation + per-gene offset | +0.3881 | [+0.3219,+0.4519] | 20.4% |

**1. A TRAINED MODEL WORKS — the first in this project to clearly beat its baseline with a tight CI.**
+0.374 vs an additive baseline of exactly 0, reaching **43% of the ceiling** on held-out pairs.

**2. BUT ONE FEATURE DOES ALL THE WORK.** `sum-only` — a single number, how large dA+dB is — gets
0.3742. Products, minima, maxima and sign agreement add **+0.005**; per-gene offsets add +0.009.
**The interaction term is mostly SHRINKAGE: when the two singles together predict a large change, the
real change is smaller.** A ceiling/floor effect. It needs no regulatory network and does not care
which genes were perturbed.

**3. THIS EXPLAINS THE PRECEDING NEGATIVE RATHER THAN CONTRADICTING IT.** No method predicted
PAIR-SPECIFIC interaction because most of the interaction is not pair-specific — it is a generic
nonlinearity. **Any future work must report the sum-only baseline; a method that beats "additive"
has shown nothing.**

**4. REAL HEADROOM REMAINS: 0.379 against a ceiling of 0.872.** More than half of the RELIABLE
interaction signal is unexplained by saturation, and nothing tested touches it. **That residual is
the best-defined open target in this project: reproducible, not explained by a trivial baseline, and
currently unpredicted.**

---
---

# ★ CONSOLIDATED HEADLINE (2026-08-09) — RUNNABLE METHODS ONLY

**Read this section first. It supersedes the framing of Addenda 1-12, which are kept for provenance.**

**INCLUSION RULE: a method appears here only if it can be computed on a system where the network is
UNKNOWN.** Everything derived from the ground truth's own edge counts — target in-degree, TF
out-degree, the configuration model — is EXCLUDED. Those are the answer key, not methods: computing
them requires the network being predicted. (For the record, on the union they score P@20 0.618 and
AUROC 0.851, and estimating them from expression instead collapses that to 0.089. That is a fact
about the BENCHMARK, not a competitor.)

**METRICS, and why these three.** AUROC here is the RAW / co-expression-matched form, no degree
control — see the caveat section for why the degree-controlled variant is excluded from the headline.
* **AUROC** — whole-ranking separation of true targets from non-targets, per TF.
* **P@20** — of a TF's top 20 predicted targets, how many are real. What a user actually experiences.
* **hit@10** — for a gene, is a true regulator in the top 10 of 654 TFs. The reverse query.

### A. Single-tissue, full model sweep (aging, 126 held-out TFs, split-half layer selection)

| method | AUROC raw | P@20 | hit@10 |
|---|---|---|---|
| **ours1.13B FFN combined** | 0.628 | **0.231** | 0.290 |
| ours1.13B [attn+FFN] cross-probe | **0.633** | 0.222 | 0.309 |
| **ours314M FFN combined** | 0.615 | 0.190 | 0.293 |
| **ours1.13B attn combined** | 0.547 | 0.149 | **0.434** |
| scGPT cosine | 0.528 | 0.125 | 0.177 |
| ours314M attn combined | 0.529 | 0.117 | 0.389 |
| MaxToki-217M attn combined | 0.534 | 0.066 | 0.410 |
| co-expression | 0.534 | 0.067 | 0.184 |
| random | 0.501 | 0.052 | 0.166 |

### B. Multi-tissue replication — frozen transfer, 5 HELD-OUT tissues, random effects

Layer choice and combiner weights fitted on lung ONLY, applied unchanged elsewhere.

| method | union GT P@20 | lift | **A+B+C GT P@20** | lift |
|---|---|---|---|---|
| ours1.13B FFN | **0.1780 [0.1450,0.2120]** | 3.4x | 0.0470 [0.0360,0.0580] | ~5.0x |
| ours314M FFN | 0.1583 [0.1311,0.1854] | 2.98x | 0.0494 [0.0347,0.0641] | 5.38x |
| **scGPT cosine** | 0.1128 [0.1049,0.1208] | 2.13x | **0.0630 [0.0564,0.0696]** | **6.89x** |
| scGPT attn | 0.1003 [0.0831,0.1175] | 1.89x | 0.0355 [0.0246,0.0463] | 3.87x |
| co-expression | 0.067 | 1.12x | 0.0200 [0.0162,0.0238] | 2.20x |
| random | 0.052 | 0.86x | 0.0090 [0.0078,0.0101] | 0.98x |

### THE RESULT

**1. FOUNDATION MODELS RECOVER CURATED REGULATORY EDGES WELL ABOVE EVERY RUNNABLE ALTERNATIVE.**
On the union: ours 0.158-0.178 vs co-expression 0.067 vs random 0.052. On the higher-confidence
A+B+C target: ours 0.047-0.049 vs co-expression **0.020** vs random 0.009 — **non-overlapping**, a
2.5x margin over co-expression. Replicated across 5 held-out tissues with FROZEN parameters. **This
is the solid, positive result.**

**2. LIFT RISES ON THE CLEANER TARGET FOR EVERY METHOD** (scGPT 2.13x -> 6.89x, ours 2.98x -> 5.38x).
Absolute P@20 falls because there are far fewer true edges; relative to chance everyone does better.
**A+B+C should be the default ground truth.**

**3. FORWARD AND REVERSE WANT DIFFERENT CONFIGURATIONS.** FFN wins forward, attention wins reverse
(ours1.13B FFN 0.231 forward / 0.290 reverse; ours1.13B attn 0.149 / **0.434**). Ship two methods,
never one score.

### THE CAVEATS — all four are load-bearing

**C1. MUCH OF THIS IS GENE POPULARITY, NOT TF-SPECIFIC REGULATION.** Pair each true target with a
non-target of EXACTLY equal in-degree and every method falls to ~0.50-0.52 (ours 0.521, scGPT 0.532,
co-expression 0.518). So the models are largely estimating *which genes are commonly regulated*, not
*which genes THIS TF regulates*.
**BUT that diagnostic is DATABASE-INTERNAL** — it uses DoRothEA both for labels and for the degree
used to match negatives — so it describes a counterfactual ("if you already knew popularity...") that
CANNOT OCCUR in deployment. It says what the model LEARNED, not what it DELIVERS. It is also the most
statistically contested number here: three independent reviewers argued matching on gold degree is
**collider adjustment** (degree is a function of the labels), which can destroy real signal rather
than isolate it. **Treat C1 as a caveat on interpretation, NOT as a verdict on utility.**

**C2. OUR LEAD OVER scGPT DOES NOT SURVIVE THE CLEANER TARGET.** On the union we lead
(0.158-0.178 vs 0.113). On A+B+C scGPT leads (0.063 vs 0.047-0.049), and the reverse task goes to
scGPT too (0.250 vs ~0.21). CIs OVERLAP, so this is "our lead is gone", not "scGPT decisively wins".
The advantage lived in DoRothEA level D — 88% of the union's edges, enriched only 1.04x for real
perturbation. **"Scaling helps" dies with it: 1.13B vs 314M is 0.047 vs 0.049 on A+B+C.**

**C3. NONE OF IT TRANSFERS TO MEASURED PERTURBATION.** On Replogle CRISPRi, plain co-expression and
scGPT attention beat our models in BOTH cell lines, and combining sources never helps (three
independent attempts). **The method that is WORST at annotation recovery (co-expression, 0.020) is
BEST at predicting real knockouts.** The two benchmarks rank methods in opposite orders.

**C4. ABSOLUTE PERFORMANCE IS LOW.** P@20 0.049 on A+B+C = about 1 real edge per 20 predictions.
Useful for prioritising candidates; not a network anyone should draw.

### ONE-LINE SUMMARY
**Our models are the best runnable way to recover curated regulatory edges — several-fold above
chance and 2.5x above co-expression, replicated across tissues — but much of that skill is gene
popularity rather than TF-specific regulation, it is matched or beaten by scGPT on the
high-confidence subset, and it does not transfer to predicting real perturbations.**

---

## 🛑 RANK-1 NUISANCE (2026-08-10) — THE DIRECTION NULL WAS VACUOUS; FORWARD SIGNAL IS MOSTLY a(h)b(g)

`runpod_scale/rank1_nuisance.py`, `runs/grn_benchmark/rank1_k562.json`. K562, 7,623 genes both
perturbed and measured, 29,051,252 ordered pairs. Fit `|dE(h|KD g)| ~= a(h)*b(g)` by alternating
least squares in LOG space (correct geometry for a product; not the earlier double-z-score).

**1. THE DIRECTION LABEL IS 62% A RANK-1 NUISANCE.**
`c(x) = a(x)/b(x)` predicts it at **0.6190 [0.6188,0.6192]**; `a(x)` alone only 0.5178, so it is
specifically the RATIO. Algebraically: the label `|dE(B|KD A)| > |dE(A|KD B)|` is `a(B)b(A) >
a(A)b(B)`, i.e. `c(B) > c(A)` — ONE NUMBER PER GENE, zero causal content.

**CONSEQUENCE — the registered 0.4968 "cascades do not flow downhill" null was VACUOUS.** A symmetric
predictor is pinned at 0.5000 BY CONSTRUCTION, and the label is 62% predictable from a nuisance. That
experiment could not have come out any other way and never tested identifiability.
**THE CORRECT BASELINE FOR ANY DIRECTION CLAIM IS 0.619, NOT 0.500.** Our 0.4968 is not "at chance" —
it is FAR BELOW the trivial baseline. Any future direction result (eQTL arrows, ChIP asymmetry,
the bilinear-FFN hierarchy) must clear 0.619 or it is c(x) leaking.

**2. FORWARD ENRICHMENT IS MOSTLY THE NUISANCE TOO** (K562, K=20, top decile of RAW vs of RESIDUAL):

| method | RAW | **RESIDUAL** |
|---|---|---|
| DoRothEA A (matched) | 1.33 | 1.15 [0.93,1.39] |
| co-expression | 1.25 | 1.07 [1.01,1.13] |
| **scGPT attn** | 1.22 | **1.11 [1.05,1.17]** |
| ours314M FFN | 1.08 | **1.01 [0.94,1.07]** |
| random | 0.96 | 0.98 |

**Our model goes to 1.01 — nothing.** Co-expression barely survives (1.07, lower bound 1.01).
DoRothEA A's CI now includes 1.0. **AND THE ORDERING FLIPS: on the residual, scGPT attention (1.11)
BEATS co-expression (1.07).** So "co-expression is the best perturbation predictor" was substantially
a statement about it being the best RESPONSIVENESS estimator.

**3. NOTE the rank-1 model absorbs only 10.4% of log-variance** — the matrix is nowhere near rank-1.
But that 10.4% is where nearly all of every method's apparent performance lived.

**RESTATEMENTS REQUIRED:**
* "direction is unidentifiable, proven by our null" -> the null was vacuous; baseline is 0.619.
* "co-expression is the best perturbation predictor" -> mostly a responsiveness prior; on the
  residual it is 1.07 and SECOND to scGPT attention.
* "everything is redundant because they estimate the same signal" -> the same NUISANCE. Less deep,
  more actionable: **the residual is where any real signal must be, and almost nothing has been
  measured there.**

**METHOD RULE: for any pairwise-asymmetry label, first check whether it is determined by a per-gene
scalar.** This is the degree confound on the ROW axis. Same family as the column-degree retraction.

### Addendum 13 (2026-08-09) — PUBLIC ChIP VALIDATION OF NOVEL EDGES. NEGATIVE. Do not go to the bench.

`runpod_scale/chip_validate.py`, `runs/grn_benchmark/chip_validate_cd34.json`. The free version of the
wet-lab experiment, run as its GATE. Binding is the assay ALIGNED with what the model learned
(DoRothEA is binding-derived; the model provably does NOT predict knockdown response). Independent
evidence: **ChIP-Atlas hg38 target-gene compendium**, `https://chip-atlas.dbcls.jp/data/hg38/target/
<TF>.10.tsv` (col 1 = averaged MACS2 score).

Design: for each TF take the model's top-100 predictions NOT in DoRothEA (its "novel" calls); pair
each with a control gene that is not annotated, not predicted, of **EXACTLY equal DoRothEA in-degree**,
and nearest on co-expression and abundance. The only difference between arms is the model's opinion.

**POOLED, 17 TFs, 1,661 matched pairs (cd34 prep):**
* model's novel predictions bound: **53.2%**
* matched controls bound: **60.7%**
* **PAIRED difference -7.5% [-10.6%,-4.6%] — CI EXCLUDES ZERO ON THE NEGATIVE SIDE. Ratio 0.88x.**
* **12 of 17 TFs below 1.0.** Only TAL1 (1.87) is clearly above; GATA2/MAX/SPI1 ~1.0.

**THE MODEL'S NOVEL EDGES CARRY NO BINDING EVIDENCE BEYOND POPULARITY — if anything slightly less.**
Exactly what AUROC-3D ~0.52 predicted: match popularity, co-expression and abundance, and the model's
remaining opinion is empty. **A wet-lab study would have cost thousands and returned this same answer
more slowly. The gate is closed.**

**⚠️ CODE BUG (cosmetic, fixed in interpretation): the significance flag tests only `lo > 0`, so it
printed "n.s." for a result that is significantly NEGATIVE. Always check both tails.**

**TWO CAVEATS BEFORE CALLING THIS DEFINITIVE:**
1. **Background binding is very high (53-61%)** — ChIP-Atlas pools many experiments and the cutoff
   used (score >= 50) is permissive. Low discrimination headroom; a stricter threshold is a fairer test.
2. **Cell-type mismatch** — ChIP-Atlas pools all cell types; the model was run on CD34+. Matched-
   cell-type ChIP would be sharper.
Neither is likely to convert -7.5% into a positive, but both are cheap and should be run before this
is written up as definitive rather than as a strong indication.

### CEILING CORRECTED (2026-08-10) — 0.872 was inflated by shared error in the SINGLE estimates

`I = dAB - dA - dB` expands to `mean(AB) - mean(A) - mean(B) + mean(ctrl)`. The original ceiling split
only the DOUBLE's cells, so both halves subtracted the SAME dA, dB and control mean. Any error in
those is identical in both halves, looks perfectly reproducible, and inflates the ceiling. Redone with
every group split independently:

| ceiling estimate | split-half | full-data (Spearman-Brown) | **ceiling** |
|---|---|---|---|
| singles + control SHARED (as first reported) | 0.6117 | 0.7591 | 0.871 |
| **singles + control INDEPENDENT (honest)** | **0.3835** | **0.5544** | **0.745** |

**~37% of the apparent interaction reliability was shared measurement error in the singles.**
The signal is still clearly real (independent split-half 0.384), but smaller than reported.

**THIS MAKES THE MODEL LOOK BETTER, NOT WORSE.** Best model (gene-baseline features + gradient
boosting, 5-fold CV over pairs) reaches **0.4035**:
* vs the inflated ceiling 0.872 -> 46.3%
* **vs the honest ceiling 0.745 -> 54.2%**

**Improvement ladder** (all 5-fold CV over pairs, corr with measured I): sum-only **0.3748** ->
piecewise-linear in the sum 0.3811 -> + per-gene baseline expression 0.3894 -> **+ gradient boosting
0.4035**. Fitted sum coefficient **-0.2237**: the real double is ~22% smaller than the sum of singles,
confirming shrinkage as the mechanism.

**REMAINING HEADROOM: 0.404 of 0.745 — about 46% of the reliable interaction signal is still
unexplained**, and it is not shrinkage. That is the open target, now sized correctly.

**METHOD RULE: when a quantity is a DIFFERENCE of group means, every group must be split independently
to measure its reliability.** Sharing any term makes its error look like signal.

### 🟢 DEEPER MODELS ON NORMAN (2026-08-10) — 50% -> 67% of ceiling, and the gain is NOT biology

`runpod_scale/norman_mlp.py`. MLP (3 hidden layers, GELU, AdamW, early stopping on held-out TRAINING
pairs), 5-fold CV over PAIRS, honest ceiling 0.745.

| model | corr | 95% CI | var expl | % of ceiling |
|---|---|---|---|---|
| ridge, sum-only | 0.3748 | — | 0.186 | 50% |
| gradient boosting | 0.4035 | — | 0.224 | 54% |
| MLP: dA, dB, baseline | 0.3932 | [0.336,0.450] | 0.202 | 53% |
| + pair context (\|\|dA\|\|,\|\|dB\|\|,\|\|dA+dB\|\|) | 0.3833 | [0.319,0.450] | 0.222 | 51% |
| **+ gene embedding (16-d per MEASURED gene)** | **0.4968** | **[0.450,0.543]** | 0.240 | **67%** |
| + perturbed-gene embedding (16-d per KO'd gene) | 0.4708 | [0.419,0.520] | 0.258 | 63% |

**1. DEPTH ALONE BUYS NOTHING.** The plain MLP (0.393) ties gradient boosting (0.404). The function of
(dA, dB) is simple and both already fit it.

**2. THE WIN IS A PER-GENE EMBEDDING: 0.393 -> 0.4968**, a jump well outside the intervals.
**Different genes saturate differently**, and a single global shrinkage curve discarded that. This is
the largest single improvement found on this task.

**3. THE ROUTE TO BIOLOGY MADE IT WORSE.** A learned vector per KNOCKED-OUT gene — the only way
pair-specific regulation can enter the model — drops it to 0.4708. With 105 perturbed genes and 115
pairs it overfits rather than learning structure. **Third independent sign that pair-specific
interaction is not predictable here**: it is not merely that no method captures it, it is that giving
a model the capacity to capture it HURTS.

**4. PAIR CONTEXT DOES NOT HELP** (0.3833) — global response size adds nothing over the per-gene sum.

**NET: 50% -> 67% of the honest ceiling, entirely from knowing WHICH GENE IS BEING MEASURED, not from
knowing which genes were perturbed. The remaining 33% is still unexplained.**
UNTESTED: gene-disjoint splits (genes recur across pairs here, which is realistic but easier);
larger/regularised perturbed-gene embeddings; initialising the gene embedding from the foundation
model instead of learning it from scratch — the one place an SCFM could still contribute.

### 🔴 TRANSFORMERS AND FOUNDATION EMBEDDINGS BOTH FAIL ON NORMAN (2026-08-10)

`runpod_scale/norman_transformer.py`, `norman_mlp.py --gene-emb`. 5-fold CV over PAIRS, ceiling 0.745.
Transformer treats a random subset of 256 genes per pair as a sequence (whole profiles would give only
115 training sequences); subsets act as augmentation while still letting genes attend to each other.

| model | corr | 95% CI | % of ceiling |
|---|---|---|---|
| ridge, sum-only | 0.3748 | — | 50% |
| gradient boosting | 0.4035 | — | 54% |
| MLP: dA,dB,baseline | 0.3932 | [0.336,0.450] | 53% |
| **MLP + LEARNED gene embedding** | **0.4968** | **[0.450,0.543]** | **67%** |
| MLP + FOUNDATION gene emb (fine-tuned) | 0.4714 | [0.421,0.520] | 63% |
| MLP + FOUNDATION gene emb (FROZEN) | 0.4031 | [0.344,0.459] | 54% |
| transformer d64 L2 (learned) | 0.3813 | [0.340,0.421] | 51% |
| transformer d64 L2 (foundation) | 0.3744 | [0.308,0.437] | 50% |
| transformer d64 L2 (foundation-frozen) | 0.3792 | [0.317,0.441] | 51% |
| **transformer d128 L4 (learned)** | **0.3261** | [0.285,0.366] | **44%** |

**1. TRANSFORMERS ARE WORSE THAN THE MLP, AND BIGGER IS WORSE.** d64L2 0.3813 -> d128L4 **0.3261**,
both far below MLP+gene-embedding 0.4968. Letting genes attend to each other adds nothing, and the
extra capacity overfits 115 pairs. (d256L6 still training; the trend is monotone downward.)

**2. FOUNDATION-MODEL GENE EMBEDDINGS DO NOT HELP — the last place an SCFM could have contributed.**
FROZEN foundation vectors (0.4031) are barely above using NO gene embedding at all (0.3932), and
fine-tuned ones (0.4714) do not beat 16 numbers learned from scratch on 115 pairs (0.4968; CIs
overlap). 3,792 of 4,000 genes were found in the model vocabulary, so this is not a coverage problem.
**The model's gene representations carry essentially nothing about how a gene saturates.**

**3. THE BEST MODEL REMAINS A SMALL MLP WITH A LEARNED PER-GENE VECTOR (0.4968, 67% of ceiling).**
Complexity does not help because the task is close to a per-gene saturation curve: a simple function
of (dA + dB) whose shape differs by gene. Nothing in the data supports more.

**CONSEQUENCE: model capacity is not the bottleneck on this task, and neither is the foundation
model.** 33% of the reliable interaction signal is still unexplained, and four architectures plus
pretrained representations have failed to reach it.

### MLP SCALING SWEEP (2026-08-10) — the task saturates at ~70% of ceiling; capacity is not the limit

`runpod_scale/norman_mlp.py --hidden/--depth/--gdim`, "+ gene embedding" variant, 5-fold CV over
pairs, ceiling 0.745.

| hidden | depth | gene-emb dim | corr | 95% CI | % of ceiling |
|---|---|---|---|---|---|
| **256** | **3** | **16** | **0.5276** | [0.4919,0.5609] | **70.8%** |
| 512 | 6 | 64 | 0.5222 | [0.4874,0.5566] | 70.1% |
| 128 | 3 | 64 | 0.5124 | [0.4775,0.5475] | 68.8% |
| 128 | 3 | 16 (original) | 0.5076 | [0.4679,0.5476] | 68.1% |
| 256 | 3 | 64 | 0.5070 | [0.4709,0.5445] | 68.1% |
| 256 | 3 | 128 | 0.4975 | [0.4570,0.5362] | 66.8% |
| 128 | 6 | 16 | 0.4956 | [0.4530,0.5378] | 66.5% |
| 256 | 6 | 16 | 0.4951 | [0.4557,0.5347] | 66.5% |
| 512 | 3 | 16 | 0.3616 | [0.2977,0.4265] | 48.5% |

**1. SCALING BUYS NOTHING.** Best 0.5276 vs original 0.5076 — intervals overlap heavily. Eight of nine
configurations land in 0.50-0.53. (The h512/d3 run at 0.3616 is almost certainly a training failure,
not a real effect: h512/d6 reaches 0.5222.)

**2. PER-KNOB READING.** Width 128->256 gives a small bump; depth 3->6 slightly HURTS; **the gene
embedding is already saturated at 16 dimensions** — 64 and 128 are no better. The component that
mattered needs only 16 numbers per gene.

**3. EVERYTHING TRIED NOW LANDS IN THE SAME PLACE.** Linear 0.375, boosted trees 0.404, MLP at nine
sizes 0.50-0.53, transformer at three sizes 0.33-0.38, foundation embeddings 0.40-0.47. **The task
caps out near 70% of the ceiling regardless of model class or size.**

**CONCLUSION: the remaining 30% is an INFORMATION limit, not a capacity limit.** The two single-gene
response profiles plus gene identity contain about 70% of the reliable interaction signal and no
more. Reaching the rest requires information that is not in the inputs — not a bigger model.

---

## 🛑 (2026-08-10) THE ONE REMAINING "FOUNDATION MODEL HELPS" RESULT IS A REGULARISATION ARTIFACT

**What was claimed.** On the Norman interaction task, a transformer given fixed gene vectors from our
314M model scored much better than one that learned its own gene vectors: 0.3261 -> 0.4223 at
d128 L4, and the gap widened with model size (0.2797 -> 0.4139 at d256 L6). This was the last result
anywhere in this project that could be read as "an SCFM contributed real information".

**Why it was suspicious.** The transformer must learn 4,000 gene vectors x 16 dimensions = 64,000 free
numbers from 115 training pairs. Fixing the embedding removes all of them from the optimiser. The gain
could come entirely from that, with the *contents* of the vectors irrelevant. Two signs pointed that
way before any control was run: the learned-embedding score got WORSE with model size (0.3261 ->
0.2797) while the frozen score stayed flat (0.4223 -> 0.4139), and the gap therefore GREW with the
number of free parameters. That is the signature of overfitting relief, not information.

**The controls.** `runpod_scale/norman_transformer.py`, modes `random-frozen` / `shuffled-frozen` /
`zero-frozen`. All run at d128 L4 — the exact configuration where the gain appeared — inside ONE job so
all modes share one 5-fold split over pairs.

| mode | what each gene gets | corr | 95% CI | % of ceiling |
|---|---|---|---|---|
| shuffled-frozen | real 314M vectors, **wrong genes** | 0.4016 | [0.3436, 0.4557] | 53.9% |
| foundation-frozen | real 314M vectors, correct genes | 0.3957 | [0.3319, 0.4541] | 53.1% |
| random-frozen | fresh Gaussian noise | 0.3942 | [0.3361, 0.4500] | 52.9% |
| learned | 16 numbers trained from the 115 pairs | 0.3323 | [0.2983, 0.3697] | 44.6% |
| zero-frozen | all zeros — no gene identity at all | 0.1897 | [0.1372, 0.2448] | 25.5% |

**Spread across the three informative-vs-not comparisons: 0.0074.** The bootstrap CI half-width on any
one of them is ~0.06, so the spread is about 12% of the noise on a single estimate. Real vectors on the
WRONG genes scored highest of the three.

**VERDICT: the foundation model's gene embeddings carry no usable information for this task.** The
entire +0.10 transformer gain is regularisation. Any fixed matrix does it.

**THE MECHANISM, pinned down by `zero-frozen`.** Two explanations survived the first three rows: the
contents of the fixed vector do not matter, or the model has learned to IGNORE the fixed input
entirely. All-zeros separates them, and it collapses to 0.1897. So the model is emphatically USING the
embedding. What it needs is only a distinct, stable code per gene — a name tag. Reading the ladder:

  * gene identity in any form is worth **+0.21** (0.1897 -> ~0.3957);
  * biological content in that identity is worth **0.000** (0.3942 noise = 0.3957 real = 0.4016 wrong);
  * letting the model choose the code itself COSTS **-0.06** (0.3323 vs ~0.3957) because 64,000 free
    parameters overfit 115 pairs.

A fixed random code plus the 16->128 input layer is a random-hash gene embedding: the network learns
what each hash means through only 2,048 shared weights, which is why it cannot overfit. `learned` in
this same job reproduces the earlier split's 0.3261 at 0.3323, so the effect is not split-specific.

This is consistent with, and now explains, the MLP result: there the model is small enough not to
overfit the embedding, so freezing bought nothing and the foundation vectors were merely neutral
(frozen 0.4031 vs no embedding 0.3932; fine-tuned 0.4714 vs learned 0.4968). Same conclusion, but the
MLP could not distinguish "neutral" from "the architecture cannot use it". The transformer control can,
because it is the case where fixing the embedding demonstrably HELPS — and it helps identically with
noise in it.

**METHOD RULE (add to the reporting rules).** Whenever a pretrained component is frozen and the score
improves, the improvement is NOT evidence about the component until THREE controls of the same shape
have been run: random-frozen (is it the contents?), shuffled-frozen (is it the gene mapping?), and
zero-frozen (is the input used at all?). Freezing changes the optimisation problem, not just the
information available, and without zero-frozen a tie among the first two is ambiguous between "the
contents do not matter" and "the input is dead".

**Note on the seed.** Adding the control vectors consumes random numbers before the fold assignment, so
this job's `foundation-frozen` (0.3957) uses a different split from the original run (0.4223). Only
within-job comparisons are valid. All five rows above are within-job: `zero-frozen` and `learned` were
run in a second job whose pre-fold RNG consumption is identical, so it draws the same split.

**Not tested here:** whether a larger gene-embedding dimension, or vectors from a different SCFM
(scGPT, Geneformer), would behave differently. Given that shuffled beat correct, there is no reason to
expect so, and it was not run.

---

## ✅ Registered POSITIVE — DATABASE SIGN PREDICTS RESPONSE SIGN (2026-08-10). Replicated, nuisance-free.

`runpod_scale/sign_test.py`, `runs/grn_benchmark/sign_{k562,rpe1}.json`. Every previous number in this
campaign used |dE| — magnitude, sign discarded — and magnitude is dominated by the rank-1 nuisance
a(h)b(g). **A rank-1 MAGNITUDE model cannot say whether a gene goes UP or DOWN, so SIGN is immune to
that confound by construction.** Prediction: knocking down an ACTIVATOR decreases its target;
knocking down a REPRESSOR increases it. Balanced accuracy (mean of per-class), chance 0.5.

| predictor | K562 | RPE1 |
|---|---|---|
| **DB sign, \|dE\| top 10%** | **0.5988 [0.5545,0.6450]*** | **0.6671 [0.5622,0.7627]*** |
| — DoRothEA level A only | 0.6294 (n=267) | **0.8629** (n=69) |
| — level D only | 0.5621 (n=497) | 0.5641 (n=91) |
| co-expression sign | 0.5769 n.s. | **0.3082** (BELOW chance) |
| always-down prior | 0.3970 | 0.4587 |
| random | 0.5175 | 0.5438 |

**1. FIRST CLEAN POSITIVE FOR CURATED DATABASES IN THE WHOLE CAMPAIGN**, replicated in two cell lines,
on a target the rank-1 nuisance cannot touch.

**2. CONFIDENCE TIERS ORDER CORRECTLY AND STEEPLY:** level A 0.63/0.86 vs level D ~0.56 in both.

**3. CO-EXPRESSION CANNOT DO THIS.** 0.58 n.s. (K562) and 0.31 — ACTIVELY ANTI-PREDICTIVE — (RPE1).
Inconsistent across lines, i.e. noise. **The method that beat everything on MAGNITUDE has nothing on
SIGN.** Sign is a genuinely separate, non-redundant channel — the first thing found that is not
closed by the three-way combining negative.

**4. OUR MODEL STRUCTURALLY CANNOT COMPETE.** The bilinear FFN probe is a NORM,
`||W2[(W1a x_g)*(W1b x_h)]||`, so it discards sign by construction. Not a failure — an architectural
choice we made. **ACTIONABLE: keep the SIGNED cross-term (e.g. its projection, or the sign of a
learned readout) instead of the norm.** Sign is the one channel with demonstrated nuisance-free
signal and our probe throws it away.

**5. ONLY STRONG RESPONSES.** At "all edges" everything is chance (0.4988); signal appears only in the
top decile of |dE|. Sign is meaningless where the response is noise.

**6. ASYMMETRY (K562 only):** signal is entirely in REPRESSORS (0.702 vs 0.496 activators). Plausible:
"activation" is DoRothEA's DEFAULT label absent inhibition evidence, so those labels are
uninformative, while "inhibition" requires positive evidence. RPE1 shows both classes working
(0.626/0.708), so this may be K562-specific or small-n noise.

**CAVEATS:** small n in the decisive strata (K562 836, RPE1 187 edges; level A 267/69). Only 7.3% of
DoRothEA edges are unambiguously signed (16,766 activating / 3,476 inhibiting / 257,029 unsigned).
**NEXT: SIGNOR (40,940 edges, ALL signed with mechanism) and OmniPath's aggregated sign across 168
resources are now worth testing — check TF->target coverage against Replogle first.**

**BUG FIXED:** `replicate_score.adjacency()` returns `np.abs(coex)` — sign stripped. Any sign analysis
must load `coex` from the prep directly.

### Addendum — SIGNED CROSS-TERM FIX: NEGATIVE (2026-08-10). And the sign positive, refined.

`runpod_scale/signed_probe.py`, `runs/grn_benchmark/signed_probe{,2}_k562.json`. The shipped probe is
`||W2[(W1a x_g)*(W1b x_h)]||` — a NORM, so it discards sign by construction. Replaced it with a signed
readout through the model's own decoder (`dec: Linear(d,d)->GELU->Linear(d,1)`, the thing that turns a
residual-stream vector into a predicted expression value):

    eff(g,h) = dec(x_h + I(g->h)) - dec(x_h),   I(g->h) = W2[(W1a x_g)*(W1b x_h)]

Sign convention fixed in advance (knockdown REMOVES g's contribution -> predicted sign = -sign(eff))
AND calibrated on TRAIN TFs, applied to HELD-OUT TFs, so a global sign error cannot be laundered in.
Balanced accuracy over OBSERVED up/down classes. 133,085 held-out pairs.

**1. THE RAW SIGNED READOUT IS SIGN-DEGENERATE.** It predicts ONE direction for essentially every
pair: L16 up 1.000 / down 0.000; L12 up 0.985 / down 0.015; L6 up 0.886 / down 0.115. The interaction
vector moves the decoder the same way for all pairs; the pair-specific part is a rounding error.
Balanced accuracy 0.4920-0.5006 — chance.

**2. TWO-WAY CENTRING FIXES THE DEGENERACY AND FINDS NOTHING.** Removing row and column main effects
from `eff` balances the predictions (up 0.501 / down 0.505) and gives **0.5027-0.5032**; L12's
[0.5005,0.5059] excludes 0.5 only because n=133,085 makes a +0.003 effect "significant". Not usable.

**VERDICT: the model's signed cross-term carries no usable information about response direction.**
The norm was not hiding a sign signal — there is none to hide. (It DID hide the asymmetric half,
which is a separate matter — see the directed-hierarchy result.)

**3. THE DATABASE SIGN POSITIVE SURVIVES, but must be quoted differently.** The balanced-accuracy
figure depends on which axis is balanced: 0.5988 over DB classes (activation/inhibition) vs 0.5290
over observed classes (up/down). **Use the balancing-free 2x2 instead:**

| | activation -> up | inhibition -> up | odds ratio | p |
|---|---|---|---|---|
| K562 top 10% | 0.504 (n=722) | **0.702** (n=114) | **2.31** | 7.7e-5 |
| RPE1 top 10% | 0.374 (n=163) | **0.708** (n=24) | **4.06** | 3.3e-3 |
| K562 all | 0.501 | 0.498 | 0.99 | 0.89 |
| RPE1 all | 0.417 | 0.500 | 1.40 | 0.015 |

Real and replicated, but **entirely the INHIBITION class** (~70% up in both lines; activation is at or
near base rate), **only in the top decile**, and the decisive class is SMALL (n=114 and n=24).
**Co-expression sign confirmed useless (0.49).**

**NET: sign is a real channel that lives in CURATED ANNOTATION and that neither co-expression nor our
model can access.** The architectural fix does not recover it. If sign is to be pursued, it has to
come from resources that carry it explicitly — SIGNOR (all edges signed with mechanism), OmniPath's
sign aggregated over 168 resources — not from the expression side.

---

## 🟢 (2026-08-16) CURATED CAUSAL DATABASES: MEMBERSHIP DEAD, **SIGN SURVIVES**

**The question.** Can OmniPath and SIGNOR predict measured perturbation responses? `db_perturb.py`
already said no for 12 OmniPath TF-target sets, but that run scored against **Replogle K562, whose
response barely reproduces** (guide-split r = 0.0099, ceiling ~0.07). A 0.50 there is a statement
about the ruler, not the database. Redone on five datasets whose responses actually reproduce.

Code: `runpod_scale/netdb_lib.py` (signed-graph loaders), `netdb_perturb.py` (the test),
`netdb_summary.py` (pooling). Databases in `data/netdb/`, downloaded 2026-08-16.

| dataset | perts | genes | cell split-half | ceiling | usable perts (union) |
|---|---|---|---|---|---|
| norman (CRISPRa) | 105 | 33,694 | 0.7390 | 0.922 | 64 |
| papalexi | 25 | 18,649 | 0.4681 | 0.799 | 20 |
| shifrut | 20 | 33,694 | 0.4854 | 0.808 | 12 |
| dixit7 | 10 | 23,111 | 0.5018 | 0.817 | 10 |
| dixit13 | 10 | 21,713 | 0.2298 | 0.611 | 10 |

Adamson was EXCLUDED: only 8 of 86 perturbations appear in any of these databases. It is the UPR
screen, and translation/ER machinery is not what signalling and TF resources curate. This is a real
selection effect — **the perturbations these databases can score are the well-studied ones.**

### Result 1 — MEMBERSHIP ("are the annotated targets the big responders?") is DEAD

Excess over a permuted-source control (score gene g's response with a DIFFERENT gene's target set),
pooled inverse-variance over datasets:

| database | pooled excess | 95% CI |
|---|---|---|
| OmniPath transcriptional | +0.0011 | [+0.0002, +0.0021] |
| SIGNOR | +0.0002 | [+0.0001, +0.0003] |
| UNION 3-step signed | +0.0009 | [−0.0028, +0.0046] |
| OmniPath signed causal | −0.0001 | [−0.0002, +0.0001] |

Two of those intervals exclude zero and **both are meaningless in size** — +0.0011 is one tenth of one
percentage point of AUROC. Enough perturbations makes any bias significant; this is the case where
"significant" and "worth anything" come apart, and the effect size is the honest report.

### Result 2 — DIRECTION ("which WAY does the target move?") SURVIVES for the hand-curated resources

**THIS IS A REPLICATION AND EXTENSION, NOT A NEW FINDING.** `sign_test.py` (2026-08-10) already found
the sign channel positive on Replogle K562/RPE1 (0.5988 / 0.6671 on strong effects; DoRothEA level A
0.6294 / 0.8629), and that entry explicitly named SIGNOR as the next thing to try. What today's run
adds: (a) SIGNOR itself, which is the largest effect; (b) four datasets beyond Replogle; (c) the
SIGN-SHUFFLE control, which the original did not have — it compared against chance and an
always-down prior, not against the database's own marginal mix of signs.

Excess over a SIGN-SHUFFLE control, which keeps the same targets, the same measured changes and the
same mix of + and − signs, and destroys only which sign goes with which target. Without it the raw
numbers are fake: DoRothEA A scores 0.7254 on Papalexi, but shuffled scores 0.7032, because most
curated edges are activating and most measured responses are downward.

| database | papalexi | norman | dixit7 | dixit13 | shifrut | POOLED | 95% CI |
|---|---|---|---|---|---|---|---|
| **SIGNOR** | +0.0576 | +0.1127 | +0.0692 | +0.0185 | . | **+0.0732** | **[+0.0241, +0.1223]** |
| **DoRothEA level A** | +0.0223 | +0.0200 | +0.0538 | +0.0070 | . | **+0.0291** | **[+0.0073, +0.0509]** |
| OmniPath signed causal | +0.0274 | +0.0184 | −0.0327 | −0.0277 | +0.0764 | −0.0048 | [−0.0322, +0.0227] |
| OmniPath transcriptional | −0.0156 | +0.0094 | +0.0197 | −0.0222 | . | +0.0021 | [−0.0200, +0.0241] |
| UNION 1-step | −0.0219 | −0.0031 | +0.0114 | −0.0202 | +0.0507 | −0.0031 | [−0.0223, +0.0160] |
| UNION 2-step signed | +0.0228 | +0.0138 | −0.0036 | −0.0006 | +0.0120 | +0.0021 | [−0.0044, +0.0086] |
| UNION 3-step signed | +0.0036 | +0.0028 | −0.0010 | −0.0109 | +0.0135 | **−0.0071** | **[−0.0104, −0.0037]** |

SIGNOR is positive in all four datasets where it is computable. It is also the SMALLEST resource
(18,583 edges) and the most heavily signed (97.4%). DoRothEA level A is second (6,080 edges, 96.9%
signed). Both are hand-curated. **Every large aggregated layer gives nothing.**

### Result 3 — MULTI-STEP SIGNED PROPAGATION MAKES IT WORSE, not better

3-step pooled direction excess is **−0.0071 [−0.0104, −0.0037]** — significantly BELOW zero. 2-step is
+0.0021, indistinguishable from nothing. Composing signs along paths (inhibition of an inhibitor is
activation) is the textbook argument for using a signed graph, and it does not work: each hop adds
more error than information. On membership, k-step raises the RAW number (norman 1-step 0.5017 ->
3-step 0.5269) purely by reaching more genes — the excess over the degree-matched null stays at
+0.0039. This is the same degeneracy the circuit-path work found.

### What this means

The split is clean and mechanistically sensible. A database CANNOT tell you which genes will respond,
because that depends on which edges are active in this cell state, and curation carries no context.
It CAN tell you which way a gene moves once it does respond, because sign is a property of the
biochemistry (a kinase activates; a repressor represses) that mostly survives context change.

Practical size: knowing an edge exists in SIGNOR, the direction call is right about 7 percentage
points more often than its own marginal predicts. Real, replicated across four datasets, and modest.

### Caveats, stated

* **Thin n.** SIGNOR's direction rests on 9/24/4/4 perturbations per dataset. Norman dominates the
  inverse-variance pool. Shifrut contributes nothing to SIGNOR or DoRothEA (too few usable).
* **Circularity favours DoRothEA, not SIGNOR.** DoRothEA is partly curated FROM perturbation
  experiments; SIGNOR is signalling literature. That the CLEANER resource shows the BIGGER effect is
  the reassuring direction for this confound to run.
* **The residual is not perfectly clean on two datasets.** Leave-one-out responsiveness scores 0.6702
  (norman) and 0.7551 (shifrut) but 0.4160/0.4868/0.4943 on the other three. Both exceptions are the
  33,694-gene scPerturb matrices. On those two, a per-gene constant that never looks at WHICH gene was
  perturbed beats every database by 17-25 points on membership.
* **Norman is CRISPR ACTIVATION.** Verified from data (98% of perturbed genes go UP, median +0.314),
  not metadata, which says only "CRISPR" for all four. Getting this backwards flips the whole
  direction result — SIGNOR reads −0.1127 instead of +0.1127.
* **Not tested here:** magnitude prediction, cell-type-specific filtering of edges, and whether the
  direction signal survives on Adamson (it cannot be asked — 8/86 coverage).
* **Accuracy, not balanced accuracy.** The 2026-08-10 entry established that balanced accuracy is
  balancing-axis dependent (0.599 vs 0.529 on the same data) and to prefer a balancing-free statistic.
  The excess-over-sign-shuffle used here is balancing-free by construction: the control carries the
  same class mix as the real prediction. The per-class 2x2 is in `netdb_signclass.py`.

---

## 🛑 COMPREHENSIVE MI SWEEP (2026-08-10) — WE BUILT ON THE WRONG PROBE. ATTENTION, NOT FFN.

`runpod_scale/mi_sweep.py`, `runs/grn_benchmark/mi_sweep2_k562.json`. Every mechanistic-interpretability
probe in the project, scored on the DE-NUISANCED target (top decile of |dE| after removing the rank-1
a(h)b(g) term) plus the balancing-free sign 2x2. K562, cd34 prep, K=20.

| probe | fold (residual) | 95% CI |
|---|---|---|
| **scGPT attention** | **1.113** | [1.048,1.176]* |
| **ours314M attention** | **1.089** | [1.027,1.152]* |
| co-expression \|r\| | 1.068 | [1.005,1.129]* |
| co-expression SIGNED | 1.056 | [0.996,1.120] |
| MaxToki-217M attention | 1.045 | [0.986,1.106] |
| ours314M FFN asym | 1.029 | [0.969,1.093] |
| ours1.13B FFN asym | 1.020 | [0.962,1.082] |
| **IN-SILICO KO signed** | **1.004** | [0.945,1.063] |
| IN-SILICO KO \|delta\| | 1.003 | [0.944,1.066] |
| random | 1.000 | [0.938,1.057] |
| **ours314M FFN sym** | **0.982** | [0.921,1.043] |
| scGPT cosine | 0.956 | [0.898,1.019] |
| ours314M cosine | 0.915 | [0.856,0.974] |

SIGN task: co-expression OR 1.081 (0.651 vs 0.633 — negligible despite p=9.4e-21 on 266,490 pairs);
in-silico KO OR 1.035, p=0.36. **Nothing predicts sign.**

**1. THE BILINEAR FFN CROSS-TERM — THE BASIS OF THIS ENTIRE PROJECT — IS AT CHANCE.** 0.982 (sym) /
1.029 (asym) on the corrected target. Every headline number, the directed hierarchy, the layer
combiner and the scaling comparisons were built on it. **OUR OWN ATTENTION (1.089) IS OUR BEST PROBE
AND WAS NEVER THE HEADLINE.**

**2. THE MODEL AS A SIMULATOR FAILS.** In-silico knockdown (set the TF to its lowest bin, re-run all
24 layers, measure how predictions move) is the most causally faithful use of the model: **1.004
residual, OR 1.035 sign**. Its own internal check agrees — AUROC 0.5068 unsigned / 0.5042 signed vs
0.6508 for the weight-read FFN probe on the SAME sets. **The weight-space probe looked better than
the model's actual behaviour, which means the weight-space number was measuring the nuisance and the
behaviour is honestly empty.** CAVEAT: KO coverage was only 7.5% of (TF,target) cells with >=3
observations — underpowered, not definitively dead.

**3. EMBEDDING GEOMETRY IS ANTI-INFORMATIVE.** Both cosine probes score BELOW random (0.915, 0.956).

**NET: ATTENTION IS THE ONLY MODEL COMPONENT WITH A DEFENSIBLE NON-NULL** on a target immune to the
degree/responsiveness confounds. Small (1.09-1.11 vs 1.00) but consistent, and the ordering
(scGPT > ours > MaxToki) is stable. **This is the THIRD independent time attention has beaten our FFN
on a corrected target — a pattern, not a fluke of one metric.**

**ACTION: the FFN cross-term should stop being the project's primary probe.** Re-derive the
comparisons on attention.

### Result 4 — the "INHIBITION ONLY" sub-claim does NOT replicate

`sign_test.py` (2026-08-10) found the Replogle sign signal was **entirely in the inhibition class**
(K562 activation->up 0.504 n=722 vs inhibition->up 0.702 n=114, odds ratio **2.31**, p=7.7e-5), and
proposed that "activation" is a DEFAULT label carrying no positive evidence. Tested on four new
datasets with `netdb_signclass.py` (top quartile of |dE|, balancing-free 2x2 per class):

| pooled over 12 dataset x database combinations | value |
|---|---|
| odds ratio, inverse-variance on log OR | **0.98 [0.86, 1.10]** |
| combinations favouring inhibition (OR > 1) | **6 of 12** |
| median OR / range | 1.05 / 0.16 - 1.87 |

Dead centre on 1.0. The largest single effect runs the OTHER way: DoRothEA level A on papalexi gives
activation 0.778 (n=186) vs inhibition 0.362 (n=18), OR 0.16.

**The aggregate sign result (Result 2) stands; this mechanistic explanation for it does not.** Both
classes contribute and which one leads is dataset-specific at these sample sizes. The per-class split
is badly underpowered — inhibition edge counts run 3 to 92 — so this is "no consistent pattern", not
"activation is better". The 2.31 should be read as a Replogle-specific value, not a property of
curated annotation.

### 🛑 RETRACTION of the MI-sweep headline (2026-08-10) — "ATTENTION WINS" DOES NOT REPLICATE

RPE1 (gut prep) run of the same sweep, `runs/grn_benchmark/mi_sweep_rpe1.json`. **The ordering
INVERTS.**

| probe | RPE1 fold | K562 fold |
|---|---|---|
| ours314M FFN asym | **1.124** [1.010,1.242] | 1.029 |
| ours1.13B FFN asym | 1.074 | 1.020 |
| ours314M FFN sym | 1.054 | 0.982 |
| **random** | **1.027** [0.916,1.141] | 1.000 |
| scGPT attn | 0.990 | **1.113** |
| ours314M attn | 0.970 | **1.089** |
| MaxToki-217M attn | 0.946 | 1.045 |
| co-expression \|r\| | 0.926 | 1.068 |

**RANDOM ITSELF SCORES 1.027 ON RPE1**, with a CI [0.916,1.141] overlapping every probe in the panel.
RPE1 has 149 usable TFs vs K562's 470, so nothing separates from the null there.

**RETRACTED: "attention is the only model component with a defensible non-null".** That was a
SINGLE-CELL-LINE result, over-read — the same error this project has made repeatedly, made here
despite single-tissue results having been flagged as unreliable earlier in the same session.

**CORRECTED CONCLUSION: on the de-nuisanced target NO PROBE shows replicable signal** — not attention,
not the FFN, not co-expression, not in-silico knockdown, not embeddings. The two cell lines
CONTRADICT each other about which is best, which is the signature of noise, not of context-dependence.

**WHAT SURVIVES the sweep:**
* **in-silico knockdown fails** (1.004 K562), and its internal check stands: 0.5068 behavioural vs
  **0.6508 weight-read on IDENTICAL sets** — a clean demonstration that the weight-space number was
  the nuisance;
* **embedding cosine is BELOW random in BOTH lines** (0.915/0.913 ours, 0.956/0.812 scGPT) — this one
  DOES replicate;
* **nothing predicts sign from the expression side** in either line.

**METHOD RULE (again): never register a probe ranking from one cell line / one tissue.** Both the
"attention wins" and "FFN wins" orderings here are individually significant-looking and mutually
contradictory.

---

## 🛑 CORRECTION (2026-08-16) — NORMAN'S "GUIDE-SPLIT" 0.808 IS NOT A GUIDE SPLIT

`runs/grn_benchmark/rel_norman.json` reports `guide_split_r = 0.8075` over `n_guide_pairs = 48`, and
the reliability survey quoted a guide ceiling of 0.899 for Norman. **Those 48 pairs are not two
independent guides.** Norman's `guide_id` for a single-gene perturbation is a two-slot construct
string, and the 48 "pairs" are the SAME construct with the gene and the control in swapped positions:

```
OSR2      -> ['OSR2_NegCtrl0;OSR2_NegCtrl0', 'NegCtrl0_OSR2;NegCtrl0_OSR2']
UBASH3B   -> ['UBASH3B_NegCtrl0;UBASH3B_NegCtrl0', 'NegCtrl0_UBASH3B;NegCtrl0_UBASH3B']
```

Same guide sequence, same off-target profile, different slot. Splitting on it is a CELL split wearing
a guide split's label, which is why it returned 0.808 while a real guide split on Replogle returns
0.0099. **Norman's guide ceiling of 0.899 must not be cited.** Its cell-split number (0.763) stands
and is correctly labelled.

Nothing that used Norman's cell-split reliability changes. What changes: Norman cannot be used as a
guide-split dataset, and the "Norman is the second most reliable dataset by guide split" reading is
withdrawn.

### Which datasets DO support a true guide split — measured 2026-08-16

`paper_audit/guide_parsers.py`. Every dataset encodes gene and guide differently, and three of them
put the GUIDE in the column literally named `perturbation`. A generic parser reports 0 usable genes
for Papalexi and Dixit when the truth is 25 and 10.

| dataset | cells | genes | genes with >=2 independent guides | median guides | median cells in the smaller arm |
|---|---|---|---|---|---|
| Replogle K562 essential | 310,385 | 2,058 | **118** | 1 | 79 |
| Papalexi | 18,343 | 25 | **25** | 4 | 239 |
| Shifrut | 21,553 | 20 | **20** | 2 | 327 |
| Dixit 13d | 12,358 | 10 | **10** | 2 | 438 |
| Dixit 7d | 22,653 | 10 | **10** | 2 | 826 |
| Adamson (corrected UPR file) | 49,796 | 83 | **10** | 1 | 436 |
| Norman | 57,831 | 105 | **0** (the 48 are position swaps) | 1 | — |

Plus Replogle K562 genome-wide (789 genes) and RPE1 (136), already measured.

**This is a bigger asset than we thought.** The cell-split vs guide-split comparison was previously
only possible on Replogle; it is possible on at least six dataset arms. Papalexi is the best of them —
4 independent guides per gene, 239 cells in the smaller arm, on 25 genes.
