# Comparison table — GRN inference across models and probes

> ## ⚠️ 2026-08-02 — EVERY `matched` NUMBER AND EVERY `z` BELOW IS UNDER RE-MEASUREMENT
>
> The co-expression-**matched** null was not actually matched. `score_matrix` picked, for each
> positive, the **first unused** negative scanning up from `k - MATCH_WIN`, i.e. one about 40
> sorted-ranks BELOW the positive's co-expression — so positives kept a residual co-expression
> advantage. `combine_probes.py` carried a duplicate of the same code.
>
> **The gate that catches this was already being computed and was printed over.** Scoring
> co-expression *as its own probe* against its own matched negatives must give 0.5. Every stored
> results JSON says **0.5389 (z ≈ +3.2)**; the harness printed "matched is trivially ~0.5 by
> construction" without reading it.
>
> | matcher | co-exp vs its own matched negs | z | mean COEX(pos)−COEX(neg) |
> |---|---|---|---|
> | shipped (first-unused from k−40) | **0.5389** | +3.09 | +0.01167 |
> | fixed (nearest unused) | **0.5010** | +0.11 | +0.00011 |
>
> Consequence: any probe that tracks co-expression received up to **+0.039 AUROC for free**, and the
> label-permutation null does not absorb it (permuting labels within the matched set cannot see the
> co-expression asymmetry), so the *z* values are inflated too. The floor for "beats co-expression"
> was never 0.5 — it was up to 0.5389, which sits close to several headlines below (scGPT
> cosine-matched 0.5455; attention excesses ≈ +0.03…+0.05).
>
> **`raw` numbers are unaffected** — they never used matching. Fixed in `matched_pairs()`
> (now a single shared implementation); corrected run in flight. Do not quote a `matched`/`z`
> value from this file until this banner is removed.
>
> ### First corrected measurements (local, same matrices, ONLY the negative selection differs)
>
> On the attention/FFN validity subset the leak is **larger** than on the full pool: co-expression
> scores **0.5748 (z=+4.96)** under the old matcher vs 0.5010 (z=+0.07) fixed. So the FFN and
> attention columns were MORE contaminated than cosine, not less. The hit is probe-specific, in
> proportion to how much a probe tracks co-expression — a flat correction would be wrong.
>
> | model / probe | legacy | fixed | verdict |
> |---|---|---|---|
> | **scGPT attention, best layer** | 0.5779 (z=+5.31) | **0.5677 (z=+4.58)** | **SURVIVES — strongest** |
> | scGPT attention, mean-z | 0.5510 (z=+3.58) | **0.5624 (z=+4.38)** | SURVIVES (goes UP) |
> | scGPT cosine, CNT≥3 subset | 0.5466 (z=+3.15) | 0.5081 (z=+0.50) | dies on subset |
> | scGPT cosine, full 2,193 pool | — | **0.5492 (z=+4.00)** | SURVIVES on full pool |
> | ours52M_71k attention, best layer | 0.5342 (z=+2.33) | **0.5315 (z=+2.13)** | survives, weak |
> | ours52M_71k FFN, best layer | 0.5270 (z=+1.80) | 0.5022 (z=+0.07) | was leak |
> | gpl1M cosine | 0.5168 (z=+1.06) | 0.4939 (z=−0.32) | was leak |
> | gpl1M attention, best layer | 0.5225 (z=+1.51) | 0.5039 (z=+0.25) | was leak |
> | gpl1M FFN, layer 3 (legacy-best) | 0.5626 (z=+4.35) | 0.5010 (z=−0.0) | that layer was leak |
> | **gpl1M FFN, best under fixed null** | — | **0.5441 (z=+2.9)** | **SURVIVES, reduced** |
>
> **CORRECTION to an earlier over-claim in this file's history: GPL FFN is NOT fully retracted.**
> Holding the layer at the LEGACY-best (L3) avoided re-selection bias but understated the survivor,
> because the leak hit layers differentially — L3 was the layer it inflated most. Per-layer FFN under
> the fixed null (K=1): `0.5414(+2.9) 0.5410(+2.7) 0.5416(+2.8) 0.5010(−0.0) 0.4919(−0.4)
> 0.4614(−2.6) 0.5441(+2.9) 0.4946(−0.4)`. Four layers (0,1,2,6) agree at z≈+2.4…+2.9; excess over
> the best-of-8 null is +0.0228. What IS retracted is the ORDERING: scGPT attention 0.5677 (z=+4.58)
> now beats GPL FFN 0.5441 (z=+2.9), so "strongest single probe in the study, beats scGPT" is false.
>
> My legacy reproduction is validated by scGPT: legacy attention best = **0.5779**, exactly the 0.5779
> this file already records. scGPT's attention mean-z going UP under the clean null (+0.0113) is the
> signature of a real effect the leak was MASKING, not creating.
>
> **THE POOL SPLIT IS A RESULT, NOT BOOKKEEPING.** scGPT cosine survives on the full 2,193-target pool
> (z=+4.00) but is at chance on the CNT≥3 subset (z=+0.50). Its static-embedding advantage therefore
> lives specifically in the LESS-EXPRESSED genes that the co-occurrence restriction removes. The cosine
> and attention columns were never answering the same question and must not be quoted side by side.
>
> ### SECOND CONFOUND: the null never controlled ABUNDANCE either
>
> Matching on co-expression alone leaves detection rate wide open. True TF-targets are **1.26x more
> frequently observed** and **1.59 expression-bins higher** than their co-expression-matched negatives.
> Scored ALONE on those matched sets: occurrence **0.5496**, expression bin **0.5487**, within-cell
> rank 0.4560 — i.e. a trivial abundance baseline BEATS GPL's FFN (0.5441) and our attention (0.5315)
> and comes within +0.018 of scGPT's attention (0.5677). `matched_pairs` now does standardised 2-D
> nearest-neighbour matching on (co-expression, log occurrence). Gates after the fix: coex 0.5062,
> occurrence 0.5060, bin 0.5208, rank 0.4802 — all clean.
>
> **Results under the strict 2-D null (co-expression AND abundance controlled), 500-perm null.**
> `runpod_scale/score_2d.py` recovers this offline from any run's npz dumps — matching is a
> SCORING-stage operation, so no GPU and no model reload is needed and the pod only ever runs 1-D.
> Gates: co-expression 0.5063 (z=+0.46), abundance 0.5060 (z=+0.38). Under 1-D, abundance alone was
> 0.5496 (z=+3.43) — it would have outranked every row below except scGPT's top two.
>
> | # | model / probe | pool | 2-D AUROC | z | layers z>2 |
> |---|---|---|---|---|---|
> | 1 | **scGPT cosine** | full | **0.5505** | **+4.10** | — |
> | 2 | **scGPT attention** | CNT≥3 | **0.5503** | **+3.31** | **8/12** |
> | 3 | ours52M_71k attention | CNT≥3 | 0.5400 | +2.78 | 1/8 |
> | 4 | gplC1M FFN **(K=8)** | CNT≥3 | 0.5386 | +2.69 | 3/8 |
> | 5 | scGPT cosine | CNT≥3 | 0.5393 | +2.57 | — |
> | 6 | gplC1M FFN (K=1) | CNT≥3 | 0.5348 | +2.33 | 2/8 |
> | 7 | ours52M_71k FFN | CNT≥3 | 0.5316 | +2.11 | 1/8 |
> | | *— z>2 line —* | | | | |
> | 8 | gplC1M cosine | full | 0.5194 | +1.60 | — |
> | 9 | gplC1M attention | CNT≥3 | 0.5180 | +1.19 | **0/8** |
> | 10 | gplC1M attention (K=8) | CNT≥3 | 0.5165 | +1.07 | **0/8** |
> | 11 | ours52M_71k cosine | full | 0.5084 | +0.66 | — |
> | 12 | ours52M_71k cosine | CNT≥3 | 0.4996 | +0.02 | — |
> | 13 | gplC1M cosine | CNT≥3 | 0.4929 | −0.49 | — |
>
> **z carries ±0.45 of its own sampling noise at 200 permutations** (measured: scGPT cosine z=+4.28 vs
> +3.82 on identical matrices; AUROC reproduced to 2e-4). Hence the 500-perm null above. It moved
> gplC1M FFN from z=+2.02 to +2.33 — the borderline call resolves as significant but weak.
> **Rows 3–7 (z=+2.11…+2.78, 1–3 supporting layers) are ONE indistinguishable band, not a ranking.**
> K=8 rep-averaging helps the FFN (+2.33 → +2.69, 2/8 → 3/8) while doing nothing for attention.
>
> Abundance control is NOT purely subtractive: scGPT's cosine on CNT≥3 goes from chance (z=+0.54) to
> z=+2.87 — abundance was MASKING it there. That is why matching, not residualising, was the right fix.
>
> ### CORRECTION: best-layer-by-legacy is a biased estimator, and was never the retracted claim
>
> Selecting the layer by LEGACY AUROC picks the LEAKIEST layer (legacy ≈ 0.5 + signal + leak, so the
> argmax is biased toward large leak); per-layer corr(FFN, COEX) peaks at exactly the legacy-best layer,
> while the lowest-correlation layer RISES under the fix. So the earlier "0.5012 / z=+0.05" overstated
> the collapse. Worse, the retracted headline was never a best-layer number at all —
> `combine_probes.py` collapses layers by z-averaging, explicitly "NOT by taking its best layer".
> Like-for-like, across-layer to across-layer: **gpl52M_1M FFN 0.5717 (z=+5.07) -> 0.5393 (z=+2.92)**;
> gpl52M_3M 0.5589 (z=+4.02) -> 0.5180 (z=+1.19). Deflated ~0.032, NOT leak.
> When quoting a best layer, re-select under the fixed matcher and report `best_minus_nullmax`; keep
> the held-fixed-layer legacy-vs-fixed delta only as a labelled leak-isolation diagnostic.
>
> ### Causal-mask coverage question: ANSWERED, NEGATIVE
>
> GPL attention was flagged as possibly-dead-by-artifact because one causal permutation structurally
> zeroes ~50% of pairs. The K-permutation masked-mean estimator provably works — uncovered pairs go
> from **49.902%** (K=1, predicted 50.000%) to **0.389%** (K=8, predicted 0.391%) — and GPL attention
> still does not appear. It gets WORSE: excess +0.0139 (K=1) → **−0.0203** (K=8), and with the noise
> removed several layers go significantly NEGATIVE (z = −3.5, −3.1, −2.8, sharper than at K=1).
> So GPL attention is systematically LOWER for true TF-target pairs than for co-expression-matched
> non-targets. **Dead GPL attention is real, not a coverage artifact.** FFN is unaffected by K
> (+0.0228 → +0.0209), as expected since reps average over the same perms either way.
>
> ### ⚑ REPORTING RULE (standing, 2026-08-03): layered probes go as DEPTH-FAIR EXCESS
>
> `excess = best_layer − E[best of N | null]`. A raw best-layer AUROC is a max over N draws, so a
> 24-layer model gets twice the chances of a 12-layer one for free. Unlayered probes (cosine) have
> N=1, so their excess is AUROC − 0.5. NEVER quote a raw best layer alone. The across-layer average is
> NOT a safe fallback — it assumes signal is uniform over depth, which is false (ours314M attention:
> layers 9–13 z=+4.1…+6.2, layers 3–8 significantly NEGATIVE to z=−2.6; the all-layer mean 0.5415
> would REVERSE the ranking vs scGPT's 0.5485). Use across-layer ONLY for probe combination, where
> best layers would compound selection twice. Implemented in `score_2d.py::layer_excess`.
>
> ### FINAL TABLE — depth-fair excess, strict 2-D null, 500-perm, common CNT≥3 pool
>
> | # | model | probe | **excess** | best (layer) | E[best of N] | layers z>2 |
> |---|---|---|---|---|---|---|
> | 1 | **ours314M** | **attention** | **+0.0625** | 0.5919 (L10, z=+6.24) | 0.5294 (24) | 7/24 |
> | 2 | scGPT | cosine | +0.0393 | 0.5393 (z=+2.57) | — (1) | — |
> | 3 | ours314M | FFN | +0.0358 | 0.5653 (L12, z=+4.26) | 0.5294 (24) | 5/24 |
> | 4 | gpl3M | FFN | +0.0326 | 0.5535 (L3, z=+3.71) | 0.5209 (8) | 1/8 |
> | 5 | scGPT | attention | +0.0260 | 0.5503 (L4, z=+3.31) | 0.5243 (12) | **8/12** |
> | 6 | gplOPT52M | cosine | +0.0211 | 0.5211 (z=+1.27) | — | — |
> | 7 | gpl71k | FFN | +0.0199 | 0.5414 (L6, z=+2.70) | 0.5215 (8) | 1/8 |
> | 8 | ours52M_71k | attention | +0.0185 | 0.5400 (L5, z=+2.78) | 0.5215 (8) | 1/8 |
> | 9 | gpl1M | FFN | +0.0132 | 0.5348 (L6, z=+2.33) | 0.5216 (8) | 2/8 |
> | 10 | ours52M_71k | FFN | +0.0101 | 0.5316 (L1, z=+2.11) | 0.5216 (8) | 1/8 |
> | 11 | **gplOPT52M** | **FFN** | **+0.0036** | 0.5247 (L0, z=+1.51) | 0.5211 (8) | **0/8** |
> | 12 | ours52M_71k | cosine | −0.0004 | 0.4996 | — | — |
> | 13 | gpl71k | cosine | −0.0019 | 0.4981 | — | — |
> | 14 | gpl1M | attention | −0.0031 | 0.5180 | 0.5211 (8) | 0/8 |
> | 15 | gpl1M | cosine | −0.0071 | 0.4929 | — | — |
> | 16 | gpl3M | cosine | −0.0107 | 0.4893 | — | — |
> | 17 | gplOPT52M | attention | −0.0130 | 0.5080 | 0.5210 (8) | 0/8 |
> | 18 | gpl3M | attention | −0.0182 | 0.5029 | 0.5211 (8) | 0/8 |
> | 19 | gpl71k | attention | −0.0184 | 0.5026 | 0.5211 (8) | 0/8 |
> | 20 | **ours314M** | cosine | **−0.0208** | 0.4792 (z=−1.30) | — | — |
>
> Cosine on the FULL 2,193-target pool (different gene set, do NOT compare to the above): scGPT
> +0.0505, gplOPT52M +0.0376, gpl71k +0.0215, gpl1M +0.0194, gpl3M +0.0148, ours52M +0.0084,
> ours314M −0.0224.
>
> * **ours314M attention leads by 2.4x** over scGPT attention (+0.0625 vs +0.0260) AFTER paying for
>   its 24-vs-12 depth. Raw best-layer (0.5919 vs 0.5503) overstated the margin.
> * **scGPT's cosine beats its own attention** (+0.0393 vs +0.0260) — hidden by raw numbers, since
>   attention pays a best-of-12 penalty and cosine pays none. Its embedding is its stronger probe.
> * **Every GPL attention is NEGATIVE excess** (−0.003…−0.018, 0/8 layers in all four models).
> * **ours314M cosine is the worst row (−0.0208)**: our largest model has the strongest attention and
>   the weakest embedding. The two probes anticorrelate across our family.
> * **COMBINATION NEVER HELPS under 2-D** (across-layer components, the only valid basis for it).
>   ours314M: best single 0.5415 → best unsupervised combo 0.5317 (−0.0098), supervised
>   leave-one-TF-out 0.5340 (−0.0075). Under 1-D the supervised gain looked like **+0.0098** — that
>   apparent gain WAS the abundance confound, i.e. the fitted weights were exploiting abundance.
>   No model gains: scGPT −0.009, gpl1M −0.002, gpl3M −0.007, gplOPT52M −0.023, ours52M −0.027.
>
> ### Superseded framing (kept for provenance)
>
> **CORRECTION to the interim "scGPT alone in the top tier": that was written before ours314M had been
> scored. It is not true. SCALE WINS.**
>
> | model / probe | 1-D | 2-D (strict) | layers z>2 |
> |---|---|---|---|
> | **ours314M attention** | 0.5780 (z=+5.30) | **0.5919 (z=+6.24)** | 7/24 |
> | **ours314M FFN** | 0.5645 (z=+4.38) | **0.5653 (z=+4.26)** | 5/24 |
> | gpl3M FFN | 0.5485 (z=+3.25) | 0.5535 (z=+3.71) | 1/8 |
> | scGPT cosine (full) | 0.5492 (z=+4.04) | 0.5505 (z=+4.10) | — |
> | scGPT attention | 0.5683 (z=+4.63) | 0.5503 (z=+3.31) | **8/12** |
> | gplOPT52M cosine (full) | 0.5255 (z=+2.06) | 0.5376 (z=+3.00) | — |
> | ours52M_71k attention | 0.5402 (z=+2.74) | 0.5400 (z=+2.78) | 1/8 |
> | gpl71k FFN | 0.5550 (z=+3.72) | 0.5414 (z=+2.70) | 1/8 |
> | gpl1M FFN | 0.5440 (z=+3.14) | 0.5348 (z=+2.33) | 2/8 |
> | ours52M_71k FFN | 0.5169 (z=+1.12) | 0.5316 (z=+2.11) | 1/8 |
> | *— z>2 line —* | | | |
> | **gplOPT52M FFN** | 0.5449 (z=+3.09) | **0.5247 (z=+1.51)** | **0/8** |
> | gplOPT52M attention | 0.5321 (z=+2.15) | 0.5080 (z=+0.61) | 0/8 |
> | ours314M cosine (full) | 0.4913 (z=−0.75) | 0.4776 (z=−1.73) | — |
>
> * **ours314M attention z=+6.24 is the strongest result in the study and it RISES under the strict
>   null** (0.5780 → 0.5919) — abundance was masking it. Its FFN is also solidly real (z=+4.26).
>   Its cosine is NEGATIVE, consistent with our static embeddings holding nothing.
> * scGPT's support is proportionally BROADER (8/12 layers vs ours 7/24) even though its peak is lower.
> * **COMPUTE-OPTIMAL GPL FAILED.** At 40 tok/param (4.17M cells) the FFN DIES under the strict null:
>   z=+3.09 → **+1.51, 0/8 layers** — worse than every other GPL checkpoint (3M +3.71, 71k +2.70,
>   1M +2.33). Only its cosine improved (z=+3.00, best of any GPL). 6.5x compute moved GPL's signal
>   out of the FFN into the embedding and left it weaker overall.
> * Probe combination still fails: best combo 0.5146 vs best single 0.5193 (gain −0.0046); supervised
>   leave-one-TF-out upper bound 0.5089, BELOW the best single probe. cosine~FFN corr = −0.29.
>
> **Measured 315M step time** (RTX PRO 4500, bf16 + compile, vectorised loss): 263.8M 0.189 s/step,
> 297.3M 0.210, 330.9M 0.233 → a compute-optimal 330.9M run is 26.5M cells / 1.66M steps ≈
> **4.5 days, ~$79** (not the ~9 days / $160 estimated before the loss fix).
>
> **RECOMMENDATION: do NOT scale GPL. Scale the masked-value model.** GPL's compute-optimal run is the
> weakest FFN in the set; ours314M is the strongest thing measured anywhere in this study.
>
> * **scGPT is the only model with two independently surviving probes**, and it survives BOTH controls.
> * **RETRACTED: "GPL FFN is the strongest single probe in the study / beats scGPT."** It does not —
>   scGPT leads under 1-D and 2-D alike. What is NOT retracted is that GPL FFN carries real signal
>   (z=+2.92 across layers under co-expression control; z=+2.02 under co-expression+abundance).
> * **The FFN-vs-attention relocation under GPL is REAL but WEAKENED and MODEL-DEPENDENT** — holds for
>   1M (FFN z=+2.92, attention at chance), fails for 3M (FFN z=+1.19). Not "the GPL half is retracted".
> * GPL attention is dead under every treatment, and NOT because of causal-mask coverage (see below).
>
> Judge the in-flight compute-optimal 52M GPL model against THESE numbers, on both probes, using the
> across-layer estimator.
>
> **RETRACTED: "GPL FFN is the strongest single probe in the study."** It was the null leak. Legacy
> FFN (0.5626) sat just BELOW legacy pure co-expression (0.5748) — the bilinear FFN interaction was
> acting as a co-expression detector, scored against negatives with systematically less
> co-expression. **RETRACTED: the GPL half of "the objective decides where the signal lives."**
> The masked-value half partly survives (ours attention z=+2.13).
> (Local legacy reproduces 0.5626 where this file records 0.5717 — ~0.009, MPS-vs-CUDA numerics plus
> layer selection; the pod re-run is authoritative for the legacy value. The fixed value is ~0.501
> either way.)
>
> Layer selection above is by LEGACY-best, reported under both matchers; re-selecting under the fixed
> matcher would add fresh selection bias.
>
> Also noted, not a bug but a ruler caveat: `unified_grn.py` scores cosine on `valid_all` (all 2,193
> targets) but attention/FFN on `CNT>=3`. The TARGET LIST is shared, the per-TF validity mask is not,
> so cosine is not strictly on the same ruler as the other two columns.
>
> A second, smaller fix landed with it: `GplAdapter` seeded its permutation RNG once per **batch**,
> so with cells truncated to n=512 a 600-cell run replayed only B×K distinct permutations instead of
> 600×K. Now seeded once per model.

**Living document.** Referred to as "the Comparison table".
**v2, 2026-08-01: rebuilt from ONE uniform run** (`runpod_scale/unified_grn.py`). v1 stitched together
separate scripts with different gene pools, different nulls, and no co-expression reference — those
numbers are superseded and should not be quoted.

## Setup (identical for every cell below)

600 eval cells (fixed seed) · **ONE common gene pool: 2,193 targets × 44 seq-specific TFs**
(genes with ≥10 occurrences in those cells — a property of the DATA, not of any model, so the pool is
fair to all) · ENETS2 ground truth · co-expression computed once from the same cells · 300-permutation
nulls · every probe scored under **both** nulls.

## Table A — main results (uniform run)

| model | params | data | cosine matched (z) | attention excess¹ | FFN excess¹ |
|---|---|---|---|---|---|
| **co-expression baseline** | — | — | raw **0.5315**² | — | — |
| ours | 52M | 71k cells | 0.5087 (0.7) | +0.0127 | +0.0058 |
| ours | 52M | 1M cells | 0.5086 (0.7) | +0.0288 | +0.0018 |
| ours | 52M | 3M cells | 0.5126 (1.1) | +0.0305 | −0.0196 |
| ours | 315M | 22M cells | 0.5026 (0.2) | **+0.0456** | +0.0306 |
| **scGPT** | 53M | 33M cells | **0.5455 (3.7)** | **+0.0537** | n/a³ |

¹ **excess = best-layer − E[best-of-N under the null]**, i.e. the layer signal *after* removing
best-of-N selection bias. This is the depth-fair number: deeper models get more draws, and subtracting
the null-max cancels that. (Raw best-layer values are in Table B.)
² co-expression's own raw score on this pool — the reference any raw number must beat.
³ needs a bilinear FFN; scGPT has a GELU FFN.

## Table B — underlying numbers

| model | cosine raw | cosine matched | attn matched mean | attn best | attn null-max | FFN matched mean | FFN best | FFN null-max |
|---|---|---|---|---|---|---|---|---|
| ours 52M/71k | 0.5116 | 0.5087 | 0.5017 | 0.5342 | 0.5215 | 0.5019 | 0.5270 | 0.5213 |
| ours 52M/1M | 0.5129 | 0.5086 | 0.5144 | 0.5499 | 0.5211 | 0.4967 | 0.5225 | 0.5207 |
| ours 52M/3M | 0.5133 | 0.5126 | 0.5199 | 0.5516 | 0.5212 | 0.4911 | 0.5012 | 0.5208 |
| ours 315M/22M | 0.4952 | 0.5026 | 0.5225 | 0.5748 | 0.5292 | 0.5073 | 0.5596 | 0.5290 |
| scGPT | 0.5620 | 0.5455 | 0.5304 | 0.5779 | 0.5242 | n/a | n/a | n/a |

## Table C — literature (cosine only; these models are embeddings-only for us, no forward pass)

| model | params | cosine (raw, published protocol) |
|---|---|---|
| GPL-2B | 2B | 0.573 |
| Tahoe-3B | 3B | 0.562 |
| scGPT (published / our replication) | 53M | 0.559 / 0.545 |
| Geneformer-V2-104M / 316M | 104M / 316M | 0.547 / 0.546 |
| Pearson co-expression | — | 0.549 |
| ESM2 (never saw a cell) | 3B | 0.500 |

Table C uses a different pool/protocol from Tables A–B and is **not** directly comparable to them; it is
the literature scoreboard, kept for orientation.

## What the uniform run shows

1. **scGPT's gene embedding has genuine regulatory signal; ours has none.** scGPT cosine survives
   co-expression matching at **0.5455, z=3.7**; all four of our models sit at 0.503–0.513 with z<1.1
   (never significant). This is the sharpest single finding and it is not a co-expression artifact.
2. **Attention is the strongest probe for every model**, and it **does scale**: our excess rises
   monotonically +0.013 → +0.029 → +0.031 → **+0.046** across 71k→1M→3M cells and 52M→315M params.
   scGPT is highest at +0.054.
3. **The FFN is weak.** Excess is +0.006 / +0.002 / **−0.020** / +0.031 — near or below the null for
   three of four models. The earlier "FFN 0.5610" was raw + best-of-24-layers + a different gene pool:
   three inflations stacked. **The FFN is our weakest probe, not our strongest.**
4. **Our cosine sits below the co-expression baseline** (0.512 vs 0.532 raw) while scGPT sits above
   (0.562).

## Corrections this run forced (v1 → v2)

- **"6× parameters bought nothing on attention" was WRONG.** That came from comparing best-layer across
  different depths and pools. Depth-fair, the 315M model is clearly better: +0.046 vs +0.031 excess.
- **"Good performance on FFN-interaction" was WRONG** — see point 3.
- **scGPT's cosine had never been tested under a matched null.** It passes (z=3.7), which strengthens the
  "their embedding knows something ours doesn't" story rather than weakening it.


## Table D — combining probes (v2.1, 2026-08-01)

Each probe collapsed to ONE component by per-TF z-scoring and averaging across layers (not best-layer,
which would smuggle in selection). Unsupervised = mean of z-scores, touches no labels, stays zero-shot.
Supervised = logistic regression with leave-one-TF-out CV, reported as an UPPER BOUND only.

| model | cosine | attention | FFN | best combo | gain vs best single | supervised (LOTO) |
|---|---|---|---|---|---|---|
| ours 52M/71k | 0.4939 (−0.3) | 0.4980 (−0.2) | 0.4963 (−0.3) | 0.4979 | −0.000 | 0.4944 |
| ours 52M/3M | 0.4942 (−0.3) | **0.5472 (3.2)** | 0.4856 (−1.0) | 0.5247 | **−0.023** | 0.5545 |
| ours 315M/22M | 0.4868 (−0.8) | **0.5533 (3.4)** | 0.5210 (1.5) | 0.5418 | **−0.012** | 0.5430 |
| **scGPT** | **0.5466 (2.9)** | **0.5480 (3.4)** | n/a | **0.5539 (3.8)** | **+0.006** | 0.5519 |

(z in parentheses, co-expression-matched null.)

**Inter-probe correlation (redundancy):** all low — cosine~attention 0.05–0.30, cosine~FFN 0.17,
attention~FFN 0.26–0.31. The probes are largely INDEPENDENT views.

### What combining shows

1. **Combining helps scGPT and HURTS ours.** scGPT gains +0.006 and its z rises 3.43 → **3.83** (the
   highest significance in the whole study). Ours *loses* 0.012–0.023.
2. **The reason is simple: averaging only helps when both components carry signal.** scGPT has TWO
   working probes (cosine z=2.9, attention z=3.4), so averaging cancels noise. We have ONE (attention);
   averaging it with two chance-level probes dilutes it. Independence doesn't help if the other view is noise.
3. **Even a fitted combiner can't rescue it.** Supervised LOTO gives 0.5430 for the 315M model — *below*
   its attention-alone 0.5533. No weighting of chance-level components creates signal.
4. **Best-extractable, head to head: essentially TIED.** ours 315M 0.5533 (attention alone) vs scGPT
   0.5539 (cosine+attention). Same ceiling — but scGPT reaches it via two complementary routes and we
   have only one.
5. **Methodological win: z-score-averaging attention ACROSS LAYERS is a better estimator** than either
   mean-of-per-layer-AUROC (0.5225) or best-layer (0.5748, selection-inflated). Within-probe combination
   across layers is where combining actually pays.

Provenance: `runpod_scale/combine_probes.py`; results in
`runpod_scale/results_unified/{combined.json, combined_scgpt.json}`.


## Table E — OBJECTIVE decides WHERE the signal lives (v2.2, 2026-08-02)

GPL-trained models finally entered the uniform run (`GplAdapter`: no value-embedding, rank via RoPE,
causal attention over a permuted sequence, attention un-permuted back to caller order). Same 600 cells,
same 2,193x44 pool, same matched null. Combined-probe numbers (z-averaged across layers, zero-shot):

| model | objective | cosine | attention | FFN | best combo |
|---|---|---|---|---|---|
| ours 52M/71k | masked-value | 0.4939 (−0.3) | 0.4980 (−0.2) | 0.4963 (−0.3) | 0.4979 |
| ours 52M/3M | masked-value | 0.4942 (−0.3) | **0.5472 (3.2)** | 0.4856 (−1.0) | 0.5247 |
| ours 315M/22M | masked-value | 0.4868 (−0.8) | **0.5533 (3.4)** | 0.5210 (1.5) | 0.5418 |
| GPL 52M/71k | **GPL** | **0.5505 (3.2)** | 0.4939 (−0.4) | **0.5625 (4.4)** | **0.5636 (4.6)** |
| GPL 52M/1M | **GPL** | 0.5301 (1.9) | 0.5117 (0.8) | **0.5717 (4.9)** | 0.5594 (3.8) |
| GPL 52M/3M | **GPL** | 0.5124 (0.8) | 0.5007 (0.0) | **0.5589 (4.1)** | 0.5379 (2.4) |
| scGPT | (its own) | **0.5466 (2.9)** | **0.5480 (3.4)** | n/a | **0.5539 (3.8)** |

### The finding

**The training objective, not scale, decides which part of the model holds regulatory signal.**

- **masked-value** → signal ONLY in attention (cosine and FFN at chance).
- **GPL (ranking)** → signal in **FFN (z=4.1–4.9)** and **cosine**; attention DEAD (z≈0).
  A complete relocation, at identical architecture, data and scale.
- **scGPT** → the only model with TWO live probes (cosine 2.9 + attention 3.4), which is why it is the
  only one where combining helps.

**GPL 52M/1M FFN = 0.5717 (z=4.90) is the single strongest probe result in the whole study** — above
scGPT's best combination (0.5539) and above our 315M attention (0.5533), from a 52M model on 1M cells.

**cosine~FFN correlation is 0.52 in GPL models vs 0.17 in masked-value** — under GPL the embedding and
the FFN read the same structure, consistent with the ranking loss shaping the embedding directly.

### Correction this forces (v2.1 -> v2.2)

**"The gene table's blindness is architecture, not objective" was WRONG.** That rested on three levers
(data, params, objective) — but the objective lever had only ever been tested on ATTENTION. Tested on
COSINE, where GPL was designed to act, the objective works: 0.4939 -> **0.5505** at 71k cells, same
architecture. **Objective is the dominant factor; scale is not.**

### Caveats on Table E

- **GPL attention may be understated by construction.** GPL uses a CAUSAL mask over a permuted sequence,
  so a TF attends only to genes earlier in its permutation. Aggregation over 600 cells should average
  this out, but a position-coverage artifact cannot be excluded — the dead attention (z≈0) needs an
  independent check before being called a property of the objective.
- **GPL cosine DEGRADES with data** (0.5505 -> 0.5301 -> 0.5124 across 71k/1M/3M), the opposite of the
  expected direction. Unexplained; worth verifying before quoting.
- 41 TFs / 600 cells: rankings are stable, but gaps under ~0.02 are noise.

Provenance: `runpod_scale/unified_grn.py` (GplAdapter) + `combine_probes.py`; results in
`runpod_scale/results_unified/{uni_gpl.json, combined_gpl.json, gpl.log}`.


## Table F — GPL RETRAINED with both confounds fixed (v2.3, 2026-08-02) — SUPERSEDES Table E

Table E's GPL models were (a) trained on ~80k samples = 0.03–0.9 epochs, and (b) the 71k one was trained
on the SAME Tabula-Sapiens cells used for evaluation while the others used census — data size and
distribution were perfectly confounded. Both fixed here: **640,000 samples each (8x, equal compute,
matching the masked-value 52M/1M budget)** on **nested census subsets (71k ⊂ 1M ⊂ 3M)**, so every model
is equally out-of-distribution w.r.t. the Tabula-Sapiens eval set and data size is the only variable.
Training loss confirms how undertrained the originals were: val-NLL 6466 -> **3611** at 71k (−44%).

| model (retrained) | cosine | attention | FFN | best combo |
|---|---|---|---|---|
| GPL census-71k | 0.5208 (1.4) | 0.4905 (−0.7) | **0.5496 (3.7)** | 0.5335 |
| GPL census-1M | 0.5168 (1.1) | 0.4840 (−1.1) | **0.5678 (4.7)** | 0.5335 |
| GPL census-3M | 0.5032 (0.2) | 0.4890 (−0.7) | **0.5485 (3.4)** | 0.5266 |
| *(old, superseded)* GPL 71k | *0.5505 (3.2)* | *0.4939 (−0.4)* | *0.5625 (4.4)* | *0.5636* |

### RETRACTION: "the GPL objective lifts cosine" was WRONG

That claim rested on GPL-71k cosine = 0.5505 (z=3.2). Retrained on census instead of on the evaluation
cells, it falls to **0.5208 (z=1.4) — not significant**, statistically indistinguishable from the
masked-value model's 0.5087 (z=0.7). **The apparent cosine advantage was train/eval contamination.**
Consequence: the v2.2 correction ("objective dominates, scale doesn't") is itself withdrawn for the
COSINE axis. Nothing we have lifts the gene embedding off chance — not data, not parameters, not the
GPL objective. The original architecture conclusion stands after all.

### CONFIRMED: the FFN relocation is real

FFN stays the dominant probe in all three retrained models (**z = 3.7 / 4.7 / 3.4**), and attention stays
dead (z = −0.7 to −1.1). So the objective genuinely decides WHERE signal sits — masked-value → attention,
GPL → FFN — even though it does NOT rescue the embedding. GPL-1M FFN (0.5678, z=4.7) remains the
strongest and most significant probe in the study; vs scGPT's best combo (0.5539, z=3.8) the AUROC gap
(+0.014) is 0.66σ — **not significant**, but GPL's z is consistently higher.

### Data scaling within GPL: FLAT, not degrading

Retrained: 0.5496 / 0.5678 / 0.5485 (71k/1M/3M) — the old monotonic "degradation" is gone, but no clear
improvement either. At 41 TFs these ~0.02 gaps are noise. Honest verdict: **no measurable data effect on
GPL at this compute budget.**

Provenance: `gpl_tensor/gpl_train.py` (+bf16/compile), caches `census_{71376,1000000,3000000}.pt`;
results `runpod_scale/results_unified/{uni_gpl3.json, combined_gpl3.json, train3.log}`.

## Open

1. ~~GPL-objective models need their own adapter~~ DONE (Table E). Open: verify GPL's dead
   attention is real and not a causal-mask coverage artifact; explain GPL cosine degrading with data.
2. Geneformer / Tahoe / GPL-2B: embeddings only on disk — cosine-capable, but no attention/FFN without
   runnable weights.
3. n=44 TFs / 600 cells is modest; worth a larger run before publication-grade claims.

## Provenance

`runpod_scale/unified_grn.py` (one harness, all probes) · results in
`runpod_scale/results_unified/{unified_grn.json, unified_scgpt.json, uni.log}` · Table C from
Kendiukhov, "Two axes in the gene-embedding space of single-cell foundation models" (Fig. 1) and
Taggart & Green (GPL).
