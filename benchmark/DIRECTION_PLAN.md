# Using the directional signal — plan

**What we have.** One half of the bilinear cross-term, `D(g→h) = ‖W₂[(W₁ₐx_g)⊙(W₁ᵦx_h)]‖`, is
genuinely asymmetric and predicts which way a regulatory edge points: per-pair **0.5193**, aggregated
into a hierarchy `up(g) = mean_h[D(g→h) − D(h→g)]` **0.5510**, and **0.5632** when orienting Pearson's
strong edges. Present in ours314M (L8–L11) and ours1.13B (L3, L12, L16–L17; split-half 0.5502).
Absent from every attention model. Impossible for co-expression methods, which are symmetric by
definition.

**Why it is the one thing worth building on.** The orientation test compares `D(g→h)` against
`D(h→g)` — the same two genes both ways — so every per-gene property cancels exactly. It is the only
result in this project that the degree/popularity confound cannot touch (see BENCHMARK.md's stop-block
and `[[degree-confound-retraction]]`). A symmetric score is pinned at 0.5 by construction; Pearson
scores exactly 0.5000.

**The honest constraint.** 0.55 is aggregate-only. It is not usable for single-edge calls, and it does
not solve edge DETECTION, which under the degree-controlled null is ~0.515. A directed network needs
both. Everything below either makes the direction signal bigger, or uses it where an aggregate signal
is enough.

---

## Tier 1 — cheap, and one of them decides whether this is worth pursuing

**1.1 Does the hierarchy add anything to perturbation prediction beyond popularity?** ⭐ DECISIVE
Knockdown cascades should flow *downhill*. Model the response of h to knocking down g as a function of
`up(g) − up(h)` **on top of** popularity(h), and test on Replogle under the 3-D null. If the
hierarchy term is significant beyond popularity, the direction signal has real causal content and the
whole programme is justified. If not, it is a curiosity that predicts annotation orientation only.
*Cost: minutes once tensors exist. Do this first.*

**1.2 Combine layers for orientation.** Direction lives in several bands (1.13B: L3, L12, L16–17).
The layer combiner bought +0.019 for edge recovery; fit the same LOTO-weighted combination for
orientation. *Cost: minutes.*

**1.3 Average the hierarchy across tissues.** Per-pair → hierarchy already gained +0.032 purely from
aggregating over ~652 comparisons. Averaging `up(g)` over 6 tissues is the same trick one level up.
Also tests stability: if the top-of-hierarchy TFs differ per tissue, the signal is not what we think.
*Cost: free once the tissue run lands.*

**1.4 Ensemble the two models.** 314M and 1.13B carry direction in different layers, so their errors
may be partly independent. *Cost: minutes.*

## Tier 2 — better readouts of the same weights

**2.1 Learn the direction classifier instead of taking a norm.** Today's score is
`‖·‖₂` of the interaction vector, which discards everything but magnitude. Train a linear probe on the
*difference vector* `W₂[(W₁ₐx_g)⊙(W₁ᵦx_h) − (W₁ₐx_h)⊙(W₁ᵦx_g)]` to classify orientation,
leave-one-TF-out. The norm is almost certainly a lossy summary of a richer signal.

**2.2 Per-gene normalisation before the difference.** `D(g→h) − D(h→g)` inherits each gene's scale.
Standardising per gene first may sharpen it — and unlike the edge case, this cannot be a popularity
artifact, since the test is symmetric in the two genes.

**2.3 Hierarchy from a rank aggregation, not a mean.** `up()` is a mean of signed differences —
crude. Bradley–Terry / Elo over the pairwise comparisons is the principled estimator for exactly this
problem (ranking from noisy pairwise outcomes) and should extract more from the same data.

## Tier 3 — uses that do not need the number to improve

**3.1 Orient other methods' networks.** The whole classical family (Pearson, GENIE3, GRNBoost2, MI) is
symmetric by mathematical identity and cannot orient an edge even in principle. We can, at 0.5632 on
Pearson's strong edges. This is a genuine complementary capability and the most defensible application
available today.

**3.2 Master-regulator ranking.** Unsupervised, the hierarchy puts AP-1 (JUN/JUND/FOSL2) and NF-κB
(REL) plus immediate-early factors on top, and repair/splicing/metabolic effectors at the bottom —
a textbook ordering nobody supplied. Useful for target prioritisation; needs the cross-tissue
stability check (1.3) before it is quotable.

**3.3 DAG scaffold / topological prior.** Restrict candidate edges to run downhill in the ordering.
Halves the search space at 55% accuracy — marginal alone, but potentially useful as a prior inside a
method that infers directed networks.

## Tier 4 — implications for the training programme

**4.1 Direction as an architecture diagnostic.** Only the bilinear FFN has it; attention does not,
at any scale, in any model tested. That is a concrete argument for the bilinear block beyond its edge
performance, and a cheap discriminative test for future architectures.

**4.2 The objective probably caps this.** The masked-value objective is symmetric in character — it
asks what a gene's level is given context, never what causes what. A model trained with a
perturbation-prediction or autoregressive objective might encode direction far more strongly. Note
scaling 314M → 1.13B did NOT increase it (0.5510 vs 0.5502), which suggests the ceiling is
objective-driven, not capacity-driven — the same conclusion the GPL work reached about a different
question.

**4.3 Independent directed ground truth.** DoRothEA orientation is itself curated and may carry its
own biases. Validate against TF binding-site presence (binding is intrinsically directed) or
time-course data, where direction is defined by physics rather than annotation.

---

## Order of work

1.1 first — it is decisive and cheap. Then 1.2–1.4 (aggregation, nearly free). Then 2.1/2.3 if the
signal is worth sharpening. Tier 3 is writable today. Tier 4 informs the next training run.

**Do not build a network from these edges yet.** Edge detection is ~0.515 under the degree control; a
2-step path is 0.55² ≈ 30% against 25% chance. A confidently-drawn diagram on coin-flip edges is worse
than no diagram.
