# lador — single-cell RNA tensor foundation models

Internal working repository for our own pretrained single-cell RNA foundation models (the "tensor"
lineage), plus the evaluation and mechanistic-interpretability work built on them.

**Status: internal working repository.** Assembled from a long-running project directory and then
cleaned so the conclusions are consistent. `CONCLUSIONS.md` is authoritative; everything else is
either factual reference (model registry, infra) or code.

**Scope:** this covers ONLY the RNA tensor foundation models we trained ourselves. It deliberately
excludes the separate multimodal/omnimodal project and the large body of work on *other* people's
models (scGPT, Geneformer, MaxToki, UCE) except where they appear as benchmark comparators.

## Start here

| file | what it is |
|---|---|
| **`CONCLUSIONS.md`** | **The current position — read this first.** Unified conclusions, what our models lead at and under which conditions, and why older documents look contradictory. Authoritative where it disagrees with anything else. |
| **`docs/MODELS_HANDOFF.md`** | **The model registry.** Five checkpoints, their sizes, configs, where they live, and a tested load recipe. Read this first. |
| `docs/GRN_SUMMARY.md` | One-page result summary: our models vs scGPT/Geneformer/MaxToki/baselines on gene-regulatory-network inference. |
| `docs/GRN_SUMMARY_PLAIN.md` / `.docx` | Same, written for a non-specialist. |

## Layout

```
CONCLUSIONS.md   the current position — read first
docs/            model registry, infra notes, result summaries (technical + plain-language)
code/
  training/      training loop, data pipeline, corpus download, scoring
  eval/          evaluation + mechanistic-interpretability probes
  gpl/           models trained with the alternative GPL ranking objective
infra/           YCluster access + state handoff
```

## The models

Five checkpoints, same architecture, differing in size and data seen. Full table in
`docs/MODELS_HANDOFF.md`.

| name | params | training cells |
|---|---|---|
| 1.13B | 1,135.9M | 96.6M |
| 314M | 315.2M | 22M |
| 52M @1M | 52.4M | 1M |
| 52M @71k | 52.4M | 71k |
| 18M @71k | 18.3M | 71k |

**Checkpoints are NOT in this repo** — they are 0.07–4.54 GB each. `docs/MODELS_HANDOFF.md` says
where each one lives and how to load it. The 1.13B exists only on the YCluster VM.

## Important caveats before using any number

`CONCLUSIONS.md` states every result together with the setup it belongs to — ground truth, metric,
null and tissue scope all change the answer, and a number quoted without them is not interpretable.
Section 2 of that file states plainly where our models do **not** lead, and section 3 the honest
mechanism caveat (much of the annotation skill is gene popularity).

**The full chronological working record**, including the exploratory weight-analysis threads and
every retraction, is retained on the originating machine and in this repo's git history. It was
removed from the working tree because it mixes setups and reads as contradictory without the context
`CONCLUSIONS.md` supplies.

## Not included

Model checkpoints, training corpora, `.npz` score matrices, run artefacts, virtualenvs.
