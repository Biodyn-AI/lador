# lador — single-cell RNA tensor foundation models

Internal working repository for our own pretrained single-cell RNA foundation models (the "tensor"
lineage), plus the evaluation and mechanistic-interpretability work built on them.

**Status: semi-structured working dump, not a polished release.** Assembled 2026-08-09 by collecting
material scattered across a long-running project directory. Everything here is real working output;
the organisation is best-effort.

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
| `benchmark/BENCHMARK.md` | **Chronological working record**, kept unedited for provenance. Superseded by `CONCLUSIONS.md`. Every GRN result, control, and retraction, in chronological addenda. Long. The ★ CONSOLIDATED HEADLINE section at the end is the current verdict. |

## Layout

```
docs/        model registry, infra notes, result summaries
benchmark/   the GRN benchmark record + weight-analysis result docs
code/
  training/  training loop, data pipeline, corpus download, scoring
  eval/      evaluation + mechanistic-interpretability probes (the bulk)
  gpl/       models trained with the alternative GPL ranking objective
infra/       YCluster access + state handoff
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

`benchmark/BENCHMARK.md` contains several **retractions**, marked with 🛑. They are kept rather than
deleted so the reasoning is auditable. In particular:

- early results did not control for **target gene degree/popularity**, which carries most of the
  apparent signal;
- the original ground truth was 88% DoRothEA level-D edges, and model rankings **change** on the
  higher-confidence subset;
- AUROC is the wrong metric for sparse binary predictors and produced two retracted conclusions.

Read the ★ CONSOLIDATED HEADLINE section before quoting anything.

## Not included

Model checkpoints, training corpora, `.npz` score matrices, run artefacts, virtualenvs.
