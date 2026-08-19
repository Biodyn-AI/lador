# Our trained single-cell RNA models — how to get them and use them

**For: another agent who needs to run one of our own pretrained models.**
**Written 2026-08-14. Every path, size and number below was checked on the machine, not assumed.**

These are **not** HuggingFace models. They are a small custom PyTorch class in this repo. You cannot
`from_pretrained` them. Section 4 has a load recipe that was run end to end while writing this file.

---

## 1. What exists

Five checkpoints, all the same architecture, differing only in size and how much data they saw.

| name | params | d | layers | heads | dff | training cells | best val corr | file size | where it lives |
|---|---|---|---|---|---|---|---|---|---|
| **1.13B** | 1,135.9M | 2048 | 24 | 16 | 4096 | 96,591,226 | 0.6131 | 4.54 GB | **ihor1 only** |
| **314M** | 315.2M | 1024 | 24 | 8 | 2048 | 22,000,000 | 0.7608 | 1.26 GB | **this Mac** |
| 52M @1M cells | 52.4M | 512 | 8 | 4 | 1024 | 1,000,000 | 0.7439 | 0.21 GB | this Mac |
| 52M @71k cells | 52.4M | 512 | 8 | 4 | 1024 | 71,376 | 0.7369 | 0.21 GB | this Mac |
| 18M @71k cells | 18.3M | 256 | 4 | 4 | 512 | 71,376 | 0.7239 | 0.07 GB | this Mac |

The two that matter for real work are the **314M** and the **1.13B**. The rest are the early scaling
ladder and are kept only so the curve can be redrawn.

**CORRECTION 2026-08-19 — the 52M @3M checkpoint is NOT missing.** An earlier version of this file
said it was lost with a decommissioned RunPod pod. It is on this Mac at
`runpod_scale/results_1M/scratch_bilinear_3M.pt` (0.20 GB) and loads cleanly — verified by loading it
and reading `config`: `d=512, layers=8, heads=4, dff=1024, n_cells=3,000,000, kind=bilinear`, i.e.
exactly the 52M architecture at 3M cells. **The scaling ladder is complete; nothing needs retraining.**

### Do not compare the "best val corr" column across rows

It looks like the 314M (0.7608) beats the 1.13B (0.6131). That reading is wrong. Each model's
validation set is **the first 2,000 rows of its own corpus's first shard**, and the two corpora are
different downloads with different shard ordering. So the two numbers are measured on different cells
and are not on one scale. Nothing here says which model is better. To rank them you must score both on
one shared set of cells, which has not been done.

---

## 2. Where the files are

### On this Mac (314M and the small ones)

Root: `projects/biotensor/codebase/route_a/scgpt/`

```
runpod_scale/results_314M/scratch_bilinear_314M.pt     1.26 GB   <-- the 314M
runpod_scale/results_1M/scratch_bilinear_1M.pt         0.21 GB   52M trained on 1M cells
ckpt/scratch_bilinear_d512L8.pt                        0.21 GB   52M trained on 71k cells
ckpt/scratch_bilinear_d256L4_lr3e4.pt                  0.07 GB   18M trained on 71k cells
runpod_scale/vocab.json                                1.3 MB    REQUIRED — 60,697 genes
runpod_scale/scale_lib.py                                        the model class
```

`vocab.json` is not optional. It defines the token ids, and it is the same file for every model here.
Sanity values: 60,697 entries, `<pad>` = 60694, `<cls>` = 60695.

### On the YCluster VM `ihor1` (the 1.13B)

```
/home/ubuntu/ckpt_1p13B/scratch_bilinear_1p13B.pt   4.54 GB   best-val weights   <-- USE THIS ONE
/home/ubuntu/ckpt_1p13B/latest_1p13B.pt            13.6 GB   weights + AdamW state, for resuming only
/data/ckpt_mirror_1p13B.pt                          4.54 GB   durability copy of the best weights
/home/ubuntu/bt/vocab.json                                    same vocab as the Mac
/home/ubuntu/bt/scale_lib.py                                  same model class
/data/eval_cache.pt                                49 MB      3,000 tokenized census cells
/data/census_raw/                                  178 GB     the full 96.6M-cell corpus, 97 shards
```

**How to connect.** `ssh ihor1`. The config block is already in `~/.ssh/config` on this Mac and goes
through a jump host. The key `~/.ssh/id_ed25519` has a passphrase, so if the agent is empty every
connection fails with `Permission denied (publickey)` even though the server accepts the key. Fix:

```bash
ssh-add --apple-use-keychain ~/.ssh/id_ed25519
```

An agent cannot type the passphrase — if `ssh-add -l` is empty, ask the user to run that. Full details,
including the hardware and the training gotchas, are in
[YCLUSTER_HANDOFF.md](codebase/route_a/scgpt/runpod_scale/YCLUSTER_HANDOFF.md).

**Copying the 1.13B to this Mac** takes about **11 minutes**. Measured transfer rate today was
6.7 MB/s through the jump host, so 4.54 GB ≈ 11.4 min. Run it detached, not in a foreground call:

```bash
scp ihor1:/home/ubuntu/ckpt_1p13B/scratch_bilinear_1p13B.pt ./
```

Prefer working on `ihor1` instead if the job needs a GPU. But read section 6 first — the box is busy.

---

## 3. What the architecture actually is

Defined in `runpod_scale/scale_lib.py`, class `ScratchSCGPT`. It is an scGPT-style masked-value
encoder with two deliberate changes that make it easier to take apart:

- **Attention is `sqnorm` quadratic, not softmax.** Scores are squared and normalised:
  `a = s² / Σs²`. Padding is zeroed before squaring. This is the `QuadAttn` class.
- **The feed-forward layer is bilinear, not GELU.** `W₂[(W₁ₐx) ⊙ (W₁ᵦx)]`. That gives an explicit
  product of two linear maps, which is why a "gene-gene interaction" probe can be read off the weights
  at all.

Everything else is standard: additive gene + value embeddings, pre-block LayerNorm on the residual,
one scalar output head (`Linear → GELU → Linear → 1`).

**Training objective:** mask 40% of positions, predict the masked expression **bin** as a real number,
MSE loss. `val_corr` is the Pearson correlation between predicted and true bin at masked positions.

**Input format, which you must reproduce exactly:**

| item | value |
|---|---|
| sequence length | 512 genes per cell, padded |
| gene ids | `vocab.json` lookup; pad id 60694 |
| values | 51 quantile bins of that cell's **nonzero** expression, bin 0 reserved for zeros |
| gene order | sorted by expression descending — this is a truncation rule, not a position code |
| padding value | `PAD_VALUE = -2.0` in the float array; bin token `n_bins+1 = 52` in the input |
| mask token | bin id `n_bins = 51` |

There is **no positional embedding**. Sorting by expression only decides which 512 genes survive
truncation; the model itself is order-invariant. Use `tokenize_csr_row` in `scale_lib.py` rather than
writing your own tokenizer — the binning uses a randomised `digitize` between left and right bin edges
and is easy to get subtly wrong.

---

## 4. Loading a checkpoint — verified recipe

This exact code was run against the 314M while writing this document and returned a working model.

```python
import sys, json, torch
sys.path.insert(0, "codebase/route_a/scgpt/runpod_scale")
from scale_lib import ScratchSCGPT, N_BINS

vocab = json.load(open("codebase/route_a/scgpt/runpod_scale/vocab.json"))
ck = torch.load("codebase/route_a/scgpt/runpod_scale/results_314M/scratch_bilinear_314M.pt",
                map_location="cpu", weights_only=False)
c = ck["config"]

model = ScratchSCGPT(len(vocab), c.get("kind", "bilinear"),
                     c["d"], c["layers"], c["heads"], c["dff"], N_BINS)

# THE ONE THING THAT WILL BITE YOU: saved from a torch.compile'd model,
# so every key is prefixed "_orig_mod.". Strip it or load_state_dict fails.
sd = {k.replace("_orig_mod.", ""): v for k, v in ck["model"].items()}
model.load_state_dict(sd)
model.eval()
```

Confirmed output: 315.2M parameters, `gene_emb` of shape (60697, 1024), 24 blocks, dff 2048.

Two useful entry points:

```python
model(gid, vbin, pad)      # -> (B, L) predicted expression bin per position
model.encode(gid, vbin, pad)  # -> (B, L, d) final hidden states
```

`gid` is int64 gene ids, `vbin` is int64 bin ids, `pad` is a bool mask that is `True` where padded.

**The `_orig_mod.` prefix applies to the 314M and the 1.13B, not to the smaller ones.** The two 52M and
the 18M models were trained without `torch.compile`, so their keys are already clean. The `.replace()`
above is harmless either way, so always use it.

**Loading the 1.13B** is identical — the only change is the path. The config inside the file carries
d=2048, layers=24, heads=16, dff=4096, so you do not hardcode anything.

**For layer-by-layer work**, `encode` only returns the last layer. Copy its loop and keep the
intermediates:

```python
x = model.gene_emb(gid) + model.val_emb(vbin)
hidden = []
for blk in model.blocks:
    x = blk(x, pad)
    hidden.append(x)
```

Note that the last layer is a bad default readout. Measured on the 314M, the last layer collapses to
roughly two effective directions; layer 16 was +0.111 better on frozen-representation tasks. Sweep
layers and report the depth-fair figure, not the best one.

---

## 5. Getting cells to feed it

There is **no tokenized cell cache on this Mac.** You must either build one or use the remote ones.

**On `ihor1`:** `/data/eval_cache.pt` holds 3,000 census cells as `{"gid", "val", "n"}` tensors — the
format every scorer in `runpod_scale/` expects. To make a different size:

```bash
ssh ihor1 '~/bt/venv/bin/python ~/bt/mkcache.py 5000'
```

It slices the first N rows of `/data/census_raw/shard_0000`. That is one shard, not a random sample of
the census, so it is fine for smoke tests and questionable for anything claiming to be census-wide.

**From an h5ad on the Mac:** use `tokenize_csr_row` from `scale_lib.py`, mapping your `var_names` to
vocab ids with `-1` for misses. `runpod_scale/scale_data.py` is a worked example.

**Warning about older results.** Everything before 2026-08-08 in this project was scored on a **71k
Tabula Sapiens** cache. That cache is not on `ihor1` and is not in the paths above. If you want numbers
that line up with the existing scaling curve, you have to find or rebuild it — a census cache will give
you a different, non-comparable number.

---

## 6. Before you run anything on `ihor1` — it is busy right now

Checked today:

- **All 4 GPUs are at 100%.** A 4-way `omni_train.py` run has been going for about 6 hours.
- **22 GB of 31 GB RAM is in use.** A `census_retok.py` job is also running.
- Free RAM: about 3 GB, roughly 8 GB available counting cache.

The VM has 4 large GPUs but only **8 CPU cores and 31 GB of host RAM**. RAM is the binding constraint,
not GPU memory. Loading `latest_1p13B.pt` (13.6 GB) on top of the current 22 GB **will** trigger the
OOM killer, and it will kill somebody's training run — that has already happened once in this project.

Rules:

1. Always check first: `ssh ihor1 'free -g | head -2; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader'`
2. Load `scratch_bilinear_1p13B.pt` (4.5 GB), never `latest_1p13B.pt`, unless you are resuming training.
3. Never build a model with `Model(...).to(dev)` — that materialises it in host RAM first. Use
   `with torch.device(dev):` instead.
4. Run one heavy job at a time.
5. If you only need to check a file is intact, use `zipfile.testzip` rather than a full `torch.load`.

The venv is `~/bt/venv` (Python 3.12, torch 2.11.0+cu128). The CUDA build matters: the GPUs are
Blackwell (sm_120) and anything older than cu128 will not run on them.

---

## 7. Gotchas, each of which cost time

1. **`_orig_mod.` key prefix** on the 314M and 1.13B. See section 4.
2. **`torch.load` needs `weights_only=False`** — the checkpoints store a config dict and a training log,
   not just tensors.
3. **`/data` on `ihor1` is virtiofs.** `mmap` fails with `Errno 19`, and symlinks do not work, so a venv
   cannot live there. Plain reads are fine and fast. This is why the corpus is raw binary read with
   `os.pread`, not `torch.load(mmap=True)`.
4. **Write checkpoints to `/`, not `/data`.** Saving 13.6 GB takes about 10 s on `/` and **141 s** on
   virtiofs.
5. **`torchrun` swallows `--d`** because it is an ambiguous prefix of its own `--duplicate-*` flags. The
   trainer's flag is `--width`.
6. **This Mac's project volume is `/Volumes/Crucial X6/…`** — the space in the path breaks unquoted
   shell commands. Quote every path.
7. **AppleDouble junk.** The volume is full of `._filename` stub files. Filter them out of any listing
   or glob or you will try to open a 4 KB stub as a checkpoint.

---

## 8. What these models are known NOT to be good for

Read this before designing an experiment around them. The full record with numbers and controls is in
`codebase/route_a/scgpt/BENCHMARK.md`.

- **Gene regulatory network inference.** Every route tried — embedding cosine, the bilinear FFN
  cross-term, attention, and multi-layer circuit paths — is negative once the popularity/degree
  confound is controlled. The FFN weight probe in particular computes something the model never
  computes during a forward pass, and correlates about 0.00 with the model's own causal behaviour.
- **Perturbation response prediction.** The signal disappears once gene-intrinsic responsiveness is
  removed (0.61 → 0.491 across 620 perturbed genes in two cell lines).
- **Frozen cell-level representations.** The 314M, scGPT and Geneformer all lose to plain
  `log1p` + PCA on cell-level tasks, run by us on one ruler.
- **Gene embeddings as a feature source.** Tested most recently on the Norman interaction task: random
  vectors and label-shuffled vectors score the same as the real ones. Freezing the embedding helps, but
  only because it removes 64,000 free parameters — not because of what is in it.

What **does** hold up: gene-level frozen-head tasks, where the models beat both an expression baseline
and a matched random-weights twin. That is the one place pretraining currently pays off.

---

## 9. Reproducing or extending training

Trainers, all in `runpod_scale/`:

| script | used for | notes |
|---|---|---|
| `scale_train.py` | single GPU, small runs | random validation split |
| `scale_train_ddp.py` | the 314M | shard pool, swaps every 5,000 steps |
| `scale_train_cluster.py` | the 1.13B | adds `os.pread` shard loader, resume, divergence guard |

The 1.13B command line, verified, is recorded in
[YCLUSTER_HANDOFF.md](codebase/route_a/scgpt/runpod_scale/YCLUSTER_HANDOFF.md) section 5.

**Learning rate is the thing most likely to break a new run.** Measured: 3e-4 works at 52M (d=512) but
**diverges at 315M (d=1024)** — the model collapses to predicting the mean right at the OneCycle peak,
with `train_mse ≈ 200` and `val_corr` going NaN. The divergence is finite, so `isfinite` guards never
fire; `scale_train_cluster.py` has an explicit guard that exits with code 3 after two bad evaluations.
Learning rate scales roughly as 1/width. The values that worked: 6e-4 at d=512, 1e-4 at d=1024,
4.5e-5 at d=2048.

---

## Summary in plain words

We have five of our own trained models. Two are worth using: a **314M** on this Mac at
`codebase/route_a/scgpt/runpod_scale/results_314M/scratch_bilinear_314M.pt`, and a **1.13B** on the
VM `ihor1` at `/home/ubuntu/ckpt_1p13B/scratch_bilinear_1p13B.pt`. They are custom PyTorch models,
not HuggingFace ones — build the class from `scale_lib.py`, strip the `_orig_mod.` prefix from the
saved keys, and load. You also need `vocab.json`, which is the same file for every model.

Do not read the saved validation scores as a ranking; each model was scored on its own held-out cells,
so they are not on the same scale. Nobody has yet scored them on one shared set.

The VM is currently running someone's 4-GPU job with only 3 GB of RAM free. Check `free -g` before you
load anything there, and use the 4.5 GB checkpoint rather than the 13.6 GB one.
