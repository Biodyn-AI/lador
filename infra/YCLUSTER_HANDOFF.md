# YCluster access + state handoff

Everything another agent needs to take over the 1.13B training run on the YCluster VM.
Written 2026-07-29. All facts below were verified on the machine, not assumed.

---

## 1. Access

**The SSH config block is already in `~/.ssh/config` on this Mac:**

```
Host ihor1
    User ubuntu
    ProxyJump jump@dev1.ycluster.net:2226
```

Note there is no `HostName` — `ihor1` is resolved *by the jump host*, which is correct and intended.

**Prerequisite: the key must be loaded in the ssh-agent.**
`~/.ssh/id_ed25519` is **passphrase-protected**. If the agent is empty, every connection fails with
`Permission denied (publickey)` *even though the server accepts the key* — you will see
`debug1: Server accepts key` immediately followed by the denial. That is the signature of "key is
authorized but the client cannot sign". Fix:

```bash
ssh-add --apple-use-keychain ~/.ssh/id_ed25519   # asks for the passphrase once, stores in Keychain
ssh-add -l                                        # must list: 256 SHA256:WRF6jTp8VMZ4KK8R+aZNAbh5NvUTNo6G1y1B8FXdLKs
```

The passphrase is the user's; an agent cannot supply it. If the agent is empty, ask the user to run
the command above.

**Connect:** `ssh ihor1`

**Key registration** (already done, only relevant if the key ever changes): the public key is
registered at <https://app.dev1.ycluster.net/> under "SSH keys for VM access", behind authentik SSO
(account `kenduhov.ig@gmail.com`). An agent cannot log in there — it requires the user's password.

**Jump-host key**: already added to `~/.ssh/known_hosts`. If it ever changes:
`ssh-keyscan -p 2226 dev1.ycluster.net >> ~/.ssh/known_hosts`

**Egress IP** (if allowlisting is ever needed): 37.60.75.165 — may not be static.

---

## 2. Hardware (measured)

| | |
|---|---|
| GPUs | **4x NVIDIA RTX PRO 6000 Blackwell Max-Q, 96 GB each** (sm_120), driver 610.43.02 |
| CPU / RAM | **8 cores / 31 GB** — very lean for 4 GPUs; this is the binding constraint |
| `/` | ext4, ~49 GB free, **1.4 GB/s**, mmap works |
| `/data` | **virtiofs**, 24 TB free, 96 MB/s write / 118 MB/s read |
| interconnect | **no NVLink** (PCIe only) |

---

## 3. Five gotchas that cost real time — do not rediscover these

1. **`/data` cannot mmap.** It is virtiofs; `mmap` fails with `OSError: [Errno 19] No such device`,
   and symlinks are unsupported (so a venv cannot live there either). Random `pread` is fine —
   measured **33,000 reads/s** vs the ~400/s training needs. This is why the corpus is stored as raw
   binary and read with `os.pread` (`PreadShards` in `scale_train_cluster.py`), not `torch.load(mmap=True)`.

2. **Never build the model with `.to(device)`.** `Model(...).to(dev)` materialises the whole model in
   *host* RAM first; 4 ranks x 1.13B fp32 is ~18 GB and the OOM killer takes a rank out (SIGKILL,
   exitcode -9). Build inside `with torch.device(dev):` instead.

3. **`torchrun` steals `--d`.** It is an ambiguous prefix of torchrun's own `--duplicate-*` flags. The
   trainer's flag is therefore `--width` (with `--d` kept as an alias for direct `python` runs).

4. **Checkpoints must go on `/`, not `/data`.** A resumable checkpoint is 13.6 GB (model + AdamW);
   that is ~10 s on `/` but **141 s** on virtiofs. Best checkpoint is mirrored to `/data` for durability.

5. **No NVLink -> use gradient accumulation.** Measured at 1.13B, 4 GPUs:
   accum=1 -> 31.6k tok/s (17.0 d), accum=4 -> 66.0k (8.1 d), **accum=8 -> 80.3k tok/s (6.7 d)**.
   3 GPUs, accum=8 -> **65.7k tok/s (8.2 d)**. The 2.26 GB all-reduce dominates without accumulation.
   `torch.compile` gives nothing while comm-bound but helps once accumulation is on.
   Note 3 GPUs are *more efficient per GPU* (21.9k vs 20.1k tok/s) because ring all-reduce costs
   2(N-1)/N -- 1.33 at N=3 vs 1.50 at N=4. 82% of the throughput from 75% of the GPUs.

---

## 4. Layout on the VM

```
~/bt/                        code + venv
  venv/                      python 3.12, torch 2.11.0+cu128  (MUST be cu128: Blackwell is sm_120)
  scale_train_cluster.py     the trainer (DDP + bf16 + compile + pread loader + resume)
  scale_lib.py               model/tokenizer definitions
  census_download_raw.py     corpus downloader (raw binary, resumable)
  vocab.json                 scGPT vocab, 60,697 entries
  enets2_edges.tsv           GRN eval ground truth
  cluster_benchmark.py       self-contained perf benchmark
  run_1p13b.sh               the launch chain (waits for corpus, then trains with auto-restart)
  dl_sup.sh                  download supervisor (6 workers, restarts dead ones)
  train_1p13B.log            << TRAINING LOG
  chain_1p13B.log            chain/supervisor log
  dl_sup.log, dl_w0..5.log   download logs

/data/census_raw/            the corpus: 97 shards x 1M cells, raw binary
  shard_XXXX.gid  int32 rows x 512   (2048 B/row)
  shard_XXXX.val  int8  rows x 512   ( 512 B/row)
  shard_XXXX.n    int32 rows         (   4 B/row)
  shard_XXXX.done written last, contains the row count (a shard is complete or absent)
  primary_joinids.npy   96,591,226 sorted census joinids

/home/ubuntu/ckpt_1p13B/     checkpoints (on / for write speed)
  latest_1p13B.pt            model+optimizer+scheduler+step -> resume from this
  scratch_bilinear_1p13B.pt  best-val model only
/data/ckpt_mirror_1p13B.pt   durability mirror of the best checkpoint
```

---

## 5. What is running

- **Download supervisor** (`dl_sup.sh`): 6 workers, ~116k cells/min, 97 shards, ~14 h total.
  Resumable via `.done` markers; the supervisor restarts any worker the OOM killer takes.
- **Launch chain** (`run_1p13b.sh`): blocks until all 97 shards exist, then starts the 1.13B run and
  auto-restarts it with `--resume` on any crash. Stops on exit code 3 (divergence).

**The 1.13B run config:**
```bash
export CUDA_VISIBLE_DEVICES=0,1,2        # 3 GPUs; GPU 3 is left free for the cluster
torchrun --nproc_per_node=3 scale_train_cluster.py \
  --shard-dir /data/census_raw --vocab vocab.json \
  --width 2048 --layers 24 --heads 16 --dff-mult 2 \
  --steps 236308 --batch 16 --accum 8 --bf16 --compile \
  --lr 4.5e-5 --warmup 0.03 --eval-every 1000 --n-val 2000 \
  --tag _1p13B --out-dir /home/ubuntu/ckpt_1p13B --resume
```
1.13B params, 46.5B tokens (40 tok/param), **236,308 steps on 3 GPUs, ~8.2 days**.
Global batch is 16 x 8 x 3 = 384 sequences (was 512 on 4 GPUs); LR was reduced 5e-5 -> 4.5e-5
accordingly (~sqrt batch scaling), since a smaller batch means noisier gradients and divergence
has already cost this project one run.

**LR is the thing most likely to break.** Measured: 3e-4 works at 52M (d=512) but **diverges at 315M
(d=1024)** — collapse to mean-prediction (train_mse ~200, val_corr NaN) right at the OneCycle peak.
Divergence is *finite*, so `isfinite` guards never fire; the trainer has an explicit guard that exits
with code **3** after 2 bad evals (armed only after 2% of steps, so it cannot kill a healthy start).
LR scales ~1/width, hence 5e-5 at d=2048. If it diverges anyway, halve again.

---

## 6. Monitoring

```bash
ssh ihor1 'tail -5 ~/bt/train_1p13B.log'                       # training progress
ssh ihor1 'ls /data/census_raw/shard_*.done | wc -l'           # download progress (target 97)
ssh ihor1 'nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader'
ssh ihor1 'free -g | grep Mem; df -h / /data | tail -2'        # RAM is the tight resource
ssh ihor1 'grep -c attempt ~/bt/chain_1p13B.log'               # restart count
```

Healthy signs: `val_corr` rising monotonically, GPU ~97%, restart count not climbing.
Trouble: `val_corr` NaN or `train_mse` ~200 (divergence), exitcode -9 (host OOM), exit 3 (guard).

---

## 7. Pause / resume (the cluster admin may ask for the GPUs back)

Resume is implemented and **verified working** ("RESUMED from step N"). To pause:

```bash
ssh ihor1 'pkill -f "[r]un_1p13b.sh"; pkill -f "[s]cale_train_cluster"'
```

The VM can then be shut down. To resume, re-run `run_1p13b.sh` — it restores model + optimizer +
scheduler + step from `latest_1p13B.pt`. Cost of a stop is at most one eval interval (~55 min).

`pkill -f` gotcha: the pattern matches your own command line too, so it kills its own shell. Always
use the bracket form (`[r]un_1p13b`), as above.

---

## 7. RUN COMPLETE (2026-08-08 05:17 UTC) — state for the evaluation agent

Training finished cleanly: **all 236,308 steps, exit=0, `best_val_corr=0.6131`.**

**The trained model:**
```
/home/ubuntu/ckpt_1p13B/scratch_bilinear_1p13B.pt    4.5 GB  best-val model weights  <-- SCORE THIS
/home/ubuntu/ckpt_1p13B/latest_1p13B.pt             13.6 GB  + optimizer (resume only)
/data/ckpt_mirror_1p13B.pt                           4.5 GB  durability mirror of best
```
All three CRC-verified intact. 1.13B params: d=2048, L=24, heads=16, dff=4096, seq 512, vocab 60,697.
Trained on all 96,591,226 census cells (46.5B tokens, 40 tok/param), masked-value objective (40% mask,
51 expression bins, MSE), bf16.

**IMPORTANT — loading the checkpoint:** it was saved from a `torch.compile`d model, so every state-dict
key is prefixed `_orig_mod.`. Strip it or `load_state_dict` fails:
```python
sd = {k.replace("_orig_mod.", ""): v for k, v in ck["model"].items()}
```
`scale_score.py` and `attn_grn.py` already do this.

**Eval data on the box:** `/data/eval_cache.pt` (3,000 census cells, gid/val/n tensors in the format the
scorers expect). Rebuild any size with `~/bt/mkcache.py N`. The raw corpus is `/data/census_raw`.
NOTE: earlier models in this project were scored on the **71k Tabula-Sapiens** cache, which is NOT on this
box — for numbers strictly comparable to the existing curve, bring that cache over.

**Preliminary numbers (this agent, low cell counts — treat as provisional):**
| probe | 1.13B | prior best (52M @3M cells) |
| cosine-raw (static embedding) | 0.5013 | 0.4998 |
| FFN-raw (best layer, L6 of 24) | **0.5846** | 0.5203 |
| attention-GRN | pending | 0.5235 (matched) |
These are RAW (co-expression allowed) and best-of-layer. The matched-negative versions — the ones that
test "beyond co-expression" — still need running, along with the rest of the comprehensive battery.

**Memory warning for the eval agent:** the VM has only **31 GB RAM**. Loading `latest_1p13B.pt` (13.6 GB)
with other work running WILL get OOM-killed (it happened). Score the 4.5 GB best checkpoint instead, and
prefer CRC checks (`zipfile.testzip`) over full loads when you only need integrity.
