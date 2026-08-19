# Using our RunPod — handoff

**For: another agent who needs a GPU for this project.**
**Written 2026-08-14 after running the whole scGPT/Geneformer evaluation on one A100.**

Everything here was verified by running it. The gotchas section is the valuable part — each item
cost real time to discover.

---

## Pod status

| pod | id | status |
|---|---|---|
| `omni-eval3` | `qr8swm3hdhiqvx` | **EXITED** — stopped cleanly 2026-08-19 after the mechinterp runs. 150 GB volume at `/workspace` intact. |
| `omni-eval` | `k4bty6msa7frsk` | **EXITED and will not restart** — `there are not enough free GPUs on the host machine` |
| `probe-f-ladder` | `ulx04uyhcfrc7a` | RUNNING — **another agent's job, leave it alone** |

**Stopping a pod risks losing it.** A stopped pod keeps its disk but gives up its GPU, and RunPod
only restarts it if that specific host still has one free. `omni-eval` was retried three times over
a minute and never came back. A *new* pod starts fine, so nothing is unrecoverable — you just
cannot count on getting a particular one back. Weigh that against $1.59/hr before stopping.

Everything from the mechinterp work is already copied off `omni-eval3` into
`projects/biotensor/mechinterp/` — results, scripts, logs, the 5 MB circuit edge graph and the
57 MB extracted gene-embedding inputs. Rebuilding the inputs needs a GPU and about 5 minutes.

### What is on `omni-eval` (the one that will not restart)

Its 100 GB volume at `/workspace` is intact but unreachable until the pod starts, which it will
not. It holds roughly 13 GB of setup that took about an hour to build:

- `ours/` — `omni_small.pt` (5.3 GB), `omni_lib.py`, `scale_lib.py`, `vocab_omni_real.json`,
  `vocab_meta.json`, `protein_vocab.json`
- `models/` — Geneformer (V1-10M, V2-104M, V2-316M, and `gf-12L-30M-i2048` at revision `31bf641d0f`),
  scGPT whole-human from `wanglab/scGPT-human`, Geneformer example notebooks
- `data/` — immune, lung, pancreas, heart_disease, lung_disease, adamson, norman, cite_bmmc,
  hpancreas train/test, collins_dosage.xlsx
- `gf_labels/` — the seven Geneformer gene-classification label files
- `out/`, `cache/` — results and cached embeddings

**All results were copied off already** and live in `omnimodal/eval_vs_scfm/` and
`omnimodal/finetune_tasks/`. Nothing is lost — only the setup time.

Rebuilding on a fresh pod: the downloads are all scripted (`finetune_tasks/*.py`,
`eval_vs_scfm/*.py`), roughly 40 minutes, plus about 13 minutes to re-copy the checkpoint from
`ihor1`.

### What is on `omni-eval3` (stopped cleanly, may or may not restart)

Its 150 GB volume holds the same `data/` and `models/` set plus `gen1/` and `gen2/` (our 314M and
1.13B checkpoints), the mechinterp scripts, `t141/` with the six geometry-battery modules, and
`t141_data/trrust_human.tsv`. If it does not restart, rebuild with `t141_extract.py` (about 5
minutes on a GPU) — the battery modules and all results are already in the repo under
`projects/biotensor/mechinterp/`.

---

## Credentials

`runpodctl` is installed and already authenticated. The API key sits in **`~/.runpod/config.toml`**
under `apikey`. Read it from there — do not paste it into any file in this repo, which is checked in.

```bash
runpodctl user          # confirms auth; also shows balance and spend
```

At the time of writing: balance $541.54, spend limit $80, current spend **$0.088/hr with every pod
stopped** — that is volume storage, which bills whether or not anything is running.

SSH keys that work: `~/.runpod/ssh/runpodctl-ssh-key` and `~/.ssh/id_ed25519`. Both are already
registered on the account.

---

## The commands you actually need

```bash
runpodctl pod list                 # all pods, JSON — note: does NOT include ports
runpodctl get pod                  # deprecated, but the only view that shows EXITED status plainly
runpodctl pod get <id>             # full detail: image, vCPU, RAM, volume, and an `ssh` block
runpodctl pod start <id>
runpodctl pod stop <id>
runpodctl ssh info <id>            # connection details — only once the pod is RUNNING
runpodctl gpu list                 # what GPU types are available right now
runpodctl network-volume list
```

### Connecting

`runpodctl ssh info <id>` returns `{"error": "pod not ready"}` until the pod is fully up — that takes
30–60 seconds after `start`, so poll rather than assuming failure.

**The SSH port changes on every single start.** Across this session it was 22282, then 22139, then
22088, then 22300. Never hardcode it. Fetch it every time:

```bash
runpodctl ssh info <pod-id>
```

If that is unhelpful, the GraphQL API always works (reads the key from the config file, never prints
it):

```bash
python3 - <<'PY'
import json, re, os, subprocess
key = re.search(r"apikey\s*=\s*['\"]([^'\"]+)", open(os.path.expanduser("~/.runpod/config.toml")).read()).group(1)
q = {"query": 'query { pod(input:{podId:"POD_ID_HERE"}) { desiredStatus runtime { ports { ip publicPort privatePort type } } } }'}
r = subprocess.run(["curl","-s","-X","POST","-H","Content-Type: application/json","-d",json.dumps(q),
                    "https://api.runpod.io/graphql?api_key=%s" % key], capture_output=True, text=True)
pod = (json.loads(r.stdout).get("data") or {}).get("pod") or {}
print("status", pod.get("desiredStatus"))
for x in ((pod.get("runtime") or {}).get("ports") or []):
    if x["type"] == "tcp":
        print("ssh -i ~/.runpod/ssh/runpodctl-ssh-key -p %s root@%s" % (x["publicPort"], x["ip"]))
PY
```

Then:

```bash
ssh -o StrictHostKeyChecking=no -i ~/.runpod/ssh/runpodctl-ssh-key -p <port> root@<ip>
```

---

## Gotchas, each of which cost time

**1. The container disk is wiped on every stop/start. Only `/workspace` survives.**
This is the one that will catch you. Everything installed with `pip` lands on the container disk and
is gone after a restart, while your 5 GB checkpoint in `/workspace` is fine. Budget two minutes to
reinstall dependencies after every start, or install into a `/workspace` prefix so they persist.

**2. Pin `transformers==4.44.2`.**
The stock image ships torch 2.4.1. Current transformers requires torch ≥ 2.5 and fails with a
confusing `BertModel requires the PyTorch library but it was not found` — PyTorch is installed, it is
just too old for that transformers version. The full set that works:

```bash
pip install -q "transformers==4.44.2" "scanpy>=1.10" "anndata>=0.10" \
               "scikit-learn>=1.4" "huggingface_hub>=0.24" "cellxgene-census"
```

**3. `cd X && setsid nohup ... &` does not do what it looks like.**
The `&` backgrounds the whole `cd && …` chain, so the `cd` happens in the background subshell. Any
later command in the same SSH invocation still runs in the home directory and will not find your log
file. Use absolute paths for every redirect and every `cat`. This bit me twice and looked like the
job had failed to start when it was running fine.

**3b. Pin BLAS threads before importing numpy in any multiprocessing job. This one cost 11 hours.**
A 39-job battery on 20 worker processes ran for **11 hours 42 minutes and produced nothing**. Each
worker had spawned its own BLAS thread pool — one of them had 129 threads — and on a 256-core box
they spent the whole time fighting each other. The same job with threads pinned finished in
**9.2 minutes**. That is a 76x difference, and nothing in the output hinted at it.

```python
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
          "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np          # must come AFTER
```

Check it with `ls /proc/<pid>/task | wc -l` on a worker — you want single digits, not 129.
And use `pool.imap_unordered` with a log line per job, never `pool.map`: `map` prints nothing until
every job finishes, so a stalled run looks exactly like a fast one.

**3c. `pkill -f myscript.py` over SSH kills your own SSH session.**
The pattern matches the remote shell's own command line, which contains the string. The session
dies with exit code 255 and it looks like a network failure. Bracket one character so the literal
command line cannot match itself:

```bash
ssh ... 'pkill -f "myscrip[t].py"'      # matches the python process, not this command
ssh ... 'ps -eo etime,cmd | grep "myscrip[t]"'
```

**4. figshare downloads need the right host.**
`https://ndownloader.figshare.com/files/<id>` works. `https://figshare.com/ndownloader/files/<id>`
returns an empty HTTP 202 and writes a zero-byte file with no error. The file IDs are the same.

**5. Creating pods: do not loop over GPU types.**
Trying several GPU types in a shell loop created two pods, not one, because the first attempt
succeeded. I caught and removed the spare L40S within a minute. Create one, check it, then decide.

**6. Transfers: go machine-to-machine, not through your laptop.**
`ihor1` → pod runs at about **7 MB/s** (measured: 50 MB in 7 s), so the 5.3 GB checkpoint takes ~13
minutes. Push the RunPod key to `ihor1` first:

```bash
scp ~/.runpod/ssh/runpodctl-ssh-key ihor1:/tmp/rp_key
ssh ihor1 'chmod 600 /tmp/rp_key'
ssh ihor1 'setsid nohup scp -i /tmp/rp_key -P <port> /data/ckpt_small/omni_small.pt \
           root@<ip>:/workspace/ours/ > /tmp/rpcopy.log 2>&1 < /dev/null &'
```

Create the destination directory on the pod **first** — `scp` to a missing directory fails silently
enough to waste a few minutes.

---

## If you are creating a new pod

The configuration that worked well for this evaluation:

| setting | value |
|---|---|
| GPU | 1 × A100 SXM 80 GB |
| image | `runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04` |
| container disk | 80 GB |
| volume | 100 GB at `/workspace` |
| cost | **$1.39/hr** — about $33/day |
| host gave | 36 vCPU, 143 GB RAM |

That was ample: the heaviest job was embedding 12,000 cells through a 1.3B model, a few minutes per
model.

**Strongly consider a network volume instead of a pod volume.** Two already exist, both in EU-RO-1:
`bt-census96m` (300 GB, holds the 96.6M-cell tokenized census) and `c2s-27b-atlas` (600 GB). A
network volume survives the pod entirely, which is exactly the failure mode that stranded
`omni-eval`. The catch is that it pins your pod to that datacenter, so GPU availability there becomes
the constraint.

---

## Cost discipline

- **$1.39/hr for the A100 is about $33/day.** Stop it when a job finishes, not at the end of a
  session.
- A pod left idle earlier in this project ran ~20 days and wasted roughly **$130**. `runpodctl user`
  shows `currentSpendPerHr` — check it if something feels wrong.
- **Stopped pods still cost money for their volumes.** Current idle spend is $0.088/hr ≈ $2.11/day
  with nothing running at all. If a pod's data is genuinely finished with, remove the pod rather than
  leaving it stopped forever.
- Weigh that against the restart risk in the first section. For a short break, leaving an A100
  running can be the cheaper choice overall than losing it and rebuilding for an hour.

### Other pods on this account

All currently EXITED, all from earlier C2S work — leave them alone unless you know otherwise:

| id | name | GPU |
|---|---|---|
| `4o74mvf2sdetwn` | c2s-stage2 | RTX A5000 |
| `a4i0lxoszzy7f7` | c2s-27b-matched | RTX 4090 |
| `u2cfojpskqj3zb` | c2s-27b-atlas | A100 SXM |
| `k4bty6msa7frsk` | omni-eval | A100 SXM (the stuck one) |

---

## A working pattern for long jobs

Runs here took 3–40 minutes. SSH sessions time out well before that, so launch detached and poll:

```bash
ssh ... "cd /workspace && setsid nohup python run_x.py > /workspace/x.log 2>&1 < /dev/null &"
# then poll — note the ABSOLUTE path, see gotcha 3
until ssh ... 'grep -qE "^wrote|Traceback" /workspace/x.log'; do sleep 45; done
ssh ... 'grep -E "result|wrote" /workspace/x.log'
```

Have the script print a distinctive final line (`wrote <path>`) so the poll has something
unambiguous to match, and make it log failures rather than dying silently — several of the most
useful findings in this project came from reading a traceback in a log rather than a clean result.
