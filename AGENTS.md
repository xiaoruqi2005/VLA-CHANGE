# AGENTS.md

Operational rules for AI agents on this Slurm GPU cluster with quota-aware scheduling.

Last updated: 2026-09-27

## Hard Rules

1. Use `login-server` only for lightweight work: editing files, reading logs, Git operations, checking resources/quotas, and submitting Slurm jobs.
2. Do not train, run inference, compile at scale, decompress large archives, or process large datasets on `login-server`.
3. GPU, heavy CPU, and high-memory jobs must be submitted with `sbatch`.
4. Use `srun` only inside `sbatch` scripts to launch the actual workload.
5. Do not bypass Slurm with manual `CUDA_VISIBLE_DEVICES=...`.
6. Do not use system Python or system pip. Use Conda / Miniconda / Mambaforge.
7. Do not use `sudo`.
8. Do not modify other users' files or cancel other users' jobs.
9. Do not run proxy software on h100-ksy-01. Do not use the server as a Proxy / VPN / jump host.

## Nodes

| Node | Role | GPU | Slurm options |
|---|---|---|---|
| `login-server` | login / submit | none | lightweight work only |
| `h100-ksy-01` | compute | H100 | `-p h100 -w h100-ksy-01` |
| `h200-ali-01` | compute | H200 | `-p h200 -w h200-ali-01` |
| `h200-ali-02` | compute | H200 | `-p h200 -w h200-ali-02` |

Match GPU type and node:

```bash
# H100
#SBATCH -p h100
#SBATCH -w h100-ksy-01
#SBATCH --gres=gpu:h100:<count>

# H200
#SBATCH -p h200
#SBATCH -w h200-ali-01   # or h200-ali-02
#SBATCH --gres=gpu:h200:<count>
```

## Quotas And Scheduling

For student accounts, check quota before submitting nontrivial jobs:

```bash
myquota
```

Each job can only apply for a maximum of 512G of memory.

GPU multipliers:

| GPU | Multiplier |
|---|---|
| H100 | 1.0 |
| H200 | 1.2 |

Recent high usage lowers scheduling priority. Company/business jobs have priority under resource pressure. Student jobs may be requeued, so long training jobs must support checkpoints and resume.

## Pre-Run Checks

Before heavy jobs, check:

```bash
hostname
pwd
resources
myquota
```

- `resources` / `check_resources.sh`: available cluster resources and queue status.
- `myquota`: remaining quota for student accounts.
- If running on `login-server`, do only lightweight work. Heavy jobs must be submitted with `sbatch`.

## Storage

Use `/DATA/disk0/$USER` for projects, datasets, environments, caches, models, checkpoints, and outputs. Avoid large files under `/home/$USER`.

`login-server` mounts `h100-ksy-01`'s `/home` and `/DATA/disk0` through NFS. Files prepared on `login-server` under these paths are immediately visible to H100 jobs.

`h200-ali-01` and `h200-ali-02` have independent `/home` and `/DATA/disk0` filesystems. Before running on either H200 node, make sure the environment, project files, data, models, and caches exist on that exact node. You may submit CPU/memory-only `sbatch` jobs on H200 nodes for setup.

Use the per-user JuiceFS directory when the same files must be available on every server node:

```bash
/DATA/sync/$USER
```

`/DATA/sync/$USER` is mounted from the same shared filesystem on `login-server`, `h100-ksy-01`, `h200-ali-01`, and `h200-ali-02`. Changes made on one node normally become visible on all other nodes within 1–3 seconds because clients may briefly cache directory and file metadata.

Each user has one shared 2 TiB quota for `/DATA/sync/$USER`. The quota is shared across all nodes, not 2 TiB per node. Do not write outside your own `/DATA/sync/$USER` directory.

Use `/DATA/disk0/$USER` for high-throughput temporary files, frequently updated checkpoints, caches, and training outputs. Use `/DATA/sync/$USER` for cross-node datasets, models, project files, and results that must be shared. Cold reads from `/DATA/sync` may be slower until data enters the node's local JuiceFS cache.

Use NAS for sharing and transfer, not direct training:

```bash
/DATA/NAS/GPUServer
```

## Environment

Recommended cache variables:

```bash
export XDG_CACHE_HOME=/DATA/disk0/$USER/.cache
export PIP_CACHE_DIR=/DATA/disk0/$USER/.cache/pip/cache
export TMPDIR=/DATA/disk0/$USER/.cache/pip/tmp
export HF_HOME=/DATA/disk0/$USER/.cache/huggingface
```

Recommended conda path:

```bash
/DATA/disk0/$USER/miniconda3
```

H100:

- Ubuntu 22.04
- CUDA 12.8
- Network goes through `login-server`; proxy environment variables already exist.
- Do not start proxy software on H100.

H200 nodes:

- Alibaba Cloud Linux 3
- CUDA 13.0
- Separate environment setup is required per H200 node.

## sbatch Template

```bash
#!/bin/bash
#SBATCH --job-name=my_train
#SBATCH -p h100
#SBATCH -w h100-ksy-01
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/output_%j.out
#SBATCH --error=logs/error_%j.err

set -euo pipefail

cd /DATA/disk0/$USER/projects/<project_name>
mkdir -p logs outputs checkpoints

export XDG_CACHE_HOME=/DATA/disk0/$USER/.cache
export PIP_CACHE_DIR=/DATA/disk0/$USER/.cache/pip/cache
export TMPDIR=/DATA/disk0/$USER/.cache/pip/tmp
export HF_HOME=/DATA/disk0/$USER/.cache/huggingface

source /DATA/disk0/$USER/miniconda3/bin/activate
conda activate myenv

srun python train.py
```

For H200, change `-p`, `-w`, and `--gres` consistently:

```bash
#SBATCH -p h200
#SBATCH -w h200-ali-01   # or h200-ali-02
#SBATCH --gres=gpu:h200:1
```

For CPU/memory-only setup jobs, omit `--gres`.

## Commands

```bash
resources
myquota
sbatch job.sbatch
squeue -u $USER
scontrol show job <jobid>
scancel <jobid>
sacct -j <jobid> --format=JobID,State,ExitCode,Elapsed,AllocTRES%80
```

Common quota-related failures:

| Reason | Meaning |
|---|---|
| `AssocGrpCPUMinsLimit` | CPU hours exhausted |
| `AssocGrpBillingMinutes` / `AssocGrpTRESMinutes` | GPU card-hours exhausted |
| `QOSMaxMemoryPerJob` | Requested memory exceeds per-job limit |
| `Resources` | Currently waiting for free resources |
| `Priority` | Lower scheduling priority |

## Mirrors

```text
GitHub: https://gh-proxy.org
HuggingFace: https://hf-mirror.com
Miniconda: https://mirrors.tuna.tsinghua.edu.cn/anaconda/miniconda/Miniconda3-latest-Linux-x86_64.sh
PyPI: https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple
PyTorch wheels: https://mirrors.aliyun.com/pytorch-wheels
```
