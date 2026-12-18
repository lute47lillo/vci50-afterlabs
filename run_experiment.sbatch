#!/bin/bash
# Specify a partition. nvgpu (GPUS) -> GPUS, general -> basic job without GPU usage.
#SBATCH --partition=nvgpu
# Request physical nodes (usually 1).
#SBATCH --nodes=1
# Request tasks (usually 1).
#SBATCH --ntasks=1
# Request processor cores (only if your program has multithreading/multiprocessing).
#SBATCH --cpus-per-task=12

# Request GPUs (delete if not needed).
#SBATCH --gres=gpu:1

# Specify memory.
#SBATCH --mem=10G

# Maximum time limit of 10 minutes.
#SBATCH --time=01:30:00
# Decide the name of the job.
#SBATCH --job-name=cue_spatial_gpu
# Name of the slurm output. x = job name.
#SBATCH --output=zz_full_runs/%j_%x.out

set -eo pipefail

source ~/.bash_profile
# source ~/modules_load.sh

# Activate the environment after loading modules.
conda activate afterlabs

cd ~/afterlabs/vci50

echo "Running in: $(pwd)"
echo "Starting job: $(date)"
echo "Host: ${SLURMD_NODENAME}"
echo "Job ID: ${SLURM_JOB_ID}"
echo "Environment: ${CONDA_DEFAULT_ENV}"
echo "Python: $(which python)"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"

module list
nvidia-smi

# Verify that PyTorch can execute GPU operations.
python -u - <<'PY'
import torch

print("PyTorch version:", torch.__version__)
print("CUDA version:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
print("GPU count:", torch.cuda.device_count())

torch.cuda.init()

print("GPU name:", torch.cuda.get_device_name(0))
print("GPU capability:", torch.cuda.get_device_capability(0))
print("Supported architectures:", torch.cuda.get_arch_list())

x = torch.randn(100, 100, device="cuda")
print("GPU computation successful:", (x @ x).mean().item())
PY

# ------------------------------
# Stage 1 - Benchmark design
# ------------------------------

### 1. Generate the Dataset Benchmark VCI-50
# python generation/generate.py --out dataset --seed 2026

### 2. Audit all tasks comply with requirements
# python generation/audit.py --data dataset

# ------------------------------
# Stage 2.1 - Benchmarking (Execution)
# ------------------------------
### NOTE: Meta-ICL requires an extra step.
# python src/train_meta_icl.py --out results/meta_icl_complete_prior --device cuda --steps 1000 --batch-size 16 --seed 2026

### Run for all combined
# python src/benchmark.py --data dataset --learners cnn features finetune retrieval meta_icl --runs 50 --seed 2026 --out results/complete_50runs \
#     --meta-checkpoint results/meta_icl_complete_prior/meta_icl.pt --device cuda

### Run independently to save time
# python src/benchmark.py --data dataset --runs 50 --learners cnn --out results/complete_50runs --device cuda
# python src/benchmark.py --data dataset --runs 50 --learners features --out results/complete_50runs --device cuda
# python src/benchmark.py --data dataset --runs 50 --learners finetune --out results/complete_50runs --device cuda
# python src/benchmark.py --data dataset --runs 50 --learners retrieval --out results/complete_50runs --device cuda
# python src/benchmark.py --data dataset --runs 50 --learners meta_icl  --out results/complete_50runs --meta-checkpoint results/meta_icl_complete_prior/meta_icl.pt --device cuda

# ------------------------------
# Stage 2.1 - Benchmarking (Analysis) --learners cnn features retrieval finetune meta_icl
# ------------------------------
### 1. Compute all metrics 
python plotting/metrics.py --data dataset --results results/complete_50runs --out analysis/complete_50runs_all \
    --learners cnn features retrieval finetune meta_icl cue_average

### 2. Plot the figures
# python plotting/figures.py --analysis analysis/complete_50runs_all --budget 5

# ------------------------------
# Stage 3 - Follow-up Experiment (New Learner)
# ------------------------------
# python src/benchmark.py --data dataset --runs 50 --learners cue_average --out results/complete_50runs --device cuda

