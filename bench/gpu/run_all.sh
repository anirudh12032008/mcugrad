#!/usr/bin/env bash
# Everything that needs an NVIDIA GPU, in one script (docs/gpu-backend.md §8).
#   Colab: Runtime -> Change runtime type -> GPU, then in a cell:
#     !git clone -b gpu-backend https://github.com/anirudh12032008/mcugrad && cd mcugrad && bash bench/gpu/run_all.sh
#     from google.colab import files; files.download('mcugrad/gpu_results.zip')
#   Kaggle: Settings -> Accelerator -> GPU, Internet on, same commands (download from the Output tab).
# Benchmarks run first and the long fuzz runs last; gpu_results.zip is rebuilt after every phase,
# so a dropped free-tier session still leaves the finished phases. Every step's exit code goes to
# results/gpu_run_status.txt; one failing step does not stop the others.
set -u
cd "$(dirname "$0")/../.."
LOG=results/logs/gpu
mkdir -p "$LOG"
STATUS=results/gpu_run_status.txt
: > "$STATUS"
JOBS=${JOBS:-4}

step() {  # step NAME CMD...: run, log, record the exit code
  local name=$1; shift
  echo "=== $name: $*"
  "$@" > "$LOG/$name.log" 2>&1
  local rc=$?
  echo "$name $rc" | tee -a "$STATUS"
  tail -5 "$LOG/$name.log"
}

pack() {
  python3 bench/gpu/report.py > "$LOG/report.log" 2>&1 || true
  rm -f gpu_results.zip
  zip -qr gpu_results.zip results/gpu_*.csv results/gpu_*.txt results/GPU_MILESTONE_*.md "$LOG" 2>/dev/null || true
  echo "packed gpu_results.zip ($(du -h gpu_results.zip | cut -f1))"
}

{
  date -u
  nvidia-smi
  nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total,clocks.max.sm --format=csv
  nvcc --version
  python3 --version
  python3 -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'cudnn', torch.backends.cudnn.version())"
  lscpu | head -20
  git log -1 --oneline
} > results/gpu_env.txt 2>&1
cat results/gpu_env.txt

python3 -m pip install -q pytest numpy > /dev/null 2>&1 || true
step kernels make kernels

# ---- phase 1: correctness on the real GPU (tests build with nvcc because nvcc exists)
step tests python3 -m pytest -q tests/test_cuda_fp32.py tests/test_cuda_int8.py tests/test_cuda_fusion.py \
  tests/test_cuda_fold_const.py tests/test_cuda_planner.py tests/test_cuda_opts.py
pack

# ---- phase 2: gpu-m5 benchmarks + gpu-m4 measured ablations
step bench_cuda python3 bench/gpu/bench_gpu.py
step bench_torch python3 bench/gpu/torch_baseline.py
step bench_cpu python3 bench/gpu/bench_cpu.py
step bench_nofuse python3 bench/gpu/bench_gpu.py --nofuse
step bench_noplan python3 bench/gpu/bench_gpu.py --plan no_planner
pack

# ---- phase 3: gpu-m6 profile + optimisations (before/after in one run)
step profile python3 bench/gpu/profile_gpu.py
if command -v nsys > /dev/null; then  # timeline of the slowest model; its CSV goes to the log dir only
  step nsys nsys profile --stats=true -o "$LOG/nsys_resnet" --force-overwrite true \
    python3 bench/gpu/bench_gpu.py --models cifar_resnet_tiny --out "$LOG/nsys_bench.csv"
fi
pack

# ---- phase 4: gpu-m2/m3 differential fuzz on hardware (long: about an hour on a 2-vCPU T4 host)
step fuzz python3 bench/gpu/fuzz_cuda.py --n 1000 --jobs "$JOBS"
step fuzz_nofmad python3 bench/gpu/fuzz_cuda.py --n 300 --jobs "$JOBS" --nvcc-extra=-fmad=false
# one job: a CUDA Graph capture in global mode must not overlap another thread's cudaMalloc
step fuzz_opts python3 bench/gpu/fuzz_cuda.py --n 300 --jobs 1 --opts cblock,dp4a,graph
pack
echo "done; exit codes in $STATUS"
cat "$STATUS"
