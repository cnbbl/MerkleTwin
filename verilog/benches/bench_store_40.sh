#!/bin/bash

#BSUB -J pre_20_9
#BSUB -q bigmem
#BSUB -m "c210"
#BSUB -o verilog_precompute_store_20_%J.out
#BSUB -e verilog_precompute_store_20_%J.err
#BSUB -n 20
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=64000]"

set -euo pipefail

# 关键环境变量（B2 自编译 SQLite 的路径）
export CPATH="$HOME/.local/include:$CPATH"
export LIBRARY_PATH="$HOME/.local/lib:$LIBRARY_PATH"
export LD_LIBRARY_PATH="$HOME/.local/lib:$LD_LIBRARY_PATH"
if [ -z "${PKG_CONFIG_PATH:-}" ]; then
    export PKG_CONFIG_PATH="$HOME/.local/lib/pkgconfig"
else
    export PKG_CONFIG_PATH="$HOME/.local/lib/pkgconfig:$PKG_CONFIG_PATH"
fi

export RAYON_NUM_THREADS=20
export OMP_NUM_THREADS=1

export NUMEXPR_MAX_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MALLOC_ARENA_MAX=2  
export RUST_BACKTRACE=1
export RUST_LOG=info

# 打印作业开始信息
echo "=== Starting precompute_store job on $(hostname) at $(date) ==="
export RUSTFLAGS="-C target-cpu=native"
export CARGO_PROFILE_RELEASE_LTO=thin

cd "$HOME/xuetao/verilog_20/verilogrs"
# 确保正确编译项目
echo "=== Building the project ==="
cargo build --release

ulimit -s unlimited


# 打印基准开始信息
echo "=== Running the benchmark ==="
# 让输出实时刷新（避免被缓冲）
stdbuf -oL -eL /usr/bin/time -v \
cargo bench --bench store_bench -- --nocapture
# 打印作业结束信息
echo "=== Precompute_store job completed at $(date) ==="
