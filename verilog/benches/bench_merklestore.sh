#!/bin/bash

#BSUB -J verilog_merklestore_17
#BSUB -m "c210"
#BSUB -q bigmem
#BSUB -o verilog_merklestore_17_%J.out
#BSUB -e verilog_merklestore_17_%J.err
#BSUB -n 1
#BSUB -R "span[hosts=1]"
# BSUB -R "affinity[core(1)]"

# 设置错误处理和调试选项
set -euo pipefail

export PATH="$HOME/.cargo/bin:$PATH"

export RUSTFLAGS="-C target-cpu=native"
export RAYON_NUM_THREADS=1
export OMP_NUM_THREADS=1
export RUST_LOG=info
export RUST_BACKTRACE=1

cd "$HOME/xuetao/verilog_17_merklestore/verilogrs"
cp -f "$HOME/xuetao/verilog_17_merklestore/Verilog.db"* . 2>/dev/null || true

ulimit -s unlimited

# cargo bench --bench merklestore_bench -- --nocapture
cargo bench -p verilog --bench merklestore_bench --features jemalloc

