#!/bin/bash

#BSUB -J verilog_bench
#BSUB -q normal
#BSUB -o verilog_bench_%J.out
#BSUB -e verilog_bench_%J.err
#BSUB -n 1
#BSUB -R "span[hosts=1]"
# BSUB -R "affinity[core(8)]"

# 设置错误处理和调试选项
set -euo pipefail

export PATH="$HOME/.cargo/bin:$PATH"

export RUSTFLAGS="-C target-cpu=native"
export RAYON_NUM_THREADS=8
export OMP_NUM_THREADS=8
export RUST_LOG=info
export RUST_BACKTRACE=1

cd "$HOME/Verilog/verilogrs"
cp -f "$HOME/Verilog/Verilog.db"* . 2>/dev/null || true

ulimit -l unlimited
ulimit -s unlimited


cargo bench --bench test_bench -- --nocapture