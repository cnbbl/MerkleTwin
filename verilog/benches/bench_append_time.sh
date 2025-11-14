#!/bin/bash

#BSUB -J append_time_9
#BSUB -q normal
#BSUB -o append_time_%J.out
#BSUB -e append_time_%J.err
#BSUB -n 1
#BSUB -R "span[hosts=1]"
#BSUB -R "affinity[core(1)]"

# 设置错误处理和调试选项
set -euo pipefail

export PATH="$HOME/.cargo/bin:$PATH"

export RUSTFLAGS="-C target-cpu=native"
export RAYON_NUM_THREADS=1
export OMP_NUM_THREADS=1
export RUST_LOG=info
export RUST_BACKTRACE=1

cd "$HOME/xuetao/verilog_9_append_time/verilogrs"
cp -f "$HOME/xuetao/verilog_9_append_time/Verilog.db"* . 2>/dev/null || true

ulimit -s unlimited


cargo bench --bench append_time_bench -- --nocapture