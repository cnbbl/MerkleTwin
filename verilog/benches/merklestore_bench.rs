use acc_rsa::hash::blake3::Blake3;
use acc_rsa::hash::{hash_to_vec, GeneralHasher};
use ark_bls12_381::Bls12_381;
use ark_ec::pairing::Pairing;
use criterion::measurement::WallTime;
use criterion::{
    black_box, criterion_group, criterion_main, BatchSize, BenchmarkId, Criterion, Throughput,
};
use rayon::result;
use smtree::{
    error::DecodingError,
    index::TreeIndex,
    pad_secret::ALL_ZEROS_SECRET,
    proof::MerkleProof,
    traits::{InclusionProvable, Mergeable, Paddable, ProofExtractable, Rand, Serializable},
    tree::SparseMerkleTree,
    utils::{bytes_to_usize, print_output, usize_to_bytes},
};
use std::collections::HashMap;
use std::{fmt::Debug, hash::Hash};

use acc_kzg::{self, get_domain_size, new_vector};
use ark_std::rand::Rng;

use ark_ff::{BigInteger, One, PrimeField, Zero};
use ark_poly::{EvaluationDomain, GeneralEvaluationDomain};
use std::io::{self, Write};
use verilog::{
    forest::{ForestAppendProof, ForestDigest, ForestIndex, ForestIndexProof, MTForest},
    precompute_node::{NodePayloadVc, VcSMT, VectorLeafNode},
    traits::{PrefixLeafAccess, VectorCommitmentForVerilog, Verilog},
    vector::{remap_vector_index_to_root_of_unity_index, VcKzg},
    verilog::{build_vector_tree, VerilogPlain},
    verilog_node::HashVectorTreeNode,
};

#[cfg(all(feature = "jemalloc", unix, not(target_env = "musl")))]
use jemalloc_ctl::{arenas, epoch};
use std::time::Duration;
// =================== RAM 段内峰值采样器（Linux /proc） ===================
mod ram {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{Arc, OnceLock};
    use std::{fs, thread, time::Duration};

    #[cfg(target_os = "linux")]
    fn page_size() -> u64 {
        static PAGE: OnceLock<u64> = OnceLock::new();
        *PAGE.get_or_init(|| unsafe { libc::sysconf(libc::_SC_PAGESIZE) as u64 })
    }

    #[cfg(target_os = "linux")]
    pub fn current_rss_bytes() -> u64 {
        if let Ok(s) = fs::read_to_string("/proc/self/statm") {
            let mut it = s.split_whitespace();
            let _size_pages: u64 = it.next().unwrap_or("0").parse().unwrap_or(0);
            let resident_pages: u64 = it.next().unwrap_or("0").parse().unwrap_or(0);
            resident_pages * page_size()
        } else {
            0
        }
    }

    #[cfg(not(target_os = "linux"))]
    pub fn current_rss_bytes() -> u64 {
        0 // 非 Linux 平台：禁用 RSS 统计
    }

    pub struct RssSampler {
        stop: Arc<AtomicBool>,
        peak: Arc<AtomicU64>,
        th: Option<std::thread::JoinHandle<()>>,
    }

    impl RssSampler {
        pub fn start(period: Duration) -> Self {
            let stop = Arc::new(AtomicBool::new(false));
            let peak = Arc::new(AtomicU64::new(0));
            let stop_c = stop.clone();
            let peak_c = peak.clone();
            let th = std::thread::spawn(move || {
                while !stop_c.load(Ordering::Relaxed) {
                    let cur = super::ram::current_rss_bytes();
                    let old = peak_c.load(Ordering::Relaxed);
                    if cur > old {
                        peak_c.store(cur, Ordering::Relaxed);
                    }
                    thread::sleep(period);
                }
            });
            Self {
                stop,
                peak,
                th: Some(th),
            }
        }
        pub fn stop(mut self) -> u64 {
            self.stop.store(true, Ordering::Relaxed);
            if let Some(th) = self.th.take() {
                let _ = th.join();
            }
            self.peak.load(Ordering::Relaxed)
        }
        pub fn peek_peak(&self) -> u64 {
            self.peak.load(Ordering::Relaxed)
        }
    }

    impl Drop for RssSampler {
        fn drop(&mut self) {
            if !self.stop.swap(true, Ordering::Relaxed) {
                if let Some(th) = self.th.take() {
                    let _ = th.join();
                }
            }
        }
    }
}
// =================== 采样器结束 ===================

// —— 辅助：释放分配器缓存（降低基线 RSS）——
#[inline]
fn release_allocator_cache() {
    // glibc: 主动把空闲页还给 OS
    #[cfg(target_env = "gnu")]
    unsafe {
        libc::malloc_trim(0);
    }

    // jemalloc: 推进 epoch + 清理 arenas（只有启用 feature 才生效）
    #[cfg(all(feature = "jemalloc", unix, not(target_env = "musl")))]
    {
        let _ = epoch::advance();
        let _ = arenas::purge_all();
    }
}

// —— 辅助：窗口测量（返回 相对峰值、段末净增）——
#[inline]
fn measure_window<F: FnOnce()>(period: Duration, f: F) -> (u64, u64) {
    release_allocator_cache();
    let start = ram::current_rss_bytes();
    let sampler = ram::RssSampler::start(period);
    std::thread::yield_now(); // 让采样线程先跑一次
    f();
    let abs_peak = sampler.stop();
    let end = ram::current_rss_bytes();
    (abs_peak.saturating_sub(start), end.saturating_sub(start))
}

#[inline]
fn fmt_bytes(b: u64) -> String {
    if b >= 1024 * 1024 {
        format!("{:.2} MB", b as f64 / (1024.0 * 1024.0))
    } else if b >= 1024 {
        format!("{:.1} KB", b as f64 / 1024.0)
    } else {
        format!("{} B", b)
    }
}

fn ceil_log2(mut x: usize) -> usize {
    if x <= 1 {
        return 0;
    }
    x -= 1;
    let mut p = 0;
    while x > 0 {
        p += 1;
        x >>= 1;
    }
    p
}

fn params_from_total(total: usize) -> (usize, usize) {
    let key_count = if total < 131072 { total } else { 131072 };
    assert!(
        total % key_count == 0,
        "total({}) 不是 key_count({}) 的整数倍",
        total,
        key_count
    );
    let repeat_per_key = total / key_count;
    (key_count, repeat_per_key)
}

fn bench_verilog_merklestore<D, G>(c: &mut Criterion)
where
    D: Default + Clone + Debug + GeneralHasher + 'static,
    G: Pairing + Debug + Hash + 'static,
{
    let totals = [
        256usize,
        1024usize,
        4096usize,
        16384usize,
        65536usize,
    ];
    const VEC_HEIGHT: usize = 17; // DB 预计算用的高度
    let srs_n = (1 << (VEC_HEIGHT + 1)) + 2; // 与 DB 匹配的 SRS 长度

    // 生成与 DB 匹配的 KZG 公共参数
    let (pk, _pp) = VerilogPlain::<D, VcKzg<G>>::set_up(srs_n);

    // 仅构建一次向量树，后续 clone 复用；高度必须与 DB 匹配
    let master_vcsmt = build_vector_tree::<D, G>(VEC_HEIGHT);

    let mut group = c.benchmark_group("Append_proof_Bytes_Size");
    for &total in &totals {
        let (key_count, repeat_per_key) = params_from_total(total);
        let prefix_height = ceil_log2(key_count).max(1);
        assert!(
            key_count <= (1usize << prefix_height),
            "key_count({}) 超过 prefix capacity(2^{})",
            key_count,
            prefix_height
        );

        group.throughput(Throughput::Elements(1));

        let mut worst_clone_peak: u64 = 0;
        let mut worst_append_peak: u64 = 0;
        let mut worst_append_delta: u64 = 0;

        group.bench_function(
            BenchmarkId::new(
                "merklestore",
                format!("N={total},keys={key_count},repeat={repeat_per_key},prefix_h={prefix_height},vec_h={VEC_HEIGHT}"),
            ),
            |b| {
                b.iter_batched(
                    || (), // 所有被测动作放到测量体里，避免提前分配抬高基线
                    |_| {
                        // Phase A: 测 clone(VcSMT) 的相对峰值；复用这个克隆给后续 append
                        let mut vcsmt_opt: Option<_> = None;
                        let (peak_rel_clone, _delta_clone) =
                            measure_window(Duration::from_micros(200), || {
                                vcsmt_opt = Some(master_vcsmt.clone());
                            });
                        let mut vcsmt = vcsmt_opt.expect("clone must succeed");

                        // Phase B: 测 append_store 的相对峰值与净增
                        let mut verilog = VerilogPlain::<D, VcKzg<G>>::new(&pk, key_count);
                        let (peak_rel_append, append_delta) =
                            measure_window(Duration::from_micros(200), || {
                                verilog.append_store(
                                    &mut vcsmt,
                                    &pk,
                                    prefix_height,
                                    key_count,
                                    repeat_per_key,
                                );
                            });

                        worst_clone_peak = worst_clone_peak.max(peak_rel_clone);
                        worst_append_peak = worst_append_peak.max(peak_rel_append);
                        worst_append_delta = worst_append_delta.max(append_delta); 

                        println!(
                            "[MEM][merklestore] N={total},keys={key_count},repeat={repeat_per_key},prefix_h={prefix_height},vec_h={VEC_HEIGHT} \
                             clone_peak_rel={} append_peak_rel={} append_delta={}",
                            fmt_bytes(peak_rel_clone),
                            fmt_bytes(peak_rel_append),
                            fmt_bytes(append_delta)
                        );
                        let _ = io::stdout().flush();

                        black_box(verilog);
                        black_box(vcsmt);
                    },
                    BatchSize::LargeInput,
                );
            },
        );

        println!(
            "[MEM][merklestore][WORST] N={total},keys={key_count},repeat={repeat_per_key},prefix_h={prefix_height},vec_h={VEC_HEIGHT} \
             worst_clone_peak={} worst_append_peak={} worst_append_delta={}",
            fmt_bytes(worst_clone_peak),
            fmt_bytes(worst_append_peak),
            fmt_bytes(worst_append_delta)
        );
        let _ = io::stdout().flush();
    }
    group.finish();
}

fn bench_verilog_merklestore_bls12_381(c: &mut Criterion) {
    bench_verilog_merklestore::<Blake3, Bls12_381>(c);
}

criterion_group! {
    name = verilog_merklestore_group;
    config = Criterion::default().sample_size(10);
    targets = bench_verilog_merklestore_bls12_381
}
criterion_main!(verilog_merklestore_group);
