use acc_kzg::kzg::{Commitment, CommitmentG2, EvaluationProof};
use ark_ec::pairing::Pairing;
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use core::sync;
use rusqlite::ffi::SQLITE_VTAB_USES_ALL_SCHEMAS;
use rusqlite::{named_params, Connection, OpenFlags, OptionalExtension};
use std::io::Cursor;
use std::time::Instant;
use std::{fs, path::Path, time::Duration};

use crate::vector::{remap_vector_index_to_root_of_unity_index, VcKzg};
use rayon::prelude::*;

use crate::traits::VectorCommitmentForVerilog;
use acc_kzg::kzg::{
    compute_sca_inverse, interpolate_L, parallel_compute_lagrange_basis,
    parallel_compute_sca_inverse, parallel_interpolate_poly, parallel_interpolate_u,
};
use acc_kzg::{self, get_domain_size, new_vector};
use ark_bls12_381::Bls12_381;
use ark_ff::Zero;
use ark_poly::{EvaluationDomain, GeneralEvaluationDomain};
use rusqlite::Error as RError;
use rusqlite::{params, TransactionBehavior};
use std::io::{self, Write};
use std::{fmt::Debug, hash::Hash};

#[derive(Clone)]
struct RowBytes {
    idx: i64,
    lang: Vec<u8>,
    u: Vec<u8>,
    pi: Option<Vec<u8>>,
    vc: Vec<u8>,
}

pub fn create_db<P: AsRef<Path>>(db_path: P) -> rusqlite::Result<Connection> {
    let p = db_path.as_ref();
    if let Some(parent) = p.parent() {
        fs::create_dir_all(parent).map_err(|e| RError::ToSqlConversionFailure(e.into()))?;
        // 显式映射 io::Error
    }

    let conn = Connection::open_with_flags(
        p,
        OpenFlags::SQLITE_OPEN_CREATE | OpenFlags::SQLITE_OPEN_READ_WRITE,
    )?;

    // 可选：WAL/超时
    conn.pragma_update(None, "journal_mode", &"WAL")?;
    conn.pragma_update(None, "synchronous", &"NORMAL")?;
    conn.pragma_update(None, "wal_autocheckpoint", &1000i64)?; // 每 ~1000页 checkpoint
    conn.pragma_update(None, "cache_size", &-200_000i64)?; // 约200MB页缓存（负值=KB）
    conn.pragma_update(None, "mmap_size", &536_870_912i64)?; // 512MB 映射
    conn.pragma_update(None, "temp_store", &"MEMORY")?;
    conn.busy_timeout(Duration::from_secs(60))?;

    // 如果你这里还会新建文件等 I/O，同样用 map_err 显式转换
    create_table_precompute(&conn)?; // 这是 rusqlite::Result，本身可直接 `?`

    Ok(conn)
}

fn create_table_precompute(conn: &Connection) -> rusqlite::Result<()> {
    conn.execute_batch(
        r#"
        CREATE TABLE IF NOT EXISTS precompute_leaf (
            idx INTEGER NOT NULL,
            lang_commit BLOB NOT NULL,
            u_commit    BLOB NOT NULL,
            pi_proof    BLOB,         -- 可为 NULL
            vc_commit   BLOB NOT NULL,
            PRIMARY KEY (idx)
        ) WITHOUT ROWID;
        "#,
    )
}

// Commitment <-> bytes
fn commitment_to_bytes<G: Pairing>(c: &Commitment<G>) -> Vec<u8> {
    let mut out = Vec::new();
    c.0.serialize_compressed(&mut out).unwrap();
    out
}
fn bytes_to_commitment<G: Pairing>(blob: &[u8]) -> rusqlite::Result<Commitment<G>> {
    let mut cur = Cursor::new(blob);
    let pt =
        <G::G1Affine as CanonicalDeserialize>::deserialize_compressed(&mut cur).map_err(|e| {
            rusqlite::Error::FromSqlConversionFailure(0, rusqlite::types::Type::Blob, Box::new(e))
        })?;
    Ok(Commitment(pt))
}

// EvaluationProof <-> bytes （用内部 G1Affine 的编解码）
fn proof_to_bytes<G: Pairing>(p: &EvaluationProof<G>) -> Vec<u8>
where
    G::G1Affine: CanonicalSerialize,
{
    let mut out = Vec::new();
    p.0.serialize_compressed(&mut out).unwrap();
    out
}
fn bytes_to_proof<G: Pairing>(blob: &[u8]) -> rusqlite::Result<EvaluationProof<G>>
where
    G::G1Affine: CanonicalDeserialize,
{
    let mut cur = Cursor::new(blob);
    let pt =
        <G::G1Affine as CanonicalDeserialize>::deserialize_compressed(&mut cur).map_err(|e| {
            rusqlite::Error::FromSqlConversionFailure(0, rusqlite::types::Type::Blob, Box::new(e))
        })?;
    Ok(EvaluationProof::<G>(pt))
}

/// --------------------------
/// 批量写入（π_i 可选）
/// --------------------------
pub fn save_precompute_rows<G: Pairing>(
    conn: &mut rusqlite::Connection,
    lang_commit: &[Commitment<G>],
    u_commit: &[Commitment<G>],
    pi_proof: Option<&[EvaluationProof<G>]>, // None 表示暂不写入 π_i
    vc_commit: &[Commitment<G>],
) -> rusqlite::Result<()>
where
    G::G1Affine: CanonicalSerialize, // 写 proof 时需要
{
    assert_eq!(lang_commit.len(), u_commit.len(), "len(lang) != len(u)");
    assert_eq!(lang_commit.len(), vc_commit.len(), "len(lang) != len(vc)");
    if let Some(pi) = pi_proof {
        assert_eq!(lang_commit.len(), pi.len(), "len(lang) != len(pi)");
    }

    let tx = conn.transaction()?;
    {
        let mut stmt = tx.prepare(
            r#"
            INSERT INTO precompute_leaf
                (idx, lang_commit, u_commit, pi_proof, vc_commit)
            VALUES (:idx, :lang, :u, :pi, :vc)
            ON CONFLICT(idx) DO UPDATE SET
                lang_commit = excluded.lang_commit,
                u_commit    = excluded.u_commit,
                pi_proof    = excluded.pi_proof,
                vc_commit   = excluded.vc_commit
            "#,
        )?;

        for i in 0..lang_commit.len() {
            let lang_bytes = commitment_to_bytes::<G>(&lang_commit[i]);
            let u_bytes = commitment_to_bytes::<G>(&u_commit[i]);
            let vc_bytes = commitment_to_bytes::<G>(&vc_commit[i]);

            let pi_bytes_opt: Option<Vec<u8>> = pi_proof
                .and_then(|arr| arr.get(i))
                .map(|p| proof_to_bytes::<G>(p));

            stmt.execute(rusqlite::named_params! {
                ":idx": i as i64,
                ":lang": lang_bytes,
                ":u": u_bytes,
                ":pi": pi_bytes_opt,
                ":vc": vc_bytes,
            })?;
        }
    }
    tx.commit()?;
    Ok(())
}

// 并行序列化 + 分块事务写入
pub fn save_precompute_rows_parallel_chunked<G: Pairing + Sync>(
    conn: &mut rusqlite::Connection,
    lang_commit: &[Commitment<G>],
    u_commit: &[Commitment<G>],
    pi_proof: Option<&[EvaluationProof<G>]>,
    vc_commit: &[Commitment<G>],
    idx_offset: usize,
    chunk: usize, // 例如 5_000 或 10_000
) -> rusqlite::Result<()>
where
    G::G1Affine: CanonicalSerialize + Send + Sync,
{
    let n = lang_commit.len();
    assert_eq!(n, u_commit.len(), "len(lang)!=len(u)");
    assert_eq!(n, vc_commit.len(), "len(lang)!=len(vc)");
    if let Some(pi) = pi_proof {
        assert_eq!(n, pi.len(), "len(lang)!=len(pi)");
    }
    let total_chunks = (n + chunk - 1) / chunk;
    let t0 = Instant::now();
    let mut inserted: usize = 0;
    // 分块：每块并行序列化 → 单事务写入
    for (ci, base) in (0..n).step_by(chunk).enumerate() {
        let end = (base + chunk).min(n);
        let t_chunk = Instant::now();

        // 1) 并行把 [base, end) 序列化为字节（CPU 密集，放事务外）
        let rows: Vec<RowBytes> = (base..end)
            .into_par_iter()
            .map(|i| RowBytes {
                idx: (idx_offset + i) as i64,
                lang: commitment_to_bytes::<G>(&lang_commit[i]),
                u: commitment_to_bytes::<G>(&u_commit[i]),
                pi: pi_proof.and_then(|arr| arr.get(i)).map(proof_to_bytes::<G>),
                vc: commitment_to_bytes::<G>(&vc_commit[i]),
            })
            .collect();

        // 2) 单事务批量写入（I/O）：BEGIN IMMEDIATE 抢写锁，prepare_cached 复用语句
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        {
            let mut stmt = tx.prepare_cached(
                r#"
            INSERT INTO precompute_leaf (idx, lang_commit, u_commit, pi_proof, vc_commit)
            VALUES (?1, ?2, ?3, ?4, ?5)
            ON CONFLICT(idx) DO UPDATE SET
              lang_commit = excluded.lang_commit,
              u_commit    = excluded.u_commit,
              pi_proof    = excluded.pi_proof,
              vc_commit   = excluded.vc_commit
            "#,
            )?;
            for r in &rows {
                stmt.execute(params![r.idx, &r.lang, &r.u, &r.pi, &r.vc])?;
            }
        }
        tx.commit()?;

        // 打印进度
        inserted += end - base;
        let dt_chunk = t_chunk.elapsed();
        let dt_total = t0.elapsed();
        let done = inserted as f64 / n as f64;
        let eta_opt = if inserted > 0 {
            Some(Duration::from_secs_f64(
                dt_total.as_secs_f64() * (1.0 / done - 1.0),
            ))
        } else {
            None
        };
        eprintln!(
            "[precompute] chunk {}/{} idx={}..{} rows={} | chunk={:?} total={:?} done={:.1}% ETA={}",
            ci + 1, total_chunks, idx_offset+base, idx_offset+end, end - base,
            dt_chunk, dt_total, done * 100.0,
            eta_opt.map(|d| format!("{:?}", d)).unwrap_or_else(|| "-".into()),
        );
        // 确保立刻写到 .err/.out
        let _ = io::stderr().flush();
    }
    Ok(())
}

/// --------------------------
/// 单条读取（带 π_i 的 Option）
/// --------------------------
#[derive(Debug, Clone)]
pub struct PrecomputeRow<G: Pairing> {
    pub idx: usize,
    pub lang: Commitment<G>,
    pub u: Commitment<G>,
    pub pi: Option<EvaluationProof<G>>,
    pub vc: Commitment<G>,
}

pub fn load_precompute_row<G: Pairing>(
    conn: &rusqlite::Connection,
    idx: usize,
) -> rusqlite::Result<Option<PrecomputeRow<G>>>
where
    G::G1Affine: CanonicalDeserialize, // 读 proof/commitment 时需要
{
    let mut stmt = conn.prepare(
        r#"
        SELECT lang_commit, u_commit, pi_proof, vc_commit
        FROM precompute_leaf
        WHERE idx = ?1
        "#,
    )?;

    stmt.query_row([idx as i64], |row| {
        let lang_blob: Vec<u8> = row.get(0)?;
        let u_blob: Vec<u8> = row.get(1)?;
        let pi_blob: Option<Vec<u8>> = row.get(2)?;
        let vc_blob: Vec<u8> = row.get(3)?;

        let lang = bytes_to_commitment::<G>(&lang_blob)?;
        let u = bytes_to_commitment::<G>(&u_blob)?;
        let vc = bytes_to_commitment::<G>(&vc_blob)?;
        let pi = match pi_blob {
            Some(b) => Some(bytes_to_proof::<G>(&b)?),
            None => None,
        };

        Ok(PrecomputeRow {
            idx,
            lang,
            u,
            pi,
            vc,
        })
    })
    .optional()
}

pub fn precompute_store_and_load_roundtrip<G, P>(db_path: P, height: usize)
where
    G: Pairing + Debug + Hash,
    P: AsRef<std::path::Path>,
{
    let t0 = Instant::now();
    let mut conn = create_db(db_path).expect("open/create Verilog.db failed");
    create_table_precompute(&conn).expect("create precompute_leaf table failed");

    let n = 1usize << height; //128
    let srs_n = n + 2; //1026
    eprintln!("[stage] setup SRS (n={n})");
    let (pk, pp) = VcKzg::<G>::set_up(srs_n); //这里的1026设置为2^{26}
    eprintln!("[stage] domain");
    let domain = GeneralEvaluationDomain::<G::ScalarField>::new(1 << height).unwrap();
    eprintln!("[stage] sca_inverse");
    let mut roots_tmp: Vec<_> = domain.elements().collect();
    let sca_inverse = parallel_compute_sca_inverse::<G>(&roots_tmp);
    drop(roots_tmp);
    let _ = io::stderr().flush();
    eprintln!("[stage] lang");
    roots_tmp = domain.elements().collect();
    let lang = parallel_compute_lagrange_basis::<G>(&roots_tmp);
    drop(roots_tmp);
    let _ = io::stderr().flush();

    eprintln!("[stage] L");
    let t_l = Instant::now();
    let ls_commit_vc: Vec<_> = {
        let ls = interpolate_L::<G>(&sca_inverse, &lang);
        ls.into_iter().map(|poly| pk.ck.commit(&poly)).collect()
    };
    eprintln!("[stage] L done in {:?}", t_l.elapsed());
    let _ = io::stderr().flush();
    eprintln!("[stage] U");
    let t_u = Instant::now();
    let u_commit_vc: Vec<_> = {
        let roots_for_u: Vec<_> = domain.elements().collect();
        let u_polys = parallel_interpolate_u::<G>(&roots_for_u, &sca_inverse, &lang);
        drop(roots_for_u);
        u_polys
            .into_iter()
            .map(|poly| pk.ck.commit(&poly))
            .collect()
    };
    eprintln!("[stage] U done in {:?}", t_u.elapsed());
    let _ = io::stderr().flush();

    eprintln!("[stage] polys");
    let t_p = Instant::now();

    // 临时 roots
    let roots_for_poly: Vec<_> = domain.elements().collect();

    // 临时 full_vector
    let mut full_vector = vec![G::ScalarField::zero(); n];
    for i in 0..n {
        let remapped_index = remap_vector_index_to_root_of_unity_index(i as usize, height);
        full_vector[remapped_index] = G::ScalarField::from(i as u32);
    }

    // 插值 poly 与每点多项式列表
    let (poly, polys) =
        parallel_interpolate_poly::<G>(&roots_for_poly, &full_vector, &sca_inverse, &lang);

    // 立刻释放临时量，降低峰值
    drop(full_vector);
    drop(roots_for_poly);

    // 生成 VC_i 承诺
    let polys_commit_vc: Vec<_> = polys.into_iter().map(|poly| pk.ck.commit(&poly)).collect();

    // 这时 lang / sca_inverse 已完成使命，可释放以降低后续峰值
    drop(lang);
    drop(sca_inverse);

    eprintln!("[stage] polys done in {:?}", t_p.elapsed());
    let _ = io::stderr().flush();

    eprintln!("[stage] proofs");
    let gen_block = (n / 8).max(4_096).min(8_192);
    // let gen_block = 128;
    // let tx_chunk = 64;
    let tx_chunk = 2_048;
    for base in (0..n).step_by(gen_block) {
        let end = (base + gen_block).min(n);
        let t_chunk = Instant::now();
        eprintln!("[proofs] block {}..{}", base, end);
        let _ = io::stderr().flush();
        let xks: Vec<_> = domain.elements().skip(base).take(end - base).collect();
        let pi_chunk: Vec<EvaluationProof<G>> = (0..xks.len())
            .into_par_iter()
            .map(|i| {
                let xk = xks[i];
                let (_eval, proof) = pk.ck.open(&poly, &xk);
                proof
            })
            .collect();
        save_precompute_rows_parallel_chunked::<G>(
            &mut conn,
            &ls_commit_vc[base..end],
            &u_commit_vc[base..end],
            Some(&pi_chunk),
            &polys_commit_vc[base..end],
            base,
            tx_chunk,
        )
        .expect("save_precompute_rows_parallel_chunked failed");
        eprintln!(
            "[proofs] block {}..{} done in {:?}",
            base,
            end,
            t_chunk.elapsed()
        );
        let _ = io::stderr().flush();
    }
    drop(ls_commit_vc);
    drop(u_commit_vc);
    drop(polys_commit_vc);

    eprintln!("[stage] done total={:?}", t0.elapsed());
    let _ = io::stderr().flush();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::hash::Hash;

    use crate::traits::VectorCommitmentForVerilog;
    use crate::vector::{remap_vector_index_to_root_of_unity_index, VcKzg};
    use acc_kzg::kzg::{
        compute_sca_inverse, interpolate_L, parallel_compute_lagrange_basis,
        parallel_compute_sca_inverse, parallel_interpolate_poly, parallel_interpolate_u,
    };
    use acc_kzg::{self, get_domain_size, new_vector};
    use ark_bls12_381::Bls12_381;
    use ark_ec::pairing::Pairing;
    use ark_ff::Zero;
    use ark_poly::{EvaluationDomain, GeneralEvaluationDomain};
    use std::fmt::Debug;
    use std::path::PathBuf;
    use tempfile::TempDir;

    #[test]
    fn test_store() {
        // let keep_dir = tempfile::TempDir::new().unwrap().into_path();
        // let db_path = keep_dir.join("Verilog.db");
        precompute_store_and_load_roundtrip::<Bls12_381, _>("Verilog.db", 7);
    }
}
