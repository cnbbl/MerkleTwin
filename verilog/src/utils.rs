use std::cmp::Ordering;
use std::collections::BTreeSet;

use ark_ff::{BigInteger, PrimeField};
use smtree::traits::Rand;

pub fn cmp_vector(a: &Vec<u8>, b: &Vec<u8>) -> Ordering {
    match a.len().cmp(&b.len()) {
        Ordering::Greater => Ordering::Less,
        Ordering::Less => Ordering::Greater,
        Ordering::Equal => {
            for i in 0..a.len() {
                match a[i].cmp(&b[i]) {
                    Ordering::Greater => {
                        return Ordering::Greater;
                    }
                    Ordering::Less => {
                        return Ordering::Less;
                    }
                    Ordering::Equal => {
                        continue;
                    }
                }
            }
            Ordering::Equal
        }
    }
}
pub fn generate_sorted_values<V: Default + Clone + Rand + Ord>(leaf_num: usize) -> Vec<V> {
    let mut list: Vec<V> = Vec::new();
    let mut set: BTreeSet<V> = BTreeSet::new();
    for _i in 0..leaf_num {
        loop {
            let mut value = V::default();
            value.randomize();
            if !set.contains(&value) {
                set.insert(value);
                break;
            }
        }
    }
    for value in set {
        list.push(value);
    }
    list
}

pub fn get_smaller_hash(hash: &Vec<u8>) -> Option<Vec<u8>> {
    let mut res = hash.clone();
    for i in (0..hash.len()).rev() {
        if res[i] != 0 {
            res[i] -= 1;
            return Some(res);
        }
        res[i] = u8::MAX;
    }
    None
}

pub fn get_larger_hash(hash: &Vec<u8>) -> Option<Vec<u8>> {
    let mut res = hash.clone();
    for i in (0..hash.len()).rev() {
        if res[i] != u8::MAX {
            res[i] += 1;
            return Some(res);
        }
        res[i] = 0;
    }
    None
}

// 将scalarFied转换为usize
pub fn try_from_field_to_usize<F: PrimeField>(x: F) -> Option<usize> {
    // 小端字节；需要把 BigInteger trait 带进作用域
    let bytes = x.into_bigint().to_bytes_le();

    #[cfg(target_pointer_width = "64")]
    {
        if bytes.len() <= 8 || bytes[8..].iter().all(|&b| b == 0) {
            let mut arr = [0u8; 8];
            let take = bytes.len().min(8);
            arr[..take].copy_from_slice(&bytes[..take]);
            Some(u64::from_le_bytes(arr) as usize)
        } else {
            None
        }
    }

    #[cfg(target_pointer_width = "32")]
    {
        if bytes.len() <= 4 || bytes[4..].iter().all(|&b| b == 0) {
            let mut arr = [0u8; 4];
            let take = bytes.len().min(4);
            arr[..take].copy_from_slice(&bytes[..take]);
            Some(u32::from_le_bytes(arr) as usize)
        } else {
            None
        }
    }
}
