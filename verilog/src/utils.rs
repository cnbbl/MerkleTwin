use std::cmp::Ordering;
use std::collections::BTreeSet;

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
