//! This module wraps `blake2b_rfc` into a convenient hashing interface (`GeneralHasher`) and
//! exports the generalized `hash` function. Also exported is `hash_to_prime`, which works by
//! repeatedly `hash`ing a value together with an incrementing nonce until the output is prime.
use rug::integer::Order;
use rug::Integer;
use std::convert::TryInto;
use std::hash::{Hash, Hasher};

use crate::uint::u256;

pub mod blake2b;
pub mod blake3;
pub mod primality;

pub const INTEGER_BYTES: usize = 32;

/// Like `std::hash::Hasher`, but general over output type.
pub trait GeneralHasher: Hasher {
    const OUTPUT_SIZE: usize;

    /// Similar to `Hasher::finish`, but consumes `self`.
    fn finalize(&self) -> Vec<u8>;
}

/// Hashes `t` to a Vec<u8>
pub fn hash_to_vec<H: GeneralHasher, T: Hash + ?Sized>(hasher: &dyn Fn() -> H, t: &T) -> Vec<u8> {
    let mut h = hasher();
    t.hash(&mut h);
    h.finalize().to_vec()
}

/// Hashes `t` to an integer within range [0, 2^256).
pub fn hash_to_integer<H: GeneralHasher, T: Hash + ?Sized>(
    hasher: &dyn Fn() -> H,
    t: &T,
) -> Integer {
    Integer::from_digits(&hash_to_vec(hasher, t), Order::Lsf)
}

/// Hashes `t` to an odd prime within range [0, 2^256).
#[allow(clippy::module_name_repetitions)]
pub fn hash_to_prime<H: GeneralHasher, T: Hash + ?Sized>(hasher: &dyn Fn() -> H, t: &T) -> Integer {
    let mut hash = hash_to_vec(hasher, t);
    loop {
        // Make the candidate prime odd. This gives ~7% performance gain on a 2018 Macbook Pro.
        let mut r: [u8; 32] = hash.clone().try_into().unwrap();
        r[0] |= 1;
        let candidate_prime = u256(r);
        if primality::is_prob_prime(&candidate_prime) {
            return Integer::from(candidate_prime);
        }
        hash = hash_to_vec(hasher, &hash);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hash::blake3::Blake3;

    #[test]
    fn test_() {
        let b_1 = "boom i got ur boyfriend";
        let b_2 = "boom i got ur boyfriene";
        assert_ne!(b_1, b_2);
        let h_1 = hash_to_prime(&Blake3::default, b_1.as_bytes());
        let h_2 = hash_to_prime(&Blake3::default, b_2.as_bytes());
        assert_ne!(h_1, h_2);
        let mut digits1 = [0; 4];
        h_1.write_digits(&mut digits1, Order::Lsf);
        assert!(primality::is_prob_prime(&u256(digits1)));
        let mut digits2 = [0; 4];
        h_2.write_digits(&mut digits2, Order::Lsf);
        assert!(primality::is_prob_prime(&u256(digits2)));
    }
}
