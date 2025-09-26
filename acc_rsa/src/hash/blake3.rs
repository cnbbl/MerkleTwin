use super::GeneralHasher;
use blake3::Hasher as Blake3_;
use std::hash::Hasher;

#[derive(Clone, Debug)]
pub struct Blake3(pub Blake3_);

impl Default for Blake3 {
    fn default() -> Self {
        // 32 bytes = 256 bits
        Self(Blake3_::new())
    }
}

impl Hasher for Blake3 {
    /// We could return a truncated hash but it's easier just to not use this fn for now.
    fn finish(&self) -> u64 {
        panic!("Don't use! Prefer finalize(self).")
    }
    fn write(&mut self, bytes: &[u8]) {
        Blake3_::update(&mut self.0, bytes);
    }
}

impl GeneralHasher for Blake3 {
    const OUTPUT_SIZE: usize = 32;

    fn finalize(&self) -> Vec<u8> {
        let res = self.0.finalize();
        res.as_bytes().to_vec()
    }
}
