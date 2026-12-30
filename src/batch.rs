use std::simd::Simd;

use crate::balatro::hash_step;
use crate::source::Source;

/// Per-lane seed partial hashes for the key lengths requested by the kernel.
pub struct Batch<'a, const N: usize> {
    pub(crate) prefix_lengths: &'static [usize],
    pub(crate) partial_hashes: &'a [Simd<f64, N>],
}

impl<const N: usize> Batch<'_, N> {
    /// Hash after processing only the seed bytes, with indices shifted by
    /// the length of the key that will be prepended.
    #[inline(always)]
    pub fn partial_hash(&self, key_len: usize) -> Option<Simd<f64, N>> {
        self.prefix_lengths
            .iter()
            .position(|&len| len == key_len)
            .map(|i| self.partial_hashes[i])
    }

    /// Get the hash of `key || seed`, if the kernel requested this key length.
    #[inline(always)]
    pub fn hash(&self, key: &[u8]) -> Option<Simd<f64, N>> {
        Some(
            key.iter()
                .enumerate()
                .rfold(self.partial_hash(key.len())?, |acc, (idx, &byte)| {
                    hash_step(acc, Simd::splat(byte as f64), Simd::splat((idx + 1) as f64))
                }),
        )
    }

    /// Construct a pseudorandom source for the key, requiring both its length
    /// and length zero in [`crate::search::Kernel::PREFIX_LENGTHS`].
    #[inline(always)]
    pub fn source(&self, key: &[u8]) -> Option<Source<N>> {
        Some(Source {
            hash: self.partial_hash(0)?,
            state: self.hash(key)?,
        })
    }
}
