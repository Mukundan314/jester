use std::iter::FusedIterator;
use std::simd::Simd;

use crate::balatro::state_step;

#[derive(Clone, Copy, Debug)]
pub struct Source<const N: usize> {
    pub state: Simd<f64, N>,
    pub seed_hash: Simd<f64, N>,
}

impl<const N: usize> Iterator for Source<N> {
    type Item = Simd<f64, N>;

    #[inline(always)]
    fn next(&mut self) -> Option<Self::Item> {
        self.state = state_step(self.state);
        Some((self.state + self.seed_hash) * Simd::splat(0.5))
    }

    #[inline(always)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (usize::MAX, None)
    }
}

impl<const N: usize> FusedIterator for Source<N> {}
