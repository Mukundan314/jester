use std::f64::consts::{E, PI};
use std::simd::prelude::*;

/// LuaJIT's pseudorandom number generator with separate state for each SIMD lane.
#[derive(Copy, Clone)]
pub struct LuaJitRng<const N: usize>([Simd<u64, N>; 4]);

impl<const N: usize> LuaJitRng<N> {
    /// Creates a warmed-up RNG from one seed in `[0.0, 1.0]` per SIMD lane.
    #[inline(always)]
    pub fn new(mut d: Simd<f64, N>) -> Self {
        let mut rng = Self(std::array::from_fn(|_| {
            d = d * Simd::splat(PI) + Simd::splat(E);
            debug_assert!(d.to_bits().simd_ge(Simd::splat(131072)).all());
            d.to_bits()
        }));

        // Use this block instead if negative seeds are allowed, as they can
        // yield bit patterns below the thresholds.
        //
        // let mut rng = Self([2, 64, 512, 131072].map(Simd::splat).map(|m| {
        //     d = d * Simd::splat(PI) + Simd::splat(E);
        //     let u = d.to_bits();
        //     u + (u.simd_lt(m).to_simd().cast::<u64>() & m)
        // }));

        rng.warmup();

        rng
    }

    /// Applies the combined state transition for 10 warmup rounds.
    #[inline(always)]
    fn warmup(&mut self) {
        self.0[0] = {
            let z = self.0[0] & Simd::splat(u64::MAX << 1);
            let z = z ^ (z << 31);
            let a = z ^ (z >> 2);
            (a >> 9) ^ (a >> 41) ^ (z >> 10) ^ (z << 21) ^ (z << 53) ^ (z << 54)
        };

        self.0[1] = {
            let z = self.0[1] & Simd::splat(u64::MAX << 6);
            let z = z ^ (z << 19);
            let a = z ^ (z >> 2);
            (a >> 10) ^ (a >> 49) ^ (z >> 50) ^ (z << 8) ^ (z << 27) ^ (z << 48)
        };

        self.0[2] = {
            let z = self.0[2] & Simd::splat(u64::MAX << 9);
            let z = z ^ (z << 24);
            (z >> 47) ^ (z >> 40) ^ (z >> 16) ^ (z << 15)
        };

        self.0[3] = {
            let z = self.0[3] & Simd::splat(u64::MAX << 17);
            let z = z ^ (z << 21);
            (z >> 61) ^ (z >> 45) ^ (z >> 19) ^ (z >> 14) ^ (z << 7) ^ (z << 33)
        };
    }

    #[inline(always)]
    fn tw223_gen(z: Simd<u64, N>, k: u64, q: u64, s: u64) -> Simd<u64, N> {
        (((z << q) ^ z) >> (k - s)) ^ ((z & Simd::splat(!(!0 >> k))) << s)
    }

    #[inline(always)]
    fn next_u64(&mut self) -> Simd<u64, N> {
        self.0[0] = Self::tw223_gen(self.0[0], 63, 31, 18);
        self.0[1] = Self::tw223_gen(self.0[1], 58, 19, 28);
        self.0[2] = Self::tw223_gen(self.0[2], 55, 24, 7);
        self.0[3] = Self::tw223_gen(self.0[3], 47, 21, 8);
        self.0[0] ^ self.0[1] ^ self.0[2] ^ self.0[3]
    }

    /// Returns the next pseudorandom `f64` in `[0.0, 1.0)` for each SIMD lane.
    #[inline(always)]
    pub fn random(&mut self) -> Simd<f64, N> {
        let exponent = Simd::splat(0x3ff << 52);
        let mantissa = self.next_u64() & Simd::splat(!0 >> 12);
        Simd::<f64, N>::from_bits(exponent | mantissa) - Simd::splat(1.0)
    }
}

#[cfg(test)]
#[allow(unused_imports, unused_macros)] // The benchmark target also builds this module.
mod tests {
    use super::*;

    #[test]
    fn initial_state_zero() {
        let rng = LuaJitRng::new(Simd::from_array([0.0]));
        assert_eq!(rng.0[0], Simd::from_array([11588456006894771084]));
        assert_eq!(rng.0[1], Simd::from_array([8523670790150465103]));
        assert_eq!(rng.0[2], Simd::from_array([5846242980159741610]));
        assert_eq!(rng.0[3], Simd::from_array([3037422542655043879]));
    }

    #[test]
    fn warmup_basis() {
        let zero_state = [Simd::from_array([0]); 4];

        for word in 0..zero_state.len() {
            for bit in 0..u64::BITS {
                let mut actual = LuaJitRng(zero_state);
                actual.0[word] = Simd::splat(1 << bit);

                let mut expected = actual;
                for _ in 0..10 {
                    expected.next_u64();
                }

                actual.warmup();
                assert_eq!(actual.0, expected.0, "state word {word}, bit {bit}");
            }
        }
    }

    #[test]
    fn next_u64() {
        let mut rng = LuaJitRng::new(Simd::from_array([0.0]));
        assert_eq!(rng.next_u64(), Simd::from_array([12582130546408443968]));
        assert_eq!(rng.next_u64(), Simd::from_array([8825699021722632148]));
        assert_eq!(rng.next_u64(), Simd::from_array([6019466693158339278]));
        assert_eq!(rng.next_u64(), Simd::from_array([9600563046043948041]));
    }

    #[test]
    fn random() {
        let mut rng = LuaJitRng::new(Simd::from_array([0.0]));
        assert_eq!(rng.random(), Simd::from_array([0.794206292431241]));
        assert_eq!(rng.random(), Simd::from_array([0.698852465637164]));
        assert_eq!(rng.random(), Simd::from_array([0.5901037417281034]));
        assert_eq!(rng.random(), Simd::from_array([0.7532286166836022]));
    }
}

#[cfg(test)]
mod benchmarks {
    use super::*;
    use divan::black_box;
    use divan::counter::ItemsCount;

    #[divan::bench(name = "LuaJitRng::new", counters = [ItemsCount::new(8_usize)])]
    fn bench_luajit_rng_new() -> LuaJitRng<8> {
        LuaJitRng::new(black_box(Simd::splat(1.0)))
    }

    #[divan::bench(name = "LuaJitRng::random", counters = [ItemsCount::new(8_usize)])]
    fn bench_luajit_rng_random(bencher: divan::Bencher) {
        let mut rng = LuaJitRng::<8>::new(black_box(Simd::splat(1.0)));
        bencher.bench_local(|| rng.random());
    }
}
