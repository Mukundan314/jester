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

    /// Extracts an independent scalar RNG at the current state of a lane.
    #[inline(always)]
    pub fn lane(&self, lane: usize) -> LuaJitRng<1> {
        LuaJitRng(std::array::from_fn(|i| Simd::from_array([self.0[i][lane]])))
    }

    /// Advances the state by 11 steps.
    #[inline(always)]
    fn warmup(&mut self) {
        self.0[0] = {
            let z = self.0[0] & Simd::splat(u64::MAX << 1);
            let t = z ^ (z << 31);
            let a = t ^ (t >> 2);
            (t >> 57) ^ (a >> 54) ^ (a >> 23) ^ (t << 7) ^ (z << 8) ^ (t << 9)
        };

        self.0[1] = {
            let z = self.0[1] & Simd::splat(u64::MAX << 6);
            let t = z ^ (z << 19);
            let a = t ^ (t >> 2);
            let b = a ^ (t >> 1);
            (b >> 60) ^ (a >> 40) ^ (b >> 21) ^ (a << 18) ^ (z << 36)
        };

        self.0[2] = {
            let z = self.0[2] & Simd::splat(u64::MAX << 9);
            let t = z ^ (z << 24);
            (t >> 40) ^ (t >> 33) ^ (t >> 9) ^ (t << 22)
        };

        self.0[3] = {
            let z = self.0[3] & Simd::splat(u64::MAX << 17);
            let t = z ^ (z << 21);
            let a = t ^ (t >> 5);
            let b = a ^ (t >> 10);
            (b >> 53) ^ (t >> 37) ^ (a >> 6) ^ (t << 15) ^ (z << 41)
        };
    }

    #[inline(always)]
    fn tw223_gen(z: Simd<u64, N>, k: u64, q: u64, s: u64) -> Simd<u64, N> {
        (((z << q) ^ z) >> (k - s)) ^ ((z & Simd::splat(!(!0 >> k))) << s)
    }

    #[inline(always)]
    fn advance(&mut self) {
        self.0[0] = Self::tw223_gen(self.0[0], 63, 31, 18);
        self.0[1] = Self::tw223_gen(self.0[1], 58, 19, 28);
        self.0[2] = Self::tw223_gen(self.0[2], 55, 24, 7);
        self.0[3] = Self::tw223_gen(self.0[3], 47, 21, 8);
    }

    #[inline(always)]
    fn peek_u64(&self) -> Simd<u64, N> {
        self.0[0] ^ self.0[1] ^ self.0[2] ^ self.0[3]
    }

    /// Returns the next pseudorandom value without advancing the RNG.
    #[inline(always)]
    pub fn peek(&self) -> Simd<f64, N> {
        let exponent = Simd::splat(0x3ff << 52);
        let mantissa = self.peek_u64() & Simd::splat(!0 >> 12);
        Simd::<f64, N>::from_bits(exponent | mantissa) - Simd::splat(1.0)
    }

    /// Returns the next pseudorandom `f64` in `[0.0, 1.0)` for each SIMD lane.
    #[inline(always)]
    pub fn random(&mut self) -> Simd<f64, N> {
        let result = self.peek();
        self.advance();
        result
    }
}

#[cfg(test)]
#[allow(unused_imports, unused_macros)] // The benchmark target also builds this module.
mod tests {
    use super::*;

    #[test]
    fn initial_state_zero() {
        let rng = LuaJitRng::new(Simd::from_array([0.0]));
        assert_eq!(rng.0[0], Simd::from_array([15950668860201446978]));
        assert_eq!(rng.0[1], Simd::from_array([14255206071112240357]));
        assert_eq!(rng.0[2], Simd::from_array([10449338512064861477]));
        assert_eq!(rng.0[3], Simd::from_array([2816919823890065346]));
    }

    #[test]
    fn warmup_basis() {
        let zero_state = [Simd::from_array([0]); 4];

        for word in 0..zero_state.len() {
            for bit in 0..u64::BITS {
                let mut actual = LuaJitRng(zero_state);
                actual.0[word] = Simd::splat(1 << bit);

                let mut expected = actual;
                for _ in 0..11 {
                    expected.advance();
                }

                actual.warmup();
                assert_eq!(actual.0, expected.0, "state word {word}, bit {bit}");
            }
        }
    }

    #[test]
    fn peek() {
        let mut rng = LuaJitRng::new(Simd::from_array([0.0]));
        for _ in 0..10 {
            let next = rng.peek();
            assert_eq!(rng.peek(), next);
            assert_eq!(rng.random(), next);
        }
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

    #[divan::bench(name = "LuaJitRng::new().random()", counters = [ItemsCount::new(8_usize)])]
    fn bench_luajit_rng_new_random() -> Simd<f64, 8> {
        LuaJitRng::new(black_box(Simd::splat(1.0))).random()
    }
}
