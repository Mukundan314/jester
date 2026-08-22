use std::f64::consts::{E, PI};
use std::simd::prelude::*;

#[derive(Copy, Clone)]
pub struct LuaJitRng<const N: usize>([Simd<u64, N>; 4]);

impl<const N: usize> LuaJitRng<N> {
    #[inline]
    pub fn new(mut d: Simd<f64, N>) -> Self {
        let mut rng = Self(std::array::from_fn(|_| {
            d = d * Simd::splat(PI) + Simd::splat(E);
            debug_assert!(d.to_bits().simd_ge(Simd::splat(131072)).all());
            d.to_bits()
        }));

        // More accurate version (~10% slower); handles seeds impossible in Balatro:
        // let mut rng = Self([2, 64, 512, 131072].map(Simd::splat).map(|m| {
        //     d = d * Simd::splat(PI) + Simd::splat(E);
        //     let u = d.to_bits();
        //     u + (u.simd_lt(m).to_simd().cast::<u64>() & m)
        // }));

        // Performs the 10 warmup rounds; ~50% faster than a naive loop
        rng.0[0] = ((rng.0[0] & Simd::splat(0x00000001fffffffe)) << 20)
            ^ ((rng.0[0] & Simd::splat(0x00000001fffffffe)) << 22)
            ^ ((rng.0[0] & Simd::splat(0x0000000000000ffe)) << 52)
            ^ ((rng.0[0] & Simd::splat(0x00000000000007fe)) << 53)
            ^ ((rng.0[0] & Simd::splat(0x00000000000003fe)) << 54)
            ^ (rng.0[0] >> 9)
            ^ (rng.0[0] >> 11)
            ^ ((rng.0[0] & Simd::splat(0x00000001fffff000)) >> 12)
            ^ ((rng.0[0] & Simd::splat(0xfffffffe00000000)) >> 10)
            ^ ((rng.0[0] & Simd::splat(0x000007fe00000000)) << 21)
            ^ (rng.0[0] >> 41)
            ^ (rng.0[0] >> 43);

        rng.0[1] = ((rng.0[1] & Simd::splat(0x00001fffffffffc0)) << 7)
            ^ ((rng.0[1] & Simd::splat(0x00ffffffffffffc0)) << 8)
            ^ ((rng.0[1] & Simd::splat(0x00001fffffffffc0)) << 9)
            ^ ((rng.0[1] & Simd::splat(0x000000000003ffc0)) << 46)
            ^ ((rng.0[1] & Simd::splat(0x000000000000ffc0)) << 48)
            ^ (rng.0[1] >> 10)
            ^ (rng.0[1] >> 12)
            ^ ((rng.0[1] & Simd::splat(0x00001fffc0000000)) >> 30)
            ^ ((rng.0[1] & Simd::splat(0x00001fff80000000)) >> 31)
            ^ ((rng.0[1] & Simd::splat(0x00001fff00000000)) >> 32)
            ^ (rng.0[1] >> 49)
            ^ (rng.0[1] >> 50)
            ^ (rng.0[1] >> 51);

        rng.0[2] = ((rng.0[2] & Simd::splat(0x000000fffffffe00)) << 8)
            ^ ((rng.0[2] & Simd::splat(0x0001fffffffffe00)) << 15)
            ^ ((rng.0[2] & Simd::splat(0x0000000001fffe00)) << 39)
            ^ ((rng.0[2] & Simd::splat(0x000000ffff800000)) >> 23)
            ^ (rng.0[2] >> 40)
            ^ ((rng.0[2] & Simd::splat(0xffffff0000000000)) >> 16)
            ^ (rng.0[2] >> 47);

        rng.0[3] = ((rng.0[3] & Simd::splat(0xfffffffffffe0000)) >> 14)
            ^ ((rng.0[3] & Simd::splat(0x000007fffffe0000)) << 2)
            ^ ((rng.0[3] & Simd::splat(0x0000000ffffe0000)) << 28)
            ^ ((rng.0[3] & Simd::splat(0x000000007ffe0000)) << 33)
            ^ (rng.0[3] >> 19)
            ^ ((rng.0[3] & Simd::splat(0x000007ffff000000)) >> 24)
            ^ ((rng.0[3] & Simd::splat(0x0000070000000000)) >> 40)
            ^ ((rng.0[3] & Simd::splat(0x01fff80000000000)) << 7)
            ^ (rng.0[3] >> 45)
            ^ (rng.0[3] >> 61);

        rng
    }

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

    #[inline]
    pub fn random(&mut self) -> Simd<f64, N> {
        let exponent = Simd::splat(0x3ff << 52);
        let mantissa = self.next_u64() & Simd::splat(!0 >> 12);
        Simd::<f64, N>::from_bits(exponent | mantissa) - Simd::splat(1.0)
    }
}

#[cfg(test)]
#[allow(unused_imports, unused_macros)]  // TODO: find a more elegant way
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
