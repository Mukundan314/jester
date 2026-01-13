use std::simd::prelude::*;
use std::simd::{LaneCount, SupportedLaneCount};

pub struct LuaJitRng<const N: usize>([Simd<u64, N>; 4])
where
    LaneCount<N>: SupportedLaneCount;

impl<const N: usize> LuaJitRng<N>
where
    LaneCount<N>: SupportedLaneCount,
{
    #[inline]
    pub fn new(mut d: Simd<f64, N>) -> Self {
        let mut rng = Self(std::array::from_fn(|_| {
            d = d * Simd::splat(std::f64::consts::PI) + Simd::splat(std::f64::consts::E);
            debug_assert!(d.to_bits().simd_ge(Simd::splat(131072)).all());
            d.to_bits()
        }));

        // More accurate version (~8% slower); handles seeds impossible in Balatro:
        // let mut rng = Self([2, 64, 512, 131072].map(Simd::splat).map(|m| {
        //     d = d * Simd::splat(std::f64::consts::PI) + Simd::splat(std::f64::consts::E);
        //     let u = d.to_bits();
        //     u + (u.simd_lt(m).to_int().cast::<u64>() & m)
        // }));

        for _ in 0..10 {
            rng.next();
        }

        rng
    }

    #[inline]
    fn tw223_gen(z: Simd<u64, N>, k: u64, q: u64, s: u64) -> Simd<u64, N> {
        (((z << q) ^ z) >> (k - s)) ^ ((z & Simd::splat(!(!0 >> k))) << s)
    }

    #[inline]
    fn next_u64(&mut self) -> Simd<u64, N> {
        self.0[0] = Self::tw223_gen(self.0[0], 63, 31, 18);
        self.0[1] = Self::tw223_gen(self.0[1], 58, 19, 28);
        self.0[2] = Self::tw223_gen(self.0[2], 55, 24, 7);
        self.0[3] = Self::tw223_gen(self.0[3], 47, 21, 8);
        self.0[0] ^ self.0[1] ^ self.0[2] ^ self.0[3]
    }

    #[inline]
    pub fn next(&mut self) -> Simd<f64, N> {
        let exponent = Simd::splat(0x3ff << 52);
        let mantissa = self.next_u64() & Simd::splat(!0 >> 12);
        Simd::<f64, N>::from_bits(exponent | mantissa) - Simd::splat(1.0)
    }
}

#[cfg(test)]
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
    fn initial_state_nan() {
        let rng = LuaJitRng::new(Simd::from_array([-f64::NAN]));
        assert_eq!(rng.0[0], Simd::from_array([27018299235631872]));
        assert_eq!(rng.0[1], Simd::from_array([17883795769555705853]));
        assert_eq!(rng.0[2], Simd::from_array([281440633620464]));
        assert_eq!(rng.0[3], Simd::from_array([18159604546237104071]));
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
    fn next() {
        let mut rng = LuaJitRng::new(Simd::from_array([0.0]));
        assert_eq!(rng.next(), Simd::from_array([0.794206292431241]));
        assert_eq!(rng.next(), Simd::from_array([0.698852465637164]));
        assert_eq!(rng.next(), Simd::from_array([0.5901037417281034]));
        assert_eq!(rng.next(), Simd::from_array([0.7532286166836022]));
    }
}
