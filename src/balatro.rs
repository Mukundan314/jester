use std::f64::consts::PI;
use std::simd::StdFloat;
use std::simd::prelude::*;

/// Rounds the fractional part of each lane in `[2.0, 4.0)` to 13 decimal
/// places, with ties to even.
#[inline(always)]
fn round13_fract<const N: usize>(a: Simd<f64, N>) -> Simd<f64, N> {
    const SCALE: f64 = 1e13;
    let scale = Simd::splat(SCALE);
    const MAGIC: f64 = 1.0 / f64::EPSILON;

    // In [2, 4), bit 51 is the units bit. Setting it gives 3 + a.fract()
    // and preserves NaNs. Cancel the 3 inside the FMA so the only rounding
    // is to the nearest integer at 2^52.
    let shifted = Simd::from_bits(a.to_bits() | Simd::splat(1 << 51));
    let bias = Simd::splat(MAGIC - 3.0 * SCALE);
    let n = shifted.mul_add(scale, bias) - Simd::splat(MAGIC);

    // Try --features round13-div on CPUs with fast vector division.
    if cfg!(feature = "round13-div") {
        return n / scale;
    }

    // Brisebarre & Muller, Algorithm 1. For integral n, n / 10^13 stays
    // at least 1/(2*5^13) ulp from a midpoint. The correction error is < 2^-51 ulp.
    const HI: f64 = 1.0 / SCALE;
    const LO: f64 = (-HI).mul_add(SCALE, 1.0) / SCALE;
    n.mul_add(Simd::splat(HI), n * Simd::splat(LO))
}

/// Advances Balatro's `pseudoseed` state by one step for seeds in `[0.0, 1.0]`.
#[inline(always)]
pub fn state_step<const N: usize>(seed: Simd<f64, N>) -> Simd<f64, N> {
    round13_fract(Simd::splat(2.134453429141) + seed * Simd::splat(1.72431234))
}

/// Advances Balatro's `pseudohash` by one byte in each SIMD lane.
///
/// Start with `curr = 1.0` in each lane and process the input bytes from last
/// to first. Pass the byte value and its original one-based position as `f64`
/// values, so `idx` counts down from the input length to `1`. Use the returned
/// value as `curr` for the next byte. The final value is the hash.
#[inline(always)]
pub fn hash_step<const N: usize>(
    curr: Simd<f64, N>,
    byte: Simd<f64, N>,
    idx: Simd<f64, N>,
) -> Simd<f64, N> {
    (Simd::splat(1.1239285023) / curr * byte * Simd::splat(PI) + Simd::splat(PI) * idx).fract()
}

#[cfg(test)]
#[allow(unused_imports, unused_macros)] // The benchmark target also builds this module.
mod tests {
    use super::*;

    macro_rules! assert_case {
        ($function:ident($($input:expr),+ $(,)?) => $expected:expr) => {{
            let mut inputs = Vec::new();
            let mut to_lane = |input| {
                inputs.push(input);
                Simd::from_array([input])
            };

            assert_eq!(
                $function($(to_lane($input)),+)[0],
                $expected,
                "{}({})",
                stringify!($function),
                format!("{inputs:?}").trim_matches(['[', ']']),
            );
        }};
    }

    #[test]
    fn round13_fract_extremes() {
        assert_case!(round13_fract(2.0) => 0.0);
        assert_case!(round13_fract(3.0_f64.next_down()) => 1.0);
        assert_case!(round13_fract(3.0) => 0.0);
        assert_case!(round13_fract(4.0_f64.next_down()) => 1.0);
        assert!(round13_fract(Simd::from_array([f64::NAN]))[0].is_nan());
    }

    #[test]
    fn round13_fract_reciprocal_correction() {
        // Plain multiplication rounds 3 * 1e-13 up by one ulp.
        assert_case!(round13_fract(2.0000000000003) => 3e-13);
        // Just below and above binary midpoints, respectively.
        assert_case!(round13_fract(2.5000595955762) => 0.5000595955762);
        assert_case!(round13_fract(3.5000624747363) => 0.5000624747363);
    }

    #[test]
    fn round13_fract_midpoints() {
        // Test the odd multiples of 1 / 2^14. These are the midpoints that f64
        // can represent exactly.

        let denominator = 1 << 14;
        for n in (1..denominator).step_by(2) {
            let midpoint = n as f64 / denominator as f64;
            let lower = n * 5_u64.pow(13) / 2;
            let expected = (lower + lower % 2) as f64 / 1e13;
            assert_case!(round13_fract(2.0 + midpoint) => expected);
            assert_case!(round13_fract(3.0 + midpoint) => expected);
        }
    }

    #[test]
    fn round13_fract_near_midpoints() {
        // Just below a midpoint, rounding to even and odd respectively.
        assert_case!(round13_fract(2.50000000000085) => 0.5000000000008);
        assert_case!(round13_fract(3.50000000000195) => 0.5000000000019);
        // Just above a midpoint, rounding to odd and even respectively.
        assert_case!(round13_fract(2.50000000000025) => 0.5000000000003);
        assert_case!(round13_fract(3.50000000000135) => 0.5000000000014);
    }

    #[test]
    fn state_step_works() {
        assert_case!(state_step(0.0) => 0.134453429141);
        assert_case!(state_step(1.0) => 0.858765769141);
        assert_case!(state_step(0.5019662335995346) => 0.0);
        assert_case!(state_step(0.5019662335995246) => 1.0);
    }

    #[test]
    fn hash_step_works() {
        assert_case!(hash_step(1.0, 65.0, 8.0) => 0.6429004177992113);
        assert_case!(hash_step(0.7718882058993789, 97.0, 2.0) => 0.0);
    }
}

#[cfg(test)]
mod benchmarks {
    use super::*;
    use divan::black_box;
    use divan::counter::ItemsCount;

    #[divan::bench(name = "state_step", counters = [ItemsCount::new(8_usize)])]
    fn bench_state_step() -> Simd<f64, 8> {
        state_step(black_box(Simd::splat(1.0)))
    }

    #[divan::bench(name = "hash_step", counters = [ItemsCount::new(8_usize)])]
    fn bench_hash_step() -> Simd<f64, 8> {
        hash_step(
            black_box(Simd::splat(1.0)),
            black_box(Simd::splat(1.0)),
            black_box(Simd::splat(1.0)),
        )
    }
}
