use std::f64::consts::PI;
use std::simd::StdFloat;
use std::simd::prelude::*;

/// Rounds each lane in `[0.0, 1.0]` to 13 decimal places, with ties to even.
#[inline(always)]
fn round13<const N: usize>(a: Simd<f64, N>) -> Simd<f64, N> {
    const SCALE: f64 = 1e13;
    let scale = Simd::splat(SCALE);
    let magic = Simd::splat(1.0 / f64::EPSILON);
    let n = a.mul_add(scale, magic) - magic;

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

/// Advances Balatro's `pseudoseed` state by one step in each SIMD lane.
#[inline(always)]
pub fn state_step<const N: usize>(seed: Simd<f64, N>) -> Simd<f64, N> {
    round13((Simd::splat(2.134453429141) + seed * Simd::splat(1.72431234)).fract())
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
    fn round13_extremes() {
        assert_case!(round13(0.0) => 0.0);
        assert_case!(round13(1.0) => 1.0);
    }

    #[test]
    fn round13_reciprocal_correction() {
        // Plain multiplication rounds 3 * 1e-13 up by one ulp.
        assert_case!(round13(3e-13) => 3e-13);
        // Just below and above binary midpoints, respectively.
        assert_case!(round13(0.5000595955762) => 0.5000595955762);
        assert_case!(round13(0.5000624747363) => 0.5000624747363);
    }

    #[test]
    fn round13_midpoints() {
        // Test the odd multiples of 1 / 2^14. These are the midpoints that f64
        // can represent exactly.

        let denominator = 1 << 14;
        for n in (1..denominator).step_by(2) {
            let midpoint = n as f64 / denominator as f64;
            let lower = n * 5_u64.pow(13) / 2;
            let expected = (lower + lower % 2) as f64 / 1e13;
            assert_case!(round13(midpoint) => expected);
        }
    }

    #[test]
    fn round13_near_midpoints() {
        // Below midpoint that round down and up, respectively.
        assert_case!(round13(0.00000026237625) => 0.0000002623762);
        assert_case!(round13(0.00000000080395) => 0.0000000008039);
        // Above midpoint that round down and up, respectively.
        assert_case!(round13(0.00000000000045) => 0.0000000000005);
        assert_case!(round13(0.00000002599135) => 0.0000000259914);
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
