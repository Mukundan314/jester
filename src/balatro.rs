use std::f64::consts::PI;
use std::simd::prelude::*;
use std::simd::StdFloat;

#[inline(always)]
fn round13<const N: usize>(a: Simd<f64, N>) -> Simd<f64, N> {
    let scale = Simd::splat(1e13);
    let magic = Simd::splat(1.0 / f64::EPSILON);
    (a.mul_add(scale, magic) - magic) / scale
}

#[inline(always)]
pub fn state_step<const N: usize>(seed: Simd<f64, N>) -> Simd<f64, N> {
    round13((Simd::splat(2.134453429141) + seed * Simd::splat(1.72431234)).fract())
}

#[inline(always)]
pub fn hash_step<const N: usize>(
    curr: Simd<f64, N>,
    byte: Simd<f64, N>,
    idx: Simd<f64, N>,
) -> Simd<f64, N> {
    (Simd::splat(1.1239285023) / curr * byte * Simd::splat(PI) + Simd::splat(PI) * idx).fract()
}

#[cfg(test)]
#[allow(unused_imports, unused_macros)]  // TODO: find a more elegant way
mod tests {
    use super::*;

    macro_rules! check {
        ($func:ident, ($($input:expr),+), $expected:expr) => {
            assert_eq!(
                $func($(Simd::from_array($input)),+),
                Simd::from_array($expected),
                "{}{}",
                stringify!($func),
                stringify!(($($input),+)),
            );
        }
    }

    #[test]
    fn round13_preserves_zero() {
        check!(round13, ([0.0]), [0.0]);
    }

    #[test]
    fn round13_ties_to_even() {
        check!(round13, ([0.50006103515625]), [0.5000610351562]);
        check!(round13, ([0.25018310546875]), [0.2501831054688]);
    }

    #[test]
    fn round13_almost_midpoint() {
        check!(round13, ([0.46326549292824999]), [0.4632654929282]);
        check!(round13, ([0.46326549292825003]), [0.4632654929283]);
    }

    #[test]
    fn state_step_works() {
        check!(state_step, ([0.0]), [0.134453429141]);
        check!(state_step, ([1.0]), [0.858765769141]);
        check!(state_step, ([0.5019662335995346]), [0.0]);
        check!(state_step, ([0.5019662335995246]), [1.0]);
    }

    #[test]
    fn hash_step_works() {
        check!(hash_step, ([1.0], [65.0], [8.0]), [0.6429004177992113]);
        check!(hash_step, ([0.7718882058993789], [97.0], [2.0]), [0.0]);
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
