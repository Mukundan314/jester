use std::simd::prelude::*;

use crate::balatro::hash_step;
pub use crate::batch::Batch;
pub use crate::seed_range::SeedRange;

/// A SIMD predicate over independent seeds, with `P` required prefix lengths.
pub trait Kernel<const P: usize> {
    /// Key lengths for which the seed partial hash must be available. Include
    /// `0` when using [`Batch::source`] or hashing the unprefixed seed.
    const PREFIX_LENGTHS: [usize; P];

    /// Return the mask of matching lanes. Padding lanes at range boundaries
    /// are never emitted, regardless of the result of the kernel.
    fn filter<const N: usize>(&self, batch: Batch<'_, N>) -> Mask<i64, N>;
}

/// Search a [SeedRange] using the kernel, passing each match to the sink.
///
/// The supplied range must lie within the seed space. Match order is
/// unspecified. All hash values use the exact evaluation order of [hash_step].
///
/// The search is single-threaded. `N` is the batch width (not a thread count);
/// the sink borrows each matched seed for the duration of the call.
/// Seed lengths must be at least one.
pub fn search<const N: usize, const P: usize, K: Kernel<P>>(
    range: SeedRange<'_>,
    kernel: &K,
    mut sink: impl FnMut(&[u8]),
) {
    assert!(N > 0, "a search requires at least one SIMD lane");

    let SeedRange { charset, len, .. } = range;
    let indices = &range.range;

    if indices.is_empty() {
        return;
    }

    if len == 1 {
        for chunk in charset[indices.start as usize..indices.end as usize].chunks(N) {
            let bytes = Simd::<u8, N>::load_or_default(chunk).cast::<f64>();
            let hashes = K::PREFIX_LENGTHS
                .map(|prefix| hash_step(Simd::splat(1.0), bytes, Simd::splat((prefix + 1) as f64)));
            let mask = kernel.filter(Batch {
                prefix_lengths: &K::PREFIX_LENGTHS,
                partial_hashes: &hashes,
            });

            for (byte, matched) in chunk.iter().zip(mask.to_array()) {
                if matched {
                    sink(std::slice::from_ref(byte));
                }
            }
        }
        return;
    }

    let radix = charset.len() as u64;
    let block = radix * radix;

    for group in (indices.start / block..indices.end.div_ceil(block)).step_by(N) {
        // Each lane represents a different seed[2..] suffix. Hash it once,
        // then reuse it for every choice of the first two bytes.
        let mut high_hashes = [Simd::<f64, N>::splat(1.0); P];
        let mut suffix_indices: [_; N] = std::array::from_fn(|lane| group + lane as u64);

        for pos in (3..=len).rev() {
            let bytes = Simd::from_array(suffix_indices.each_mut().map(|index| {
                let byte = charset[(*index % radix) as usize];
                *index /= radix;
                byte as f64
            }));

            high_hashes = std::array::from_fn(|i| {
                hash_step(
                    high_hashes[i],
                    bytes,
                    Simd::splat((K::PREFIX_LENGTHS[i] + pos) as f64),
                )
            });
        }

        // The base index identifies lane zero of the current batch.
        let mut base_index = group * block;

        for &second in charset {
            let suffix_hashes: [_; P] = std::array::from_fn(|i| {
                hash_step(
                    high_hashes[i],
                    Simd::splat(second as f64),
                    Simd::splat((K::PREFIX_LENGTHS[i] + 2) as f64),
                )
            });

            for &first in charset {
                let hashes: [_; P] = std::array::from_fn(|i| {
                    hash_step(
                        suffix_hashes[i],
                        Simd::splat(first as f64),
                        Simd::splat((K::PREFIX_LENGTHS[i] + 1) as f64),
                    )
                });

                let mask = kernel.filter(Batch {
                    prefix_lengths: &K::PREFIX_LENGTHS,
                    partial_hashes: &hashes,
                });

                if mask.any() {
                    for (lane, yes) in mask.to_array().into_iter().enumerate() {
                        if !yes {
                            continue;
                        }

                        let index = base_index + lane as u64 * block;
                        if let Some(seed) = range.nth(index.wrapping_sub(indices.start)) {
                            sink(&seed);
                        }
                    }
                }

                base_index += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    struct Accept;

    impl Kernel<0> for Accept {
        const PREFIX_LENGTHS: [usize; 0] = [];

        fn filter<const N: usize>(&self, batch: Batch<'_, N>) -> Mask<i64, N> {
            assert!(batch.partial_hash(0).is_none());
            Mask::splat(true)
        }
    }

    fn reference_hash(seed: &[u8], prefix_len: usize) -> u64 {
        let value =
            seed.iter()
                .enumerate()
                .rev()
                .fold(Simd::<f64, 1>::splat(1.0), |acc, (idx, &byte)| {
                    hash_step(
                        acc,
                        Simd::splat(byte as f64),
                        Simd::splat((idx + 1 + prefix_len) as f64),
                    )
                })[0];

        if value.is_nan() {
            f64::NAN.to_bits()
        } else {
            value.to_bits()
        }
    }

    struct CheckHashes(HashSet<[u64; 5]>);

    impl Kernel<5> for CheckHashes {
        const PREFIX_LENGTHS: [usize; 5] = [0, 1, 2, 7, 23];

        fn filter<const N: usize>(&self, batch: Batch<'_, N>) -> Mask<i64, N> {
            let values: [Simd<f64, N>; 5] =
                std::array::from_fn(|i| batch.partial_hash(Self::PREFIX_LENGTHS[i]).unwrap());
            assert_eq!(batch.hash(b"").unwrap().to_bits(), values[0].to_bits());
            let source = batch.source(b"x").unwrap();
            assert_eq!(source.hash.to_bits(), values[0].to_bits());
            let expected = hash_step(values[1], Simd::splat(b'x' as f64), Simd::splat(1.0));
            assert_eq!(source.state.is_nan(), expected.is_nan());
            assert!((source.state.simd_eq(expected) | expected.is_nan()).all());
            assert!(batch.hash(b"xxx").is_none());

            Mask::from_array(std::array::from_fn(|lane| {
                let bits = std::array::from_fn(|i| {
                    let value = values[i][lane];
                    if value.is_nan() {
                        f64::NAN.to_bits()
                    } else {
                        value.to_bits()
                    }
                });
                self.0.contains(&bits)
            }))
        }
    }

    fn reference(range: &SeedRange<'_>) -> Vec<Vec<u8>> {
        (0..range.count()).map(|n| range.nth(n).unwrap()).collect()
    }

    fn check<const N: usize>(range: SeedRange<'_>) {
        let mut all = reference(&range);
        all.sort();

        let wanted: Vec<_> = all.iter().step_by(3).cloned().collect();
        let kernel = CheckHashes(
            wanted
                .iter()
                .map(|seed| {
                    let lengths = CheckHashes::PREFIX_LENGTHS;
                    std::array::from_fn(|i| reference_hash(seed, lengths[i]))
                })
                .collect(),
        );

        let mut expected: Vec<_> = all
            .iter()
            .filter(|seed| {
                let lengths = CheckHashes::PREFIX_LENGTHS;
                kernel
                    .0
                    .contains(&std::array::from_fn(|i| reference_hash(seed, lengths[i])))
            })
            .cloned()
            .collect();

        let mut actual = Vec::new();
        search::<N, _, _>(
            SeedRange {
                charset: range.charset,
                len: range.len,
                range: range.range.clone(),
            },
            &Accept,
            |seed| actual.push(seed.to_vec()),
        );
        actual.sort();
        assert_eq!(actual, all);

        actual.clear();
        search::<N, _, _>(range, &kernel, |seed| actual.push(seed.to_vec()));
        actual.sort();
        expected.sort();
        assert_eq!(actual, expected);
    }

    #[test]
    fn ranges() {
        for len in 1..5 {
            let full = SeedRange::new(b"abcde", len);
            check::<1>(SeedRange::new(b"abcde", len));
            check::<8>(SeedRange::new(b"abcde", len));

            let end = full.range.end;
            for start in [0, 1, 3, end / 2, end] {
                for end in [start, (start + 1).min(end), end] {
                    check::<4>(SeedRange {
                        charset: b"abcde",
                        len,
                        range: start..end,
                    });
                }
            }
        }

        check::<8>(SeedRange::new(b"", 5));
        check::<8>(SeedRange::new(b"a", 5));
        check::<8>(SeedRange::new(b"aaba", 4));
        check::<3>(SeedRange::new(b"abcde", 4));
        check::<32>(SeedRange::new(b"abcde", 4));
        check::<64>(SeedRange::new(b"abc", 4));
        check::<8>(SeedRange::new(&[0, 1, 255], 4));
        check::<8>(SeedRange {
            charset: SeedRange::GENERATABLE.charset,
            len: 8,
            range: 123_456_789_012..123_456_789_987,
        });
    }
}
