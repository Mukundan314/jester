use std::ops::Range;

/// A portion of a seed space that can be searched independently.
///
/// Split search work by partitioning the half-open `range` into disjoint
/// subranges with the same charset and seed length. The mapping from indices
/// to seeds is an implementation detail and may change between releases.
pub struct SeedRange<'a> {
    pub charset: &'a [u8],
    pub len: usize,
    pub range: Range<u64>,
}

impl SeedRange<'static> {
    /// The full range of eight-character seeds using Balatro's generation charset.
    pub const GENERATABLE: Self = Self::new(b"123456789ABCDEFGHIJKLMNPQRSTUVWXYZ", 8);
}

impl<'a> SeedRange<'a> {
    /// The entire seed space, assuming its size fits in `u64`.
    pub const fn new(charset: &'a [u8], len: usize) -> Self {
        Self {
            charset,
            len,
            range: 0..(charset.len() as u64).pow(len as u32),
        }
    }

    /// The number of seeds in this range.
    pub const fn count(&self) -> u64 {
        self.range.end.saturating_sub(self.range.start)
    }

    /// Lazily splits this range into consecutive ranges of `size` seeds.
    /// The last chunk may be shorter. Empty ranges produce no chunks.
    ///
    /// # Panics
    ///
    /// Panics if `size` is zero.
    pub fn chunks(&self, size: u64) -> impl Iterator<Item = Self> + use<'a> {
        assert!(size > 0, "chunk size must be positive");

        let Self { charset, len, .. } = *self;
        let mut remaining = self.range.clone();
        std::iter::from_fn(move || {
            if remaining.is_empty() {
                return None;
            }

            let start = remaining.start;
            remaining.start = start.saturating_add(size).min(remaining.end);
            Some(Self {
                charset,
                len,
                range: start..remaining.start,
            })
        })
    }

    /// Returns the seed at offset `n` from the start of this range, without
    /// advancing the range. Returns `None` if the offset is outside the range.
    pub fn nth(&self, n: u64) -> Option<Vec<u8>> {
        if n >= self.count() {
            return None;
        }

        let mut index = self.range.start + n;
        let mut seed = vec![0; self.len];
        let radix = self.charset.len() as u64;

        // The least significant digits represent the first two bytes,
        // followed by the suffix in reverse order.
        for byte in &mut seed {
            *byte = self.charset[(index % radix) as usize];
            index /= radix;
        }

        seed[self.len.min(2)..].reverse();

        Some(seed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunks() {
        let mut range = SeedRange::new(b"ABC", 2);
        assert_eq!(range.count(), 9);
        range.range = 2..8;
        assert_eq!(range.count(), 6);

        let bounds = |size| {
            range
                .chunks(size)
                .map(|chunk| {
                    assert_eq!(chunk.charset, range.charset);
                    assert_eq!(chunk.len, range.len);
                    chunk.range
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(bounds(3), [2..5, 5..8]);
        assert_eq!(bounds(4), [2..6, 6..8]);
        assert_eq!(bounds(u64::MAX), [2..8]);

        range.range = 5..5;
        assert_eq!(range.count(), 0);
        assert!(range.chunks(1).next().is_none());
    }

    #[test]
    #[should_panic(expected = "chunk size must be positive")]
    fn zero_chunk_size() {
        let _ = SeedRange::GENERATABLE.chunks(0);
    }

    #[test]
    fn nth() {
        let mut range = SeedRange::new(b"ABC", 2);
        assert_eq!(range.nth(0).as_deref(), Some(b"AA".as_slice()));
        assert_eq!(range.nth(1).as_deref(), Some(b"BA".as_slice()));
        assert_eq!(range.nth(8).as_deref(), Some(b"CC".as_slice()));
        assert_eq!(range.nth(9), None);

        range.range = 2..5;
        assert_eq!(range.nth(0).as_deref(), Some(b"CA".as_slice()));
        assert_eq!(range.nth(2).as_deref(), Some(b"BB".as_slice()));
        assert_eq!(range.nth(3), None);
        assert_eq!(range.nth(u64::MAX), None);
        assert_eq!(range.range, 2..5);

        assert_eq!(
            SeedRange::new(b"ABC", 4).nth(57).as_deref(),
            Some(b"ABCA".as_slice())
        );
    }

    #[test]
    fn nth_empty() {
        assert_eq!(SeedRange::new(b"", 2).nth(0), None);
        assert_eq!(SeedRange::new(b"", 0).nth(0), Some(vec![]));
        assert_eq!(SeedRange::new(b"", 0).nth(1), None);
    }
}
