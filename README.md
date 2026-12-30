# Jester

Jester is a Rust library for searching Balatro seeds. It uses SIMD to evaluate
multiple seeds at once and requires nightly Rust for `std::simd`.

To write a search, implement [`Kernel`](src/search.rs) to select matching seeds
and pass it to `search` with a [`SeedRange`](src/seed_range.rs). Each search runs
on one thread. Use `SeedRange::chunks` to divide the work among multiple workers.

## Shuffle example

The [shuffle example](examples/shuffle.rs) finds seeds that deal exactly the
eight cards you specify, in any order, from an unmodified 52-card starting deck.

Try a four-character search to find the seed `ABCA`.

```sh
RUSTFLAGS="-C target-cpu=native" cargo +nightly run --release --example shuffle -- \
  --length 4 8H JH KH 9D 6H 7C JS 6C
```

Write each card as rank followed by suit, such as `AS` for the ace of spades
or `TH` (also `10H`) for the ten of hearts.

By default, the search covers eight-character seeds Balatro can generate
(`1–9` and `A–Z` except `O`). Use `--length N` for seeds you can enter manually
at any fixed length from 1 to 8. In particular, `--length 8` includes seeds
containing `O`. Balatro converts a typed `0` to `O`.

The example uses all available threads by default. Set `--threads N` to limit
the worker count. Matching seeds go to stdout, so you can redirect them to a
file while progress and ETA remain visible on stderr.
