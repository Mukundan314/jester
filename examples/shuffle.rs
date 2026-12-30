//! Find Balatro seeds that deal an exact, unordered eight-card opening hand.
//! RUSTFLAGS="-C target-cpu=native" cargo run --release --example shuffle -- --length 4 8H JH KH 9D 6H 7C JS 6C
#![feature(portable_simd)]

use std::io::{self, IsTerminal};
use std::process::ExitCode;
use std::simd::prelude::*;
use std::sync::{Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use jester::luajit_rng::LuaJitRng;
use jester::search::{Batch, Kernel, SeedRange, search};

const LANES: usize = 32;
const TYPEABLE: &[u8] = b"123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const USAGE: &str = "\
Usage: shuffle [--length N] [--threads N] CARD ... CARD

Find seeds that deal the specified opening hand from an unmodified 52-card deck.
Use eight distinct cards, rank then suit (2-9, T or 10, J, Q, K, A and C, D, H, S).
Example: shuffle --length 4 8H JH KH 9D 6H 7C JS 6C

By default, search eight-character seeds Balatro can generate (1-9, A-Z except O).

  --length N   Search manually enterable seeds of length 1-8 (includes O even at 8)
  --threads N  Worker count (default: available parallelism)

Matching seeds go to stdout, progress to stderr.";

// Balatro assigns sort IDs in lexicographic suit+rank order. The round shuffle
// sorts by those IDs, so the earlier deck setup shuffle has no effect.
struct Hand(u64);

impl Hand {
    fn parse(cards: &[String]) -> Result<Self, String> {
        if cards.len() != 8 {
            return Err(format!("expected eight cards, got {}", cards.len()));
        }
        let mut mask = 0;
        for card in cards {
            let name = card.to_ascii_uppercase();
            let invalid = || format!("invalid card: {card}");
            let (rank, suit) = match name.as_bytes() {
                [rank, suit] => (*rank, *suit),
                [b'1', b'0', suit] => (b'T', *suit),
                _ => return Err(invalid()),
            };
            let suit = "CDHS".find(suit as char).ok_or_else(invalid)?;
            let rank = "23456789AJKQT".find(rank as char).ok_or_else(invalid)?;
            let bit = 1u64 << (13 * suit + rank);
            if mask & bit != 0 {
                return Err(format!("duplicate card: {card}"));
            }
            mask |= bit;
        }
        Ok(Self(mask))
    }

    // Fisher-Yates draws from the end. After a hit, the last card takes
    // the chosen slot. If both cards were wanted, only the last bit goes away.
    #[inline(never)]
    fn finish(&self, mut rng: LuaJitRng<1>, mut chosen: u64) -> bool {
        let mut wanted = self.0;
        for last in (45..=51).rev() {
            let tail = 1u64 << last;
            wanted ^= if wanted & tail != 0 { tail } else { chosen };
            chosen = 1u64 << (rng.random()[0] * last as f64) as u32;
            if wanted & chosen == 0 {
                return false;
            }
        }
        true
    }
}

impl Kernel<2> for Hand {
    const PREFIX_LENGTHS: [usize; 2] = [0, 3];

    #[inline(always)]
    fn filter<const N: usize>(&self, batch: Batch<'_, N>) -> Mask<i64, N> {
        let mut rng = LuaJitRng::new(batch.source(b"nr1").unwrap().next().unwrap());
        // SAFETY: LuaJIT draws are finite and in [0, 1), so both scaled
        // indices fit in i32. Avoid saturating conversions in the hot loop.
        let (first, second) = unsafe {
            (
                (rng.random() * Simd::splat(52.0)).to_int_unchecked::<i32>(),
                (rng.peek() * Simd::splat(51.0)).to_int_unchecked::<i32>(),
            )
        };
        let bit0 = Simd::splat(1u64) << first.cast::<u64>();
        let bit1 = Simd::splat(1u64) << second.cast::<u64>();
        // Both slots must be in the original mask. A repeated slot may now
        // hold a different card, so finish rechecks the second draw.
        let target = Simd::splat(self.0);
        let hits =
            (target & bit0).simd_ne(Simd::splat(0)) & (target & bit1).simd_ne(Simd::splat(0));
        let mut candidates = hits.to_bitmask();
        let mut matched = 0;
        while candidates != 0 {
            let lane = candidates.trailing_zeros() as usize;
            if self.finish(rng.lane(lane), bit0[lane]) {
                matched |= 1 << lane;
            }
            candidates &= candidates - 1;
        }
        Mask::from_bitmask(matched)
    }
}

fn run(range: SeedRange<'_>, hand: &Hand, threads: usize) {
    // Keep task boundaries aligned with search's SIMD groups of two-byte prefixes.
    let group = LANES as u64 * (range.charset.len() as u64).pow(2);
    let total = range.count();
    let groups = total.div_ceil(group);
    let chunk_size = group * groups.div_ceil(threads as u64).min(32);
    let workers = threads.min(total.div_ceil(chunk_size) as usize);
    let pool = Mutex::new(range.chunks(chunk_size));
    let next_chunk = || pool.lock().unwrap().next();
    let start = Instant::now();
    thread::scope(|scope| {
        let (tx, rx) = mpsc::channel();
        for _ in 0..workers {
            let tx = tx.clone();
            scope.spawn(move || {
                while let Some(chunk) = next_chunk() {
                    let count = chunk.count();
                    let mut matches = Vec::new();
                    search::<LANES, _, _>(chunk, hand, |seed| matches.push(seed.to_vec()));
                    tx.send((count, matches)).unwrap();
                }
            });
        }
        drop(tx);

        let live = io::stderr().is_terminal();
        let shared_terminal = live && io::stdout().is_terminal();
        let interval = Duration::from_millis(if live { 500 } else { 10_000 });
        let mut last = start;
        let mut searched = 0;
        let mut found = 0;
        for (count, matches) in rx {
            searched += count;
            found += matches.len();
            let redraw = shared_terminal && !matches.is_empty();
            if redraw {
                eprint!("\r\x1b[2K");
            }
            for seed in matches {
                println!("{}", str::from_utf8(&seed).unwrap());
            }
            if redraw || searched == total || last.elapsed() >= interval {
                last = Instant::now();
                let rate = searched as f64 / (last - start).as_secs_f64();
                let eta = ((total - searched) as f64 / rate).ceil() as u64;
                let percent = 100.0 * searched as f64 / total as f64;
                let end = if live && searched < total { "\r" } else { "\n" };
                eprint!(
                    "{percent:6.2}%  {:6.1} Mseeds/s  found {found:4}  ETA {:02}:{:02}:{:02}{end}",
                    rate / 1e6,
                    eta / 3600,
                    eta / 60 % 60,
                    eta % 60,
                );
            }
        }
    });
}

fn main() -> ExitCode {
    let error = |message: &str| {
        eprintln!("{message}\n\n{USAGE}");
        ExitCode::from(2)
    };
    let mut range = SeedRange::GENERATABLE;
    let mut threads = thread::available_parallelism().map_or(1, usize::from);
    let mut cards = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{USAGE}");
                return ExitCode::SUCCESS;
            }
            "--length" => {
                let Some(length @ 1..=8) = args.next().and_then(|v| v.parse().ok()) else {
                    return error("--length must be between 1 and 8");
                };
                range = SeedRange::new(TYPEABLE, length);
            }
            "--threads" => threads = args.next().and_then(|v| v.parse().ok()).unwrap_or(0),
            _ if arg.starts_with('-') => return error(&format!("unknown option: {arg}")),
            _ => cards.push(arg),
        }
    }
    if threads == 0 {
        return error("--threads must be positive");
    }
    let hand = match Hand::parse(&cards) {
        Ok(hand) => hand,
        Err(message) => return error(&message),
    };
    run(range, &hand, threads);
    ExitCode::SUCCESS
}
