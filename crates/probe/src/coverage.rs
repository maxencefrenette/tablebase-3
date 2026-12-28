//! Optional, process-wide recording for the one-game-per-worker UCI benchmark.
//! Keep names and allocation out of the hot path. Each side uses five 4-bit counts.
use crate::material::{key, name};
use shakmaty::Board;
use std::{
    collections::BTreeSet,
    io::Write,
    sync::{
        Mutex,
        atomic::{AtomicU8, Ordering},
    },
};

const COVERAGE: u8 = 1;
const QUERIES: u8 = 2;
static MODE: AtomicU8 = AtomicU8::new(0);
// Only used by the speed benchmark. Drain after each timed search.
static CALLS: Mutex<Vec<[u64; 10]>> = Mutex::new(Vec::new());
static SEEN: Mutex<BTreeSet<(u64, char)>> = Mutex::new(BTreeSet::new());

pub(super) fn enable(mode: &str) {
    MODE.store(
        match mode {
            "trace" => COVERAGE,
            "queries" => QUERIES,
            _ => 0,
        },
        Ordering::Relaxed,
    );
    CALLS.lock().unwrap().clear();
    SEEN.lock().unwrap().clear();
}

#[inline]
pub(super) fn probe(masks: [u64; 8], turn: i32, ep: i32, kind: char) {
    match MODE.load(Ordering::Relaxed) {
        COVERAGE => {
            let [w, b, p, n, s, r, q, _] = masks;
            record(w, b, [p, n, s, r, q], kind)
        }
        QUERIES => {
            let mut calls = CALLS.lock().unwrap();
            // Bound memory even if a non-benchmark caller forgets to drain.
            if calls.len() < 65536 {
                let [w, b, p, n, s, r, q, k] = masks;
                calls.push([
                    w,
                    b,
                    p,
                    n,
                    s,
                    r,
                    q,
                    k,
                    turn as u64 | ((ep as u64) << 1),
                    u64::from(kind == 'd'),
                ]);
            }
        }
        _ => (),
    }
}
fn record(white: u64, black: u64, roles: [u64; 5], kind: char) {
    let side = |mask: u64| {
        roles
            .iter()
            .enumerate()
            .map(|(i, b)| u64::from((mask & b).count_ones()) << (4 * i))
            .sum()
    };
    SEEN.lock().unwrap().insert((
        key(
            side(white),
            side(black),
            white.count_ones(),
            black.count_ones(),
        ),
        kind,
    ));
}

// Derived WDL and DTZ answers can depend on a different material class.
pub(super) fn dependency(board: &Board) {
    if MODE.load(Ordering::Relaxed) == COVERAGE {
        record(
            board.white().0,
            board.black().0,
            [
                board.pawns().0,
                board.knights().0,
                board.bishops().0,
                board.rooks().0,
                board.queens().0,
            ],
            'i',
        );
    }
}

// The pawn distance cache survives ucinewgame. Attribute possible promotion
// lookups even when an earlier game already initialized this pawn square.
pub(super) fn promotions() {
    if MODE.load(Ordering::Relaxed) == COVERAGE {
        for i in 1..5 {
            SEEN.lock()
                .unwrap()
                .insert((key(1 << (4 * i), 0, 1, 0), 'i'));
        }
    }
}

/// Send the ordered inputs only after Stockfish has stopped searching.
/// This mode does not clear memoized answers between moves.
pub(super) fn report_queries() -> bool {
    if MODE.load(Ordering::Relaxed) != QUERIES {
        return false;
    }
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    let _ = write!(out, "tb3coverage queries");
    for call in CALLS.lock().unwrap().drain(..) {
        for n in call {
            let _ = write!(out, " {n:x}");
        }
    }
    let _ = writeln!(out);
    true
}

pub(super) fn report() {
    let mut out = std::io::stdout().lock();
    let _ = write!(out, "tb3coverage");
    for (id, kind) in std::mem::take(&mut *SEEN.lock().unwrap()) {
        let _ = write!(out, " {kind}:{}", name(id));
    }
    let _ = writeln!(out);
    let _ = out.flush();
}
