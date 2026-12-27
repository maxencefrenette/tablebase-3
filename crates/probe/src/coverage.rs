//! Optional, process-wide recording for the one-game-per-worker UCI benchmark.
//! Keep names and allocation out of the hot path. Each side uses five 3-bit counts.
use crate::material::{key, name};
use shakmaty::Board;
use std::{
    collections::BTreeSet,
    io::Write,
    sync::{
        Mutex,
        atomic::{AtomicBool, Ordering},
    },
};

static ENABLED: AtomicBool = AtomicBool::new(false);
static SEEN: Mutex<BTreeSet<(u32, char)>> = Mutex::new(BTreeSet::new());

pub(super) fn enable(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
    SEEN.lock().unwrap().clear();
}

#[inline]
pub(super) fn record(white: u64, black: u64, roles: [u64; 5], kind: char) {
    if !ENABLED.load(Ordering::Relaxed) {
        return;
    }
    let side = |mask: u64| {
        roles
            .iter()
            .enumerate()
            .map(|(i, b)| (mask & b).count_ones() << (3 * i))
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
    if ENABLED.load(Ordering::Relaxed) {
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
    if ENABLED.load(Ordering::Relaxed) {
        for i in 1..5 {
            SEEN.lock()
                .unwrap()
                .insert((key(1 << (3 * i), 0, 1, 0), 'i'));
        }
    }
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
