//! Optional, process-wide recording for the one-game-per-worker UCI benchmark.
//! Keep names and allocation out of the hot path. Each side uses five 3-bit counts.
use shakmaty::{Board, Color, Piece, Role};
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

fn key(a: u32, b: u32, na: u32, nb: u32) -> u32 {
    let (a, b) = if (na, a) >= (nb, b) { (a, b) } else { (b, a) };
    a << 15 | b
}

fn name(key: u32) -> String {
    let side = |n: u32| {
        let mut s = String::from("K");
        for (i, c) in b"PNBRQ".iter().map(|&b| b as char).enumerate().rev() {
            s.extend(std::iter::repeat_n(c, ((n >> (3 * i)) & 7) as usize));
        }
        s
    };
    format!("{}v{}", side(key >> 15), side(key & 32767))
}

/// Normalize color and piece ordering for benchmark keys (up to seven men).
pub fn material_name(pieces: &[Piece]) -> String {
    let side = |color| {
        pieces
            .iter()
            .filter(|p| p.color == color && p.role != Role::King)
            .map(|p| 1u32 << (3 * (p.role as u32 - 1)))
            .sum()
    };
    let count = |color| pieces.iter().filter(|p| p.color == color).count() as u32;
    name(key(
        side(Color::White),
        side(Color::Black),
        count(Color::White),
        count(Color::Black),
    ))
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

/// Print one `tb3coverage` line to stdout and clear the process-wide trace.
/// Call after search workers stop. Space-separated material keys use `w:` for
/// WDL, `d:` for DTZ and `i:` for internal WDL dependencies. Attempts include
/// misses. An empty trace prints only the command name.
#[unsafe(no_mangle)]
pub extern "C" fn tb3_coverage() {
    let mut out = std::io::stdout().lock();
    let _ = write!(out, "tb3coverage");
    for (id, kind) in std::mem::take(&mut *SEEN.lock().unwrap()) {
        let _ = write!(out, " {kind}:{}", name(id));
    }
    let _ = writeln!(out);
    let _ = out.flush();
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn names() {
        use shakmaty::{Color::*, Role::*};
        assert_eq!(
            material_name(&[
                Pawn.of(Black),
                Rook.of(Black),
                Pawn.of(Black),
                Pawn.of(White),
                Rook.of(White)
            ]),
            "KRPPvKRP"
        );
        assert_eq!(material_name(&[Knight.of(White), Queen.of(Black)]), "KQvKN");
    }
}
