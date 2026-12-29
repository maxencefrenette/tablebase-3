//! Stockfish C ABI. See `include/tablebase_probe.h` for the C declarations.
//!
//! Load once with [`tb3_load`]. After ranking each root, call [`tb3_probe_limit`]
//! to bound interior probes for that search. Workers can probe concurrently.
//! The probe functions themselves always answer directly when data is available.
//!
//! Both probes take legal positions without castling rights. White and black
//! occupancy masks must be disjoint and match the six piece masks, each of
//! which includes both colors. Bit 0 is a1 and bit 63 is h8. Pass 0 for White
//! to move or 1 for Black, and the en passant target square or 64 for none.
//! The caller handles repetition and the live halfmove clock.
use crate::{Tablebase, Wdl, probe_kpk};
use shakmaty::{
    Bitboard, Board, ByColor, ByRole, CastlingMode, Chess,
    Color::{self, Black, White},
    Setup, Square,
};
use std::{
    ffi::{CStr, c_char},
    sync::RwLock,
};

static TABLE: RwLock<Option<Tablebase>> = RwLock::new(None);

/// Print one `tb3coverage` line and clear the trace after search workers
/// stop. Space-separated material keys use `w:` for WDL, `d:` for DTZ and
/// `i:` for internal WDL dependencies. Attempts include misses. An empty
/// trace prints only the command name.
#[unsafe(no_mangle)]
pub extern "C" fn tb3_coverage() {
    if crate::coverage::report_queries() {
        return;
    }
    if let Some(table) = TABLE.read().unwrap().as_ref() {
        table.clear_memos();
    }
    crate::coverage::report();
}

/// Replace the process-wide table between searches and clear recorded coverage.
/// Pass the final layer's path. Loading medium.wdl also opens small.wdl,
/// and large.wdl opens both preceding layers from the same directory.
/// All layers must be from the same generation.
///
/// Returns the largest supported piece count, including kings. Writes the
/// same count to `limit` unless `TB3_BENCHMARK` is `trace` or `plain`. Both
/// modes request at least seven pieces, and only `trace` records attempts.
/// Failure unloads the previous table and sets both counts to zero.
///
/// # Safety
/// `path` must point to a readable NUL-terminated UTF-8 string and `limit`
/// to an exclusively writable, aligned 32-bit integer for the call. Keep
/// the mapped file immutable while loaded. Replace it by atomic rename.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tb3_load(path: *const c_char, limit: &mut i32) -> i32 {
    let path = unsafe { CStr::from_ptr(path) };
    let table = path.to_str().ok().and_then(|s| Tablebase::load(s).ok());
    let count = table.as_ref().map_or(0, Tablebase::max_pieces);
    *TABLE.write().unwrap() = table;
    let mode = std::env::var("TB3_BENCHMARK").unwrap_or_default();
    crate::coverage::enable(&mode);
    *limit = if count > 0 && matches!(mode.as_str(), "trace" | "plain") {
        (count as i32).max(7)
    } else {
        count as i32
    };
    count as i32
}

/// Return the maximum piece count to probe inside this search.
///
/// `root_pieces` counts both kings and all other pieces on the actual board.
/// `limit` is the engine's remaining ceiling after applying its settings,
/// the limit from [`tb3_load`] and root move ranking. Zero disables probing.
/// A search can trade down into any loaded class even from a full board.
/// Keep the entire requested range, including misses in coverage traces.
#[unsafe(no_mangle)]
pub extern "C" fn tb3_probe_limit(_root_pieces: i32, limit: i32) -> i32 {
    limit
}

fn color(turn: i32) -> Option<Color> {
    match turn {
        0 => Some(White),
        1 => Some(Black),
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn board(
    white: u64,
    black: u64,
    pawn: u64,
    knight: u64,
    bishop: u64,
    rook: u64,
    queen: u64,
    king: u64,
) -> Option<Board> {
    let roles = ByRole {
        pawn,
        knight,
        bishop,
        rook,
        queen,
        king,
    }
    .map(Bitboard);
    let colors = ByColor { white, black }.map(Bitboard);
    Board::try_from_bitboards(roles, colors).ok()
}

fn chess(board: Board, turn: Color, ep: i32) -> Option<Chess> {
    let mut setup = Setup::empty();
    setup.board = board;
    setup.turn = turn;
    setup.ep_square = match ep {
        64 => None,
        0..64 => Some(Square::new(ep as u32)),
        _ => return None,
    };
    setup.position(CastlingMode::Standard).ok()
}

impl Tablebase {
    /// WDL for a legal position without castling rights. Bit 0 is a1,
    /// turn is 0 for White or 1 for Black, and ep is a square or 64 for none.
    #[allow(clippy::too_many_arguments)]
    pub fn probe_wdl_stockfish(
        &self,
        white: u64,
        black: u64,
        pawn: u64,
        knight: u64,
        bishop: u64,
        rook: u64,
        queen: u64,
        king: u64,
        turn: i32,
        ep: i32,
    ) -> Result<Wdl, &'static str> {
        let turn = color(turn).ok_or("invalid side to move")?;
        if ep == 64
            && pawn != 0
            && (knight | bishop | rook | queen) == 0
            && white & black == 0
            && king & pawn == 0
            && (white | black) == (king | pawn)
            && let Some(wdl) = probe_kpk(Bitboard(white), Bitboard(black), Bitboard(pawn), turn)
        {
            return Ok(wdl);
        }
        let board = board(white, black, pawn, knight, bishop, rook, queen, king)
            .ok_or("invalid bitboards")?;
        if ep == 64 {
            self.probe_board(&board, turn)
        } else {
            self.probe_wdl(&chess(board, turn, ep).ok_or("invalid en passant position")?)
        }
    }

    /// Signed DTZ in plies for the inputs described by [Self::probe_wdl_stockfish].
    #[allow(clippy::too_many_arguments)]
    pub fn probe_dtz_stockfish(
        &self,
        white: u64,
        black: u64,
        pawn: u64,
        knight: u64,
        bishop: u64,
        rook: u64,
        queen: u64,
        king: u64,
        turn: i32,
        ep: i32,
    ) -> Option<i32> {
        let turn = color(turn)?;
        let board = board(white, black, pawn, knight, bishop, rook, queen, king)?;
        if ep != 64 {
            return self.probe_dtz(&chess(board, turn, ep)?);
        }
        let wdl = self.probe_board(&board, turn).ok()?;
        self.dtz_from_board(&board, turn, wdl, || {
            self.winning_dtz(&chess(board.clone(), turn, ep)?)
        })
    }
}

/// Probe the side-to-move outcome at a reset halfmove clock.
/// Returns +2 for a win, 0 for a draw, −2 for a loss, or [`i32::MAX`] on a miss.
/// See the [module documentation](self) for bitboard and square conventions.
#[unsafe(no_mangle)]
pub extern "C" fn tb3_probe_wdl(
    white: u64,
    black: u64,
    pawn: u64,
    knight: u64,
    bishop: u64,
    rook: u64,
    queen: u64,
    king: u64,
    turn: i32,
    ep: i32,
) -> i32 {
    crate::coverage::probe(
        [white, black, pawn, knight, bishop, rook, queen, king],
        turn,
        ep,
        'w',
    );
    let count = (white | black).count_ones() as usize;
    let table = TABLE.read().unwrap();
    let Some(tb) = table.as_ref() else {
        return i32::MAX;
    };
    if count > tb.max_pieces() {
        return i32::MAX;
    }
    // Reject unsupported six-piece material before constructing a board.
    if count == 6 && tb.sparse.is_empty() {
        let mobile = !(pawn | king);
        let n = pawn.count_ones();
        let supported = match n {
            2 => (white & mobile).is_power_of_two() && (black & mobile).is_power_of_two(),
            3 | 4 => !white.is_power_of_two() && !black.is_power_of_two(),
            _ => false,
        };
        if !supported || tb.slice_pawn_counts & (1 << n) == 0 {
            return i32::MAX;
        }
    }
    match tb.probe_wdl_stockfish(
        white, black, pawn, knight, bishop, rook, queen, king, turn, ep,
    ) {
        Ok(Wdl::Win) => 2,
        Ok(Wdl::Draw) => 0,
        Ok(Wdl::Loss) => -2,
        Err(_) => i32::MAX,
    }
}

/// Probe signed plies to a pawn move, capture or checkmate.
/// Positive favors the side to move, negative favors the opponent, and zero
/// denotes a draw. Checkmate returns −1. A distance can be missing even when
/// [`tb3_probe_wdl`] succeeds. Missing distances return [`i32::MAX`].
/// See the [module documentation](self) for bitboard and square conventions.
#[unsafe(no_mangle)]
pub extern "C" fn tb3_probe_dtz(
    white: u64,
    black: u64,
    pawn: u64,
    knight: u64,
    bishop: u64,
    rook: u64,
    queen: u64,
    king: u64,
    turn: i32,
    ep: i32,
) -> i32 {
    crate::coverage::probe(
        [white, black, pawn, knight, bishop, rook, queen, king],
        turn,
        ep,
        'd',
    );
    let table = TABLE.read().unwrap();
    let Some(tb) = table.as_ref() else {
        return i32::MAX;
    };
    if (white | black).count_ones() as usize > tb.max_pieces() {
        return i32::MAX;
    }
    tb.probe_dtz_stockfish(
        white, black, pawn, knight, bishop, rook, queen, king, turn, ep,
    )
    .unwrap_or(i32::MAX)
}

#[cfg(test)]
mod tests {
    use super::tb3_probe_limit;

    #[test]
    fn search_limit_respects_the_engine_and_trace_ceiling() {
        for root in [5, 7, 8, 12, 32] {
            for limit in [0, 3, 4, 5, 6, 7] {
                assert_eq!(tb3_probe_limit(root, limit), limit);
            }
        }
    }
}
