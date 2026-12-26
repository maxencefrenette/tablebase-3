//! Stockfish 17 bridge. Piece, color, and square codes follow src/types.h.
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

/// Return the actual piece count, or zero on failure. Set the separate
/// probe limit higher during benchmarks to index missing classes.
///
/// # Safety
/// The caller supplies a valid NUL-terminated path and a writable limit.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tb3_load(path: *const c_char, limit: &mut i32) -> i32 {
    let path = unsafe { CStr::from_ptr(path) };
    let table = path.to_str().ok().and_then(|s| Tablebase::load(s).ok());
    let count = table.as_ref().map_or(0, Tablebase::max_pieces);
    *TABLE.write().unwrap() = table;
    let mode = std::env::var("TB3_BENCHMARK").unwrap_or_default();
    crate::coverage::enable(mode == "trace");
    *limit = if count > 0 && matches!(mode.as_str(), "trace" | "plain") {
        7
    } else {
        count as i32
    };
    count as i32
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

// Both C probes reserve i32::MAX for a miss. Zero is a known draw.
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
    crate::coverage::record(white, black, [pawn, knight, bishop, rook, queen], 'w');
    let table = TABLE.read().unwrap();
    let Some(tb) = table.as_ref() else {
        return i32::MAX;
    };
    if (white | black).count_ones() as usize > tb.max_pieces() {
        return i32::MAX;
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
    crate::coverage::record(white, black, [pawn, knight, bishop, rook, queen], 'd');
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
