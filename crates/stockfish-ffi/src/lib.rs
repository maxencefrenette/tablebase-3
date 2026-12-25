//! Stockfish 17 bridge. Piece, color, and square codes follow src/types.h.
use shakmaty::{
    Bitboard, Board, ByColor, ByRole, CastlingMode, Chess,
    Color::{Black, White},
    Setup, Square,
};
use std::{
    ffi::{CStr, c_char},
    sync::RwLock,
};
use tablebase_probe::{Tablebase, Wdl};

static TABLE: RwLock<Option<Tablebase>> = RwLock::new(None);

/// Return the maximum supported piece count, or zero on failure.
///
/// # Safety
/// The caller supplies a valid NUL-terminated path for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tb3_load(path: *const c_char) -> i32 {
    let path = unsafe { CStr::from_ptr(path) };
    let table = path.to_str().ok().and_then(|s| Tablebase::load(s).ok());
    let count = table.as_ref().map_or(0, Tablebase::max_pieces);
    *TABLE.write().unwrap() = table;
    count as i32
}

/// Stockfish numbers squares from a1 = 0 and uses 64 for SQ_NONE.
/// Return its WDL codes, or 3 for a miss.
#[unsafe(no_mangle)]
pub extern "C" fn tb3_probe(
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
    let Ok(board) = Board::try_from_bitboards(roles, colors) else {
        return 3;
    };
    let turn = if turn == 0 { White } else { Black };
    let guard = TABLE.read().unwrap();
    let Some(tb) = guard.as_ref() else { return 3 };
    let result = if ep == 64 {
        tb.probe_board(&board, turn)
    } else if (0..64).contains(&ep) {
        // Only en passant needs move generation.
        let mut setup = Setup::empty();
        setup.board = board;
        setup.turn = turn;
        setup.ep_square = Some(Square::new(ep as u32));
        let Ok(pos) = setup.position::<Chess>(CastlingMode::Standard) else {
            return 3;
        };
        tb.probe(&pos)
    } else {
        return 3;
    };
    match result {
        Ok(Wdl::Win) => 2,
        Ok(Wdl::Draw) => 0,
        Ok(Wdl::Loss) => -2,
        Err(_) => 3,
    }
}
