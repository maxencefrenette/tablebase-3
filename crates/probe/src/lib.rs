//! Two- through ten-man chess tablebases without castling or move counters.
use shakmaty::{
    Board, Chess, Color,
    Color::{Black, White},
    Position,
    Role::{self, *},
    Square,
};
mod coverage;
pub use material::material_name;
pub mod compression;
mod distance;
pub mod ffi;
pub mod format;
pub mod index;
pub mod material;
pub mod rules;
pub mod sparse;
mod storage;
use rules::probe_kpk;
pub use storage::Tablebase;

/// Outcome for the side to move under perfect play.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Wdl {
    Win,
    Draw,
    Loss,
}

const BLOCK: usize = 64 * 64 * 2;
pub const BYTES: usize = (10 + 10) * BLOCK / 8;

impl Tablebase {
    /// Outcome for the side to move at a reset halfmove clock.
    /// Coverage can vary with pawn placement. Unsupported positions and
    /// positions without a proven outcome return an error, never a draw.
    pub fn probe_wdl(&self, pos: &Chess) -> Result<Wdl, &'static str> {
        let board = pos.board();
        // A legal KPvK has neither castling nor en passant rights.
        if board.occupied() == (board.kings() | board.pawns())
            && let Some(wdl) = probe_kpk(board.white(), board.black(), board.pawns(), pos.turn())
        {
            return Ok(wdl);
        }
        if pos.castles().any() {
            return Err("castling rights are unsupported");
        }
        if pos.board().occupied().count() > self.max_pieces() {
            return Err("position exceeds loaded tablebase size");
        }
        rules::with_ep(pos, |child| {
            if child.board().occupied() != board.occupied() {
                coverage::dependency(child.board());
            }
            self.probe_board(child.board(), child.turn())
        })
    }

    /// Direct lookup for a legal board without castling or en passant rights.
    fn probe_board(&self, board: &Board, turn: Color) -> Result<Wdl, &'static str> {
        if board.king_of(White).is_none()
            || board.king_of(Black).is_none()
            || (board.pawns() & shakmaty::Bitboard::BACKRANKS).any()
        {
            return Err("invalid tablebase board");
        }
        self.lookup(board, turn)
            .ok_or("position not covered by the loaded tables")
    }
}

// Canonical slider squares in the a1-d4 triangle.
pub fn block(role: Role, sq: Square) -> Option<usize> {
    let f = sq.file().to_usize();
    let r = sq.rank().to_usize();
    match role {
        Queen | Rook if f <= r && r < 4 => {
            Some(10 * usize::from(role == Rook) + r * (r + 1) / 2 + f)
        }
        _ => None,
    }
}

pub fn slot(block: usize, strong: Square, weak: Square, defending: bool) -> usize {
    block * BLOCK + (strong.to_usize() * 64 + weak.to_usize()) * 2 + usize::from(defending)
}

// Only queen and rook tables require stored bits.
pub fn index(board: &Board, turn: Color) -> Option<usize> {
    let extra = (board.occupied() ^ board.kings()).single_square()?;
    let piece = board.piece_at(extra).unwrap();
    if !matches!(piece.role, Queen | Rook) {
        return None;
    }

    let mut squares = [
        extra,
        board.king_of(piece.color).unwrap(),
        board.king_of(!piece.color).unwrap(),
    ];
    if extra.file().to_usize() >= 4 {
        squares = squares.map(Square::flip_horizontal);
    }
    if extra.rank().to_usize() >= 4 {
        squares = squares.map(Square::flip_vertical);
    }
    if squares[0].file().to_usize() > squares[0].rank().to_usize() {
        squares = squares.map(Square::flip_diagonal);
    }
    let [sq, strong, weak] = squares;
    Some(slot(
        block(piece.role, sq).unwrap(),
        strong,
        weak,
        turn != piece.color,
    ))
}
