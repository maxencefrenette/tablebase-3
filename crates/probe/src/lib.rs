//! Two- through four-man chess tablebases without castling or move counters.
use shakmaty::{
    Board, Chess, Color,
    Color::{Black, White},
    Position,
    Role::{self, *},
    Square,
};
use std::{fs, io, path::Path};

pub mod four;

/// Outcome for the side to move under perfect play.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Wdl {
    Win,
    Draw,
    Loss,
}

const FOUR: &[u8] = b"TB4WDL01";
const MAGIC: &[u8] = b"TB3WDL01";
const BLOCK: usize = 64 * 64 * 2;
pub const BYTES: usize = (10 + 10 + 24) * BLOCK / 8;

/// Packed WDL tables for up to three or four pieces.
pub struct Tablebase {
    bits: Vec<u8>,
    four: four::Four,
}

impl Tablebase {
    /// Construct a probeable tablebase from completed generator output.
    pub fn from_three(bits: Vec<u8>) -> Self {
        assert_eq!(bits.len(), BYTES);
        Self {
            bits,
            four: four::Four::default(),
        }
    }

    pub fn max_pieces(&self) -> usize {
        if self.four.is_empty() { 3 } else { 4 }
    }

    pub fn save(&self, path: impl AsRef<Path>) -> io::Result<()> {
        let mut data = [MAGIC, &self.bits].concat();
        self.four.write(&mut data);
        if data.len() > MAGIC.len() + BYTES {
            data[..MAGIC.len()].copy_from_slice(FOUR);
        }
        fs::write(path, data)
    }

    pub fn load(path: impl AsRef<Path>) -> io::Result<Self> {
        let file = fs::read(path)?;
        let end = MAGIC.len() + BYTES;
        let four = if file.starts_with(FOUR) && file.len() >= end {
            four::Four::load(&file[end..])?
        } else if file.starts_with(MAGIC) && file.len() == end {
            four::Four::default()
        } else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid tablebase size or version",
            ));
        };
        Ok(Self {
            four,
            bits: file[MAGIC.len()..end].to_vec(),
        })
    }

    fn won(&self, i: usize) -> bool {
        self.bits[i / 8] & (1 << (i % 8)) != 0
    }

    pub fn probe(&self, pos: &Chess) -> Result<Wdl, &'static str> {
        if pos.castles().any() {
            return Err("castling rights are unsupported");
        }
        if pos.board().occupied().count() > self.max_pieces() {
            return Err("position exceeds loaded tablebase size");
        }
        four::with_ep(pos, |child| self.probe_board(child.board(), child.turn()))
    }

    /// Direct lookup for a legal board without castling or en passant rights.
    pub fn probe_board(&self, board: &Board, turn: Color) -> Result<Wdl, &'static str> {
        if board.king_of(White).is_none()
            || board.king_of(Black).is_none()
            || (board.pawns() & shakmaty::Bitboard::BACKRANKS).any()
        {
            return Err("invalid tablebase board");
        }
        match board.occupied().count() {
            4 => return self.probe_four(board, turn),
            5.. => return Err("expected at most four pieces including kings"),
            _ => (),
        }
        Ok(match index(board, turn) {
            Some(i) if self.won(i) => {
                if i % 2 == 0 {
                    Wdl::Win
                } else {
                    Wdl::Loss
                }
            }
            _ => Wdl::Draw,
        })
    }
}

// Canonical extra-piece squares. Pawns occupy a 4 x 6 rectangle,
// sliders the ten squares on or below the a1-d4 diagonal in one quadrant.
pub fn block(role: Role, sq: Square) -> Option<usize> {
    let f = sq.file().to_usize();
    let r = sq.rank().to_usize();
    match role {
        Pawn if f < 4 && (1..7).contains(&r) => Some(20 + 4 * (r - 1) + f),
        Queen | Rook if f <= r && r < 4 => {
            Some(10 * usize::from(role == Rook) + r * (r + 1) / 2 + f)
        }
        _ => None,
    }
}

pub fn slot(block: usize, strong: Square, weak: Square, defending: bool) -> usize {
    block * BLOCK + (strong.to_usize() * 64 + weak.to_usize()) * 2 + usize::from(defending)
}

// None denotes a material draw (KvK, KBvK, KNvK).
pub fn index(board: &Board, turn: Color) -> Option<usize> {
    let extra = (board.occupied() ^ board.kings()).single_square()?;
    let piece = board.piece_at(extra).unwrap();
    if matches!(piece.role, Bishop | Knight) {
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
    // Orient pawns toward rank eight. Sliders can use both vertical orientations.
    let flip = if piece.role == Pawn {
        piece.color == Black
    } else {
        extra.rank().to_usize() >= 4
    };
    if flip {
        squares = squares.map(Square::flip_vertical);
    }
    if piece.role != Pawn && squares[0].file().to_usize() > squares[0].rank().to_usize() {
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
