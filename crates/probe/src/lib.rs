//! Two- through five-man chess tablebases without castling or move counters.
use shakmaty::{
    Board, Chess, Color,
    Color::{Black, White},
    Position,
    Role::{self, *},
    Square,
};
use std::{
    fs,
    io::{self, Read},
    path::Path,
};

mod coverage;
pub use material::material_name;
pub mod codec;
pub mod dense;
mod distance;
pub mod ffi;
pub mod index;
pub mod material;
pub mod rules;
pub mod storage;
use material::Material;
use rules::probe_kpk;

/// Outcome for the side to move under perfect play.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Wdl {
    Win,
    Draw,
    Loss,
}

const FOUR: &[u8] = b"TB4WDL02";
const MAGIC: &[u8] = b"TB3WDL02";
const BLOCK: usize = 64 * 64 * 2;
pub const BYTES: usize = (10 + 10) * BLOCK / 8;

/// Native WDL tables with optional distances.
pub struct Tablebase {
    archive: Option<storage::Archive>,
    bits: Vec<u8>,
    four: dense::Dense,
    distances: Option<distance::Distances>,
}

impl Tablebase {
    /// Construct a probeable tablebase from completed generator output.
    pub fn from_three(bits: Vec<u8>) -> Self {
        assert_eq!(bits.len(), BYTES);
        Self {
            bits,
            four: dense::Dense::default(),
            distances: None,
            archive: None,
        }
    }

    /// One representative of each supported material class, including implicit draws.
    pub fn material_classes(&self) -> Vec<Vec<shakmaty::Piece>> {
        let mut classes = vec![Material::new([]).with_kings()];
        classes.extend(
            Material::<1>::classes()
                .into_iter()
                .map(Material::with_kings),
        );
        classes.extend(
            dense::CLASSES
                .iter()
                .take(self.four.0.len())
                .copied()
                .map(Material::with_kings),
        );
        if let Some(a) = &self.archive {
            classes.extend(a.classes().map(Material::with_kings));
        }
        classes
    }

    pub fn max_pieces(&self) -> usize {
        if self.archive.is_some() {
            5
        } else if self.four.is_empty() {
            3
        } else {
            4
        }
    }

    pub fn save(&self, path: impl AsRef<Path>) -> io::Result<()> {
        if let Some(a) = &self.archive {
            return a.save(path.as_ref());
        }
        if let Some(d) = &self.distances {
            return d.save(self, path.as_ref());
        }
        let mut data = [MAGIC, &self.bits].concat();
        self.four.write(&mut data);
        if data.len() > MAGIC.len() + BYTES {
            data[..MAGIC.len()].copy_from_slice(FOUR);
        }
        fs::write(path, data)
    }

    /// Five-man archives are memory mapped. Replace them atomically and
    /// keep the underlying file immutable while any reader is active.
    pub fn load(path: impl AsRef<Path>) -> io::Result<Self> {
        let mut input = fs::File::open(path)?;
        let mut file = vec![0; 8];
        input.read_exact(&mut file)?;
        if file == storage::MAGIC {
            return storage::load(&input);
        }
        input.read_to_end(&mut file)?;
        if let Some(frame) = file.strip_prefix(distance::MAGIC) {
            return distance::load(frame);
        }
        let end = MAGIC.len() + BYTES;
        // Version 1 stored a redundant 24 KiB pawn table after the sliders.
        let (has_four, offset) = match file.get(..8) {
            Some(b"TB3WDL01") => (false, end + 24 * 1024),
            Some(b"TB4WDL01") => (true, end + 24 * 1024),
            Some(magic) if magic == MAGIC => (false, end),
            Some(magic) if magic == FOUR => (true, end),
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "unknown tablebase version",
                ));
            }
        };
        let four = if has_four && file.len() >= offset {
            dense::Dense::load(&file[offset..])?
        } else if !has_four && file.len() == offset {
            dense::Dense::default()
        } else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid tablebase size or version",
            ));
        };
        Ok(Self {
            four,
            distances: None,
            archive: None,
            bits: file[MAGIC.len()..end].to_vec(),
        })
    }

    fn won(&self, i: usize) -> bool {
        self.bits[i / 8] & (1 << (i % 8)) != 0
    }

    /// Outcome for the side to move. Unsupported positions return an error.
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
        match board.occupied().count() {
            4 => return self.probe_four(board, turn),
            5 => {
                return self
                    .archive
                    .as_ref()
                    .and_then(|a| a.wdl(self, board, turn))
                    .ok_or("five-man class unavailable");
            }
            6.. => return Err("expected at most five pieces including kings"),
            _ => (),
        }
        if board.pawns().any() {
            return probe_kpk(board.white(), board.black(), board.pawns(), turn)
                .ok_or("invalid pawn ending");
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
