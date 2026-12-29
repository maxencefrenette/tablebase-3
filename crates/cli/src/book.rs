//! Fixed-width 10-piece Fishtest book.
use crate::{Result, workspace_root};
use shakmaty::{Chess, Color::*, Position, Role, Square};
use std::{fs, path::Path};
mod extract;
mod storage;
pub(crate) use storage::Book;
pub(crate) const BOOK: &str = "data/opening_book/fishtest-10.parquet";

const PIECES: usize = 10;
const SLOTS: usize = PIECES - 2;

// PNBRQ counts, mover first. Pawns from both sides precede the officers.
const ORDER: [usize; 10] = [0, 5, 1, 2, 3, 4, 6, 7, 8, 9];
const CORNERS: [Square; 4] = [Square::A1, Square::H1, Square::A8, Square::H8];
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Row {
    counts: [u8; 10],
    squares: [u8; SLOTS],
    state: u32,
    kings: [u8; 2],
    fullmove: u32,
}
impl Row {
    fn pack(pos: &Chess) -> Self {
        let board = pos.board();
        let sides = [pos.turn(), !pos.turn()];
        let flip = if pos.turn() == Black { 56 } else { 0 };
        let kings = sides.map(|c| board.king_of(c).unwrap() as u8 ^ flip);
        let mut counts = [0; 10];
        let mut squares = [0; SLOTS];
        let mut start = 0;
        for j in ORDER {
            let piece = Role::ALL[j % 5].of(sides[j / 5]);
            let pieces = board.by_piece(piece);
            counts[j] = pieces.count() as u8;
            let end = start + pieces.count();
            let slots = &mut squares[start..end];
            for (x, sq) in slots.iter_mut().zip(pieces) {
                let sq = sq as u8 ^ flip;
                *x = sq % 8 * 8 + sq / 8;
            }
            slots.sort_unstable();
            if j == 5 {
                slots.reverse();
            }
            start = end;
        }
        let mut state = u32::from(pos.turn() == Black) | (pos.halfmoves() << 9);
        for (i, sq) in CORNERS.into_iter().enumerate() {
            state |= u32::from(pos.castles().castling_rights().contains(sq)) << (i + 1);
        }
        if let Some(ep) = pos.ep_square(shakmaty::EnPassantMode::Always) {
            state |= (ep.file().to_u32() + 1) << 5;
        }
        Self {
            counts,
            squares,
            state,
            kings,
            fullmove: pos.fullmoves().get(),
        }
    }
}

pub fn run(args: &[String]) -> Result<()> {
    let dir = workspace_root().join("data/opening_book");

    let mut count = 10_000_000;
    let mut jobs = 5;
    let mut flags = args.iter();
    while let Some(f) = flags.next() {
        match f.as_str() {
            "--positions" => count = flags.next().ok_or("missing position count")?.parse()?,
            "--jobs" => jobs = flags.next().ok_or("missing jobs")?.parse()?,
            "--help" | "-h" => {
                println!(
                    "Usage: tablebase-3 prepare-book [--positions N] [--jobs N]
Build data/opening_book/fishtest-10.parquet from 2026 tests in a pinned Fishtest LTC revision.
Take the first playable 10-piece position per game, keeping duplicates.
Defaults to 10 million starts and five parallel jobs. Requires curl and
downloads roughly 13 GB. Rerun after interruption to reuse completed files."
                );
                return Ok(());
            }
            _ => return Err(format!("unexpected option {f}").into()),
        }
    }
    if count == 0 || jobs == 0 {
        return Err("positions and jobs must be positive".into());
    }
    let work = dir.join(format!(".build-{PIECES}-{}", extract::REV));
    fs::create_dir_all(&work)?;
    let lock = fs::File::options()
        .create(true)
        .truncate(false)
        .write(true)
        .open(work.join("lock"))?;
    lock.try_lock()
        .map_err(|e| format!("cannot lock build directory: {e}"))?;
    let mut rows = extract::collect(&work, count, jobs)?;
    let path = workspace_root().join(BOOK);
    let temp = work.join("book.tmp");
    if temp.try_exists()? {
        fs::remove_file(&temp)?;
    }
    rows.sort_unstable();
    storage::save(&temp, &rows, 19)?;
    let book = Book::open(&temp, |_| true)?;
    book.verify(&rows)?;
    println!(
        "{} positions | {} bytes",
        book.len(),
        temp.metadata()?.len()
    );
    drop(book);
    fs::rename(temp, path)?;
    fs::remove_dir_all(work)?;
    Ok(())
}
