//! Sparse WDL for arbitrary material with 6–10 pieces. One sorted little-endian
//! word per proof: at most ten 6-bit squares, turn and two outcome bits.
use crate::{
    Wdl,
    format::{first_key, invalid},
    material::{ROLES, code, reversed},
};
use shakmaty::{
    Board,
    Color::{self, *},
    Piece,
    Role::King,
};
use std::io;

pub fn pieces(key: usize) -> io::Result<Vec<Piece>> {
    let n = (4..=8)
        .find(|&n| (first_key(n)..first_key(n + 1)).contains(&key))
        .ok_or_else(invalid)?;
    let mut id = key - first_key(n);
    let mut p = vec![King.of(White), King.of(Black)];
    for _ in 0..n {
        let digit = id % 10;
        p.push(ROLES[digit / 2].of(if digit.is_multiple_of(2) {
            White
        } else {
            Black
        }));
        id /= 10;
    }
    p[2..].reverse();
    if reversed(&p[2..]) || !p[2..].is_sorted_by_key(|&p| code(p)) {
        return Err(invalid());
    }
    Ok(p)
}

pub fn address(board: &Board, turn: Color) -> Option<(usize, u64)> {
    let n = board.occupied().count();
    if !(6..=10).contains(&n) || board.kings().count() != 2 {
        return None;
    }
    let mut extras = [King.of(White); 8];
    for (p, sq) in extras.iter_mut().zip(board.occupied() ^ board.kings()) {
        *p = board.piece_at(sq)?
    }
    let flip = reversed(&extras[..n - 2]);
    let mut cells = [(0, shakmaty::Square::A1); 10];
    let cells = &mut cells[..n];
    for (cell, sq) in cells.iter_mut().zip(board.occupied()) {
        let mut p = board.piece_at(sq)?;
        if flip {
            p.color = !p.color;
        }
        *cell = (code(p), if flip { sq.flip_vertical() } else { sq });
    }
    cells.sort_unstable();
    let id = cells[..n - 2]
        .iter()
        .fold(0, |v, (digit, _)| v * 10 + digit);
    let index = cells
        .iter()
        .fold(u64::from((turn == Black) ^ flip), |v, (_, sq)| {
            v << 6 | *sq as u64
        });
    Some((first_key(n - 2) + id, index))
}

pub fn word(index: u64, value: Wdl) -> [u8; 8] {
    (index << 2
        | match value {
            Wdl::Loss => 0,
            Wdl::Draw => 1,
            Wdl::Win => 2,
        })
    .to_le_bytes()
}

pub(crate) fn validate(data: &[u8], men: usize) -> io::Result<()> {
    let (rows, tail) = data.as_chunks::<8>();
    let mut prev = None;
    if !tail.is_empty() || rows.is_empty() {
        return Err(invalid());
    }
    for row in rows {
        let v = u64::from_le_bytes(*row);
        if v & 3 == 3 || v >> (6 * men + 3) != 0 || prev.is_some_and(|p| p >= v >> 2) {
            return Err(invalid());
        }
        prev = Some(v >> 2);
    }
    Ok(())
}
pub fn lookup(data: &[u8], index: u64) -> Option<Wdl> {
    let rows = data.as_chunks::<8>().0;
    let i = rows
        .binary_search_by_key(&index, |r| u64::from_le_bytes(*r) >> 2)
        .ok()?;
    Some(match rows[i][0] & 3 {
        0 => Wdl::Loss,
        1 => Wdl::Draw,
        _ => Wdl::Win,
    })
}
