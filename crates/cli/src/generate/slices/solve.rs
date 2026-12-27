//! Fix two pawns. A row holds the 64 black king locations for fixed squares
//! of the white and black officers and the white king, in that order.
//! Captures leave the class. Pawn pushes lead only to earlier slices.
//! The remaining edges are reversible and can be processed 64 at a time.

use shakmaty::{Bitboard, Board, Color, Color::*, Piece, Role, Role::*, Square, attacks};
use tablebase_probe::{Tablebase, Wdl};

pub(super) const ROWS: usize = 64 * 64 * 64;

#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(super) struct Value {
    pub win: u64,
    pub loss: u64,
}

#[derive(Clone, Copy, Default)]
pub(super) struct Row {
    pub valid: u64,
    pub value: [Value; 2],
    pub captures: Value,
    pub terminal: u64,
}

pub(super) type Boundary = [[Vec<u64>; 2]; 2];
pub(super) type Slice = [Vec<Row>; 2];

#[derive(Clone, Copy)]
pub(super) struct Fixed {
    pub pieces: [Piece; 2],
    pub squares: [Square; 2],
    pub mobile: [Role; 2],
}

impl Fixed {
    pub fn board(self) -> Board {
        let mut b = Board::empty();
        for (s, p) in self.squares.into_iter().zip(self.pieces) {
            b.set_piece_at(s, p);
        }
        b
    }
}

pub(super) fn squares(i: usize) -> [Square; 3] {
    [i >> 12, (i >> 6) & 63, i & 63].map(|x| Square::new(x as u32))
}

// A black king may interpose on a line to the white king. It cannot
// interpose on an adjacent check, a pawn attack or a knight check.
fn legal(b: &Board) -> [u64; 2] {
    let wk = b.king_of(White).unwrap();
    let vacant = !(b.occupied() | attacks::king_attacks(wk));
    let mut white = vacant;
    for from in b.white() ^ wk {
        white &= !b.attacks_from(from);
    }
    let mut black = vacant;
    for from in b.attacks_to(wk, Black, b.occupied()) {
        black &= attacks::between(wk, from);
    }
    [white.0, black.0]
}

#[derive(Default, Copy, Clone)]
struct Child {
    legal: u64,
    win: u64,
    draw: u64,
}

impl Child {
    fn add(&mut self, bits: u64, wdl: Wdl) {
        self.legal |= bits;
        match wdl {
            Wdl::Loss => self.win |= bits,
            Wdl::Draw => self.draw |= bits,
            Wdl::Win => (),
        }
    }
}

fn probe(tb: &Tablebase, b: &Board, bk: Square, side: Color) -> Wdl {
    tb.probe_wdl_stockfish(
        b.white().0,
        (b.black() | bk).0,
        b.pawns().0,
        b.knights().0,
        b.bishops().0,
        b.rooks().0,
        b.queens().0,
        (b.kings() | bk).0,
        i32::from(side == Black),
        64,
    )
    .expect("missing capture dependency")
}

// For a fixed pawn pair most captures lead to the same small set of
// five-man rows, regardless of the location from which the capturer came.
pub(super) struct Oracle<'a> {
    tb: &'a Tablebase,
    cache: Vec<(u64, Child)>,
}

impl<'a> Oracle<'a> {
    pub fn new(tb: &'a Tablebase) -> Self {
        Self {
            tb,
            cache: vec![Default::default(); 1 << 18],
        }
    }
    fn capture(&mut self, b: &Board, turn: Color) -> Child {
        let mut key = 1 + u64::from(turn == Black);
        for sq in b.occupied() {
            let p = b.piece_at(sq).unwrap();
            key = (key << 10)
                | (u64::from(p.color == Black) << 9)
                | ((p.role as u64) << 6)
                | sq.to_usize() as u64;
        }
        let slot = &mut self.cache[(key.wrapping_mul(0x9e3779b97f4a7c15) >> (64 - 18)) as usize];
        if slot.0 == key {
            return slot.1;
        }
        let mut c = Child::default();
        for bk in Bitboard(legal(b)[usize::from(turn == Black)]) {
            c.add(1 << bk.to_usize(), probe(self.tb, b, bk, turn))
        }
        *slot = (key, c);
        c
    }

    fn captures(&mut self, b: &Board, turn: Color, valid: u64) -> Child {
        let mut out = Child::default();
        for to in b.by_color(!turn) & !b.kings() {
            if turn == Black {
                let bits = valid & attacks::king_attacks(to).0;
                if bits != 0 && b.attacks_to(to, White, b.occupied()).is_empty() {
                    let mut child = b.clone();
                    child.discard_piece_at(to);
                    out.add(bits, probe(self.tb, &child, to, White));
                }
            }
            for from in b.attacks_to(to, turn, b.occupied()) {
                let mask = valid & !attacks::between(from, to).0;
                if mask == 0 {
                    continue;
                }
                let mut child = b.clone();
                let piece = child.remove_piece_at(from).unwrap();
                let roles = if piece.role == Pawn && Bitboard::BACKRANKS.contains(to) {
                    &[Queen, Rook, Bishop, Knight][..]
                } else {
                    std::slice::from_ref(&piece.role)
                };
                for &role in roles {
                    child.set_piece_at(to, role.of(turn));
                    let exit = self.capture(&child, !turn);
                    out.legal |= mask & exit.legal;
                    out.win |= mask & exit.win;
                    out.draw |= mask & exit.draw;
                }
            }
        }
        out
    }
}

// Two bitsets suffice for quiet moves. A child loss allows a win, a
// non-winning child prevents a loss. Illegal squares have both bits clear.
#[derive(Copy, Clone, Default, PartialEq, Eq)]
struct Reach {
    loss: u64,
    nonwin: u64,
}
impl Reach {
    #[inline(always)]
    fn include(&mut self, other: Self, mask: u64) {
        self.loss |= other.loss & mask;
        self.nonwin |= other.nonwin & mask;
    }
}

#[inline(always)]
fn expand(x: u64) -> u64 {
    let sides = ((x & 0xfefefefefefefefe) >> 1) | ((x & 0x7f7f7f7f7f7f7f7f) << 1);
    sides | ((x | sides) << 8) | ((x | sides) >> 8)
}

#[inline]
fn quiet<const BLACK: bool>(fixed: Fixed, i: usize, next: &[Reach]) -> Reach {
    let [a, b, k] = squares(i);
    let occ = Bitboard::from_square(a) | b | k | fixed.squares[0] | fixed.squares[1];
    let (from, shift, side) = if BLACK { (b, 6, Black) } else { (a, 12, White) };
    let mut reach = Reach::default();
    if BLACK {
        let r = next[i];
        reach.loss = expand(r.loss);
        reach.nonwin = expand(r.nonwin);
    } else {
        for dest in attacks::king_attacks(k) & !occ {
            reach.include(next[(i & !63) | dest.to_usize()], !0);
        }
    }
    let piece = fixed.mobile[usize::from(BLACK)].of(side);
    for dest in attacks::attacks(from, piece, occ) & !occ {
        let j = i ^ ((from.to_usize() ^ dest.to_usize()) << shift);
        // A black king between a slider and its destination blocks the
        // move. The child masks already exclude the destination itself.
        reach.include(next[j], !attacks::between(from, dest).0);
    }
    reach
}

/// A pawn move from this slice. A double push can give an extra capture
/// to the opposing pawn, even when the ordinary child would be stalemate.
pub(super) struct Push<'a> {
    pub from: Square,
    pub to: Square,
    pub side: usize,
    pub between: u64,
    pub ep: Option<(Square, Square)>,
    pub child: Option<&'a [Row]>,
}

impl Push<'_> {
    fn update(
        &self,
        oracle: &mut Oracle,
        row: &Board,
        i: usize,
        valid: u64,
        exits: &mut [Child; 2],
    ) {
        if row.occupied().contains(self.to) || row.occupied().0 & self.between != 0 {
            return;
        }
        let mask = valid & !self.between;
        let mover = if self.side == 0 { White } else { Black };
        let Some(children) = self.child else {
            // An unsolved promotion is a win for the favored side in
            // each extreme game. Only real, legal moves get this bound.
            let mut b = row.clone();
            b.discard_piece_at(self.from);
            b.set_piece_at(self.to, Pawn.of(mover));
            let bits = mask & legal(&b)[1 - self.side];
            for e in &mut *exits {
                e.legal |= bits;
            }
            exits[self.side].win |= bits;
            return;
        };
        let child = &children[i];
        let mask = mask & child.valid;
        if mask == 0 {
            return;
        }
        let mut extra = Child::default();
        if let Some((pawn, sq)) = self.ep {
            let mut b = row.clone();
            b.discard_piece_at(self.from);
            b.discard_piece_at(pawn);
            b.set_piece_at(sq, Pawn.of(!mover));
            extra = oracle.capture(&b, mover);
        }
        for (e, v) in exits.iter_mut().zip(child.value) {
            let win = v.win | extra.win;
            let loss = (v.loss | (child.terminal & extra.legal)) & !(extra.win | extra.draw);
            e.legal |= mask;
            e.win |= mask & loss;
            e.draw |= mask & !(loss | win);
        }
    }
}

#[derive(Default, Clone, Copy)]
struct Seed {
    win: u64,
    can_lose: u64,
}

fn advance<const BLACK: bool>(
    fixed: Fixed,
    base: &[Seed],
    child: &[Reach],
    old: &[Reach],
    out: &mut [Reach],
) -> bool {
    let mut changed = false;
    for i in 0..ROWS {
        let prev = old[i];
        if prev.nonwin == prev.loss {
            out[i] = prev;
            continue;
        }
        let r = quiet::<BLACK>(fixed, i, child);
        let new = Reach {
            loss: base[i].can_lose & !r.nonwin,
            nonwin: prev.nonwin & !(base[i].win | r.loss),
        };
        changed |= new != prev;
        out[i] = new;
    }
    changed
}

fn terminal_candidates(valid: [u64; 2], side: usize, exits: u64, owner: Option<usize>) -> u64 {
    let omit_stale = if owner == Some(side) {
        valid[1 - side]
    } else {
        0
    };
    valid[side] & !(exits | omit_stale)
}

// The two worlds award every unresolved exit to White and Black,
// respectively. Agreement certifies the exact WDL. Monotonicity of
// minimax suffices even with cycles because each wave has a ply bound.
pub(super) fn solve(
    oracle: &mut Oracle,
    fixed: Fixed,
    pushes: &[Push],
    mut distances: Option<&mut super::Distances>,
) -> (Slice, Boundary) {
    let mut boundary: Boundary = std::array::from_fn(|_| std::array::from_fn(|_| Vec::new()));
    let mut data: Slice = std::array::from_fn(|_| vec![Row::default(); ROWS]);
    let mut old: [Vec<Reach>; 2] = std::array::from_fn(|_| vec![Reach::default(); ROWS]);
    let mut next = old.clone();
    let mut seeds: [[Vec<Seed>; 2]; 2] =
        std::array::from_fn(|_| std::array::from_fn(|_| vec![Seed::default(); ROWS]));
    let board = fixed.board();
    // An auxiliary promotion slice keeps the new queen immobile except
    // for captures. A missing quiet queen move must never create a
    // stalemate in its owner's favor. Keep checked positions terminal
    // when no restricted evasion exists, so real mates still cost zero
    // plies even at the end of the 100-ply horizon.
    let queen = fixed.pieces.iter().position(|p| p.role == Queen);
    let owner = queen.map(|j| usize::from(fixed.pieces[j].color == Black));
    let mut different = false;
    for i in 0..ROWS {
        let [a, b, k] = squares(i);
        let mut row = board.clone();
        row.set_piece_at(a, fixed.mobile[0].of(White));
        row.set_piece_at(b, fixed.mobile[1].of(Black));
        row.set_piece_at(k, King.of(White));
        if row.occupied().count() != 5 {
            continue;
        }
        let valid = legal(&row);
        for (s, turn) in [White, Black].into_iter().enumerate() {
            if valid[s] == 0 {
                continue;
            }
            let exit = oracle.captures(&row, turn, valid[s]);
            let line = &mut data[s][i];
            line.valid = valid[s];
            line.captures = Value {
                win: exit.win,
                loss: exit.draw & !exit.win,
            };
            let mut exits = [exit; 2];
            for p in pushes {
                if s == p.side {
                    p.update(oracle, &row, i, valid[s], &mut exits)
                }
            }
            line.terminal = terminal_candidates(valid, s, exits[0].legal, owner);
            for w in 0..2 {
                let e = exits[w];
                seeds[w][s][i] = Seed {
                    win: e.win,
                    can_lose: valid[s] & !(e.draw | e.win),
                };
            }
            different |= exits[0].win != exits[1].win
                || (exits[0].draw | exits[0].win) != (exits[1].draw | exits[1].win);
            old[s][i].nonwin = valid[s];
        }
    }
    for s in 0..2 {
        for i in 0..ROWS {
            if data[s][i].terminal == 0 {
                continue;
            }
            let reach = if s == 0 {
                quiet::<false>(fixed, i, &old[1])
            } else {
                quiet::<true>(fixed, i, &old[0])
            };
            let terminal = data[s][i].terminal & !reach.nonwin;
            data[s][i].terminal = terminal;
            let stale = terminal & data[1 - s][i].valid;
            for seed in &mut seeds {
                seed[s][i].can_lose &= !stale;
            }
            old[s][i].loss = terminal & !stale;
        }
    }
    for w in 0..2 {
        if owner == Some(w) {
            continue;
        }
        if w == 1 && owner.is_none() {
            for s in 0..2 {
                for i in 0..ROWS {
                    let r = &data[s][i];
                    old[s][i] = Reach {
                        nonwin: r.valid,
                        loss: r.terminal & !data[1 - s][i].valid,
                    };
                }
            }
        }
        let base = &seeds[w];
        for d in 1..=100 {
            let a = advance::<false>(fixed, &base[0], &old[1], &old[0], &mut next[0]);
            let b = advance::<true>(fixed, &base[1], &old[0], &old[1], &mut next[1]);
            if let Some(ref mut dtz) = distances {
                dtz.wave(
                    w,
                    d,
                    old[1]
                        .iter()
                        .zip(&next[1])
                        .map(|(p, q)| (p.loss ^ q.loss) | (p.nonwin ^ q.nonwin)),
                );
            }
            if d == 100 {
                for s in 0..2 {
                    boundary[w][s] = old[s]
                        .iter()
                        .zip(&next[s])
                        .map(|(a, b)| (a.nonwin ^ b.nonwin) | (a.loss ^ b.loss))
                        .collect();
                    if !different {
                        boundary[1 - w][s] = boundary[w][s].clone()
                    }
                }
            }
            std::mem::swap(&mut old, &mut next);
            if !a && !b {
                break;
            }
        }
        for s in 0..2 {
            for i in 0..ROWS {
                let line = &mut data[s][i];
                line.value[w] = Value {
                    win: line.valid & !old[s][i].nonwin,
                    loss: old[s][i].loss,
                };
                if !different {
                    line.value[1 - w] = line.value[w]
                }
            }
        }
        if !different {
            break;
        }
    }
    // Optimistic promotion bound: all four promotions could win, unless
    // the defender has a certified immediate capture against every choice.
    if let (Some(j), Some(o)) = (queen, owner) {
        for r in &mut data[o] {
            r.value[o] = Value {
                win: r.valid,
                loss: 0,
            };
        }
        let s = 1 - o;
        for (i, line) in data[s].iter_mut().enumerate() {
            if line.valid == 0 {
                continue;
            }
            let [a, b, k] = squares(i);
            let mut row = board.clone();
            row.set_piece_at(a, fixed.mobile[0].of(White));
            row.set_piece_at(b, fixed.mobile[1].of(Black));
            row.set_piece_at(k, King.of(White));
            let mut win = line.captures.win;
            let mut save = win | line.captures.loss;
            for role in [Rook, Bishop, Knight] {
                if save == 0 {
                    break;
                }
                row.set_piece_at(fixed.squares[j], role.of(fixed.pieces[j].color));
                let e = oracle.captures(&row, if s == 0 { White } else { Black }, save);
                win &= e.win;
                save &= e.win | e.draw;
            }
            line.value[o] = Value {
                win,
                loss: line.valid & !save,
            };
        }
    }
    (data, boundary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use shakmaty::{CastlingMode, Chess, Position, fen::Fen};
    // The promoted queen is deliberately immobile in the lower game.
    // That restriction must not artificially add one ply to a real mate.
    #[test]
    fn queen_owner_mate_is_terminal_even_at_the_horizon() {
        let p: Chess = "Q7/8/1p6/8/8/6k1/R7/5r1K w - - 0 1"
            .parse::<Fen>()
            .unwrap()
            .into_position(CastlingMode::Standard)
            .unwrap();
        assert!(p.is_checkmate());
        let mut b = p.board().clone();
        let bk = b.king_of(Black).unwrap();
        b.discard_piece_at(bk);
        assert_ne!(
            terminal_candidates(legal(&b), 0, 0, Some(0)) & Bitboard::from_square(bk).0,
            0
        );
    }
    #[test]
    fn no_restricted_move_does_not_entitle_queen_owner_to_stalemate() {
        assert_eq!(terminal_candidates([7, 5], 0, 0, Some(0)), 2);
        assert_eq!(terminal_candidates([7, 5], 0, 2, Some(0)), 0);
        assert_eq!(terminal_candidates([7, 5], 0, 0, None), 7);
    }
}
