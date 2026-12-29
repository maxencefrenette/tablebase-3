//! Fix all N pawns. A row holds the 64 black king locations for fixed squares
//! of the remaining officers (white first) and the white king, in that order.
//! Captures leave the class. Pawn pushes lead only to earlier slices.
//! The remaining edges are reversible and can be processed 64 at a time.

use shakmaty::{Bitboard, Board, Color, Color::*, Piece, Role, Role::*, Square, attacks};
use tablebase_probe::{Tablebase, Wdl};

pub(super) const fn rows<const N: usize>() -> usize {
    1 << (6 * (5 - N))
}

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
pub(super) struct Fixed<const N: usize> {
    pub pieces: [Piece; N],
    pub squares: [Square; N],
    pub mobile: [Option<Role>; 2],
}

impl<const N: usize> Fixed<N> {
    pub fn board(self) -> Board {
        let mut b = Board::empty();
        for (s, p) in self.squares.into_iter().zip(self.pieces) {
            b.set_piece_at(s, p);
        }
        b
    }

    pub fn place(self, b: &mut Board, i: usize) {
        let [a, d, wk] = squares::<N>(i);
        if let Some(role) = self.mobile[0] {
            b.set_piece_at(a, role.of(White));
        }
        if let Some(role) = self.mobile[1] {
            b.set_piece_at(d, role.of(Black));
        }
        b.set_piece_at(wk, King.of(White));
    }
}

// With one officer both candidates coincide. With no officers both
// coincide with the white king. This preserves occupancy in quiet().
fn squares<const N: usize>(i: usize) -> [Square; 3] {
    let last = if N == 4 { i } else { (i >> 6) & 63 };
    [i >> (6 * (4 - N)), last, i & 63].map(|x| Square::new(x as u32))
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

fn probe(tb: &Tablebase, b: &Board, bk: Square, side: Color) -> Option<Wdl> {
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
    .ok()
}

/// The side promoting in a four-pawn ending can choose a mobile queen.
/// A known queen ending bounds the defender's best result. The
/// other bound still allows all underpromotions. Tighten only unsettled
/// squares, after the restricted game has passed its own move checks.
pub(super) fn refine_promotion<const N: usize>(tb: &Tablebase, fixed: Fixed<N>, data: &mut Slice) {
    if N != 4 || tb.max_pieces() < 6 {
        return;
    }
    let Some(queen) = fixed.pieces.iter().find(|p| p.role == Queen) else {
        return;
    };
    let defender = !queen.color;
    let side = usize::from(defender == Black);
    let board = fixed.board();
    for (i, row) in data[side].iter_mut().enumerate() {
        let lower = row.value[1 - side];
        let upper = &mut row.value[side];
        let unresolved = (upper.win ^ lower.win) | (upper.loss ^ lower.loss);
        if unresolved == 0 {
            continue;
        }
        let mut b = board.clone();
        fixed.place(&mut b, i);
        for bk in Bitboard(unresolved) {
            let bit = 1 << bk.to_usize();
            match probe(tb, &b, bk, defender) {
                Some(Wdl::Loss) => {
                    assert_ne!(lower.loss & bit, 0);
                    upper.loss |= bit;
                    upper.win &= !bit;
                }
                Some(Wdl::Draw) => {
                    assert_eq!(lower.win & bit, 0);
                    upper.win &= !bit;
                }
                Some(Wdl::Win) => assert_ne!(upper.win & bit, 0),
                None => (),
            }
        }
    }
}

// For fixed pawns most captures lead to the same small set of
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
            c.add(
                1 << bk.to_usize(),
                probe(self.tb, b, bk, turn).expect("missing capture dependency"),
            )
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
                    out.add(
                        bits,
                        probe(self.tb, &child, to, White).expect("missing capture dependency"),
                    );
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
fn quiet<const BLACK: bool, const N: usize>(fixed: Fixed<N>, i: usize, next: &[Reach]) -> Reach {
    let [a, b, k] = squares::<N>(i);
    let mut occ = Bitboard::from_square(a) | b | k;
    for sq in fixed.squares {
        occ |= sq;
    }
    let (from, shift, side) = if BLACK {
        (b, 6, Black)
    } else {
        (a, 6 * (4 - N), White)
    };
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
    let Some(role) = fixed.mobile[usize::from(BLACK)] else {
        return reach;
    };
    let piece = role.of(side);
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
    pub ep: Option<(Bitboard, Square)>,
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
        if let Some((pawns, sq)) = self.ep {
            for pawn in pawns {
                let mut b = row.clone();
                b.discard_piece_at(self.from);
                b.discard_piece_at(pawn);
                b.set_piece_at(sq, Pawn.of(!mover));
                let reply = oracle.capture(&b, mover);
                extra.legal |= reply.legal;
                extra.win |= reply.win;
                extra.draw |= reply.draw;
            }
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

fn advance<const BLACK: bool, const N: usize>(
    fixed: Fixed<N>,
    base: &[Seed],
    child: &[Reach],
    old: &[Reach],
    out: &mut [Reach],
) -> bool {
    let mut changed = false;
    for i in 0..rows::<N>() {
        let prev = old[i];
        if prev.nonwin == prev.loss {
            out[i] = prev;
            continue;
        }
        let r = quiet::<BLACK, N>(fixed, i, child);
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
pub(super) fn solve<const N: usize>(
    oracle: &mut Oracle,
    fixed: Fixed<N>,
    pushes: &[Push],
    mut distances: Option<&mut super::Distances>,
) -> (Slice, Boundary) {
    let mut boundary: Boundary = std::array::from_fn(|_| std::array::from_fn(|_| Vec::new()));
    let mut data: Slice = std::array::from_fn(|_| vec![Row::default(); rows::<N>()]);
    let mut old: [Vec<Reach>; 2] = std::array::from_fn(|_| vec![Reach::default(); rows::<N>()]);
    let mut next = old.clone();
    let mut seeds: [[Vec<Seed>; 2]; 2] =
        std::array::from_fn(|_| std::array::from_fn(|_| vec![Seed::default(); rows::<N>()]));
    let board = fixed.board();
    // An auxiliary promotion slice keeps the new queen immobile except
    // for captures. A missing quiet queen move must never create a
    // stalemate in its owner's favor. Keep checked positions terminal
    // when no restricted evasion exists, so real mates still cost zero
    // plies even at the end of the 100-ply horizon.
    let queen = fixed.pieces.iter().position(|p| p.role == Queen);
    let owner = queen.map(|j| usize::from(fixed.pieces[j].color == Black));
    let mut different = false;
    for i in 0..rows::<N>() {
        let mut row = board.clone();
        fixed.place(&mut row, i);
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
        for i in 0..rows::<N>() {
            if data[s][i].terminal == 0 {
                continue;
            }
            let reach = if s == 0 {
                quiet::<false, N>(fixed, i, &old[1])
            } else {
                quiet::<true, N>(fixed, i, &old[0])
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
                for i in 0..rows::<N>() {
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
            let a = advance::<false, N>(fixed, &base[0], &old[1], &old[0], &mut next[0]);
            let b = advance::<true, N>(fixed, &base[1], &old[0], &old[1], &mut next[1]);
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
            for i in 0..rows::<N>() {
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
            let mut row = board.clone();
            fixed.place(&mut row, i);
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

    #[test]
    fn queen_probe_only_tightens_the_defenders_bound() {
        use shakmaty::Square::*;
        use tablebase_probe::{BYTES, compression::slices, format};

        // A synthetic KQPvKPP packet with a different answer at each
        // square. The fourth square is unknown, even after promotion.
        let bit = |sq: Square| 1u64 << sq.to_usize();
        let valid = bit(E7) | bit(F7) | bit(G7) | bit(F6);
        let family = slices::Family {
            mobile: [None, Some(Queen)],
            white_pawns: 2,
        };
        let layer = family
            .encode(|i| {
                let mut rows = [slices::Row::default(); 64];
                if i == 2 * ((D7.to_usize() - 8) * 64 + C1.to_usize()) {
                    rows[E4.to_usize()] = slices::Row {
                        valid,
                        win: bit(F7),
                        loss: bit(G7),
                        draw: bit(E7),
                        ..Default::default()
                    };
                }
                rows
            })
            .unwrap();
        let book = slices::Codebook::train(std::iter::once(&layer)).unwrap();
        let payload = slices::pack(vec![([A4, B4], book.write(&layer, true).unwrap())]).unwrap();
        let fixed = Fixed {
            pieces: [
                Pawn.of(White),
                Pawn.of(White),
                Pawn.of(Black),
                Queen.of(Black),
            ],
            squares: [A4, B4, D7, C1],
            mobile: [None; 2],
        };
        let m = tablebase_probe::material::Material::new(fixed.pieces);
        let mut records = Tablebase::from_sliders(&[0; BYTES], None)
            .records()
            .to_vec();
        records.extend(format::record(m.key(), format::Kind::Slices, &payload));
        let tb = Tablebase::from_records(records).unwrap();
        let mut data: Slice = std::array::from_fn(|_| vec![Row::default(); 64]);
        let lower = Value {
            win: 0,
            loss: valid,
        };
        data[0][E4.to_usize()].value = [
            Value {
                win: valid,
                loss: 0,
            },
            lower,
        ];
        refine_promotion(&tb, fixed, &mut data);
        let [upper, unchanged] = data[0][E4.to_usize()].value;
        assert_eq!(upper.win, bit(F7) | bit(F6));
        assert_eq!(upper.loss, bit(G7));
        assert_eq!(unchanged, lower);
    }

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
