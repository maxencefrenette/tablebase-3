//! Index five-piece positions by the three non-kings, then turn and king pair.
//! The side with two or three non-kings is always White after normalization.
pub mod codec;
pub(crate) mod storage;
use shakmaty::{
    Board, Color,
    Color::{Black, White},
    Piece,
    Role::Pawn,
    Square,
};
use std::sync::OnceLock;
pub use storage::MAGIC;

pub const PLANE: usize = 2 * 64 * 64;
/// A row fixes all pieces except the normalized black king. Its 64
/// placements need 16 bytes in the two-bit WDL plane.
pub const ROW: usize = 16;
pub const WDL_FRAME: usize = 8192;
/// Number of slots covered by a WDL frame and its matching distance frame.
pub const FRAME: usize = 4 * WDL_FRAME;
pub const IDS: usize = 1000;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Material(pub [Piece; 3]);

fn code(p: Piece) -> usize {
    2 * (p.role as usize - 1) + usize::from(p.color == Black)
}

impl Material {
    pub fn new(mut pieces: [Piece; 3]) -> Self {
        pieces.sort_unstable_by_key(|&p| code(p));
        Self(pieces)
    }
    pub fn id(self) -> usize {
        let [a, b, c] = self.0.map(code);
        a * 100 + b * 10 + c
    }
    pub fn pawns(self) -> usize {
        self.0.iter().take_while(|p| p.role == Pawn).count()
    }
    pub fn name(self) -> String {
        super::material_name(&self.0)
    }
    pub fn classes() -> Vec<Self> {
        use shakmaty::Role::*;
        let roles = [Pawn, Knight, Bishop, Rook, Queen];
        let mut out = Vec::new();
        for a in roles {
            for b in roles.into_iter().filter(|&b| b >= a) {
                for c in roles {
                    out.push(Self::new([a.of(White), b.of(White), c.of(Black)]));
                    if c >= b {
                        out.push(Self::new([a.of(White), b.of(White), c.of(White)]));
                    }
                }
            }
        }
        out.sort_by_key(|m| (m.pawns(), m.id()));
        out
    }
    pub fn layout(self) -> &'static Layout {
        // Only equal pieces, pawn direction and pawn count affect geometry.
        static LAYOUTS: [OnceLock<Layout>; 32] = [const { OnceLock::new() }; 32];
        let [a, b, c] = self.0;
        let shape = self.pawns()
            | (usize::from(a == b) << 2)
            | (usize::from(b == c) << 3)
            | (usize::from(self.0.contains(&Pawn.of(Black))) << 4);
        LAYOUTS[shape].get_or_init(|| Layout::new(self))
    }

    fn sort(self, p: &mut [Square; 3]) {
        let [a, b, c] = self.0;
        if a == b && b == c {
            p.sort_unstable()
        } else if a == b && p[0] > p[1] {
            p.swap(0, 1)
        } else if b == c && p[1] > p[2] {
            p.swap(1, 2)
        }
    }

    fn progress(self, p: [Square; 3]) -> usize {
        self.0
            .into_iter()
            .zip(p)
            .take(self.pawns())
            .map(|(piece, s)| {
                if piece.color == White {
                    s.rank().to_usize()
                } else {
                    7 - s.rank().to_usize()
                }
            })
            .sum()
    }
}

#[inline]
pub fn transform(mut s: Square, t: u8) -> Square {
    if t & 1 != 0 {
        s = s.flip_horizontal();
    }
    if t & 2 != 0 {
        s = s.flip_vertical();
    }
    if t & 4 != 0 {
        s = s.flip_diagonal();
    }
    s
}

#[inline]
fn triple([a, b, c]: [Square; 3]) -> usize {
    (a.to_usize() * 64 + b.to_usize()) * 64 + c.to_usize()
}

#[derive(Clone, Copy)]
pub struct Plane {
    pub extra: [Square; 3],
    // A nontrivial stabilizer of an odd set of squares fixes a square,
    // so it can only be a reflection about one of the diagonals.
    pub mirror: u8,
}

pub struct Layout {
    pub planes: Vec<Plane>,
    map: Vec<u32>,
}

impl Layout {
    fn new(m: Material) -> Self {
        let mut planes = Vec::new();
        let mut map = vec![u32::MAX; 64 * 64 * 64];
        let np = m.pawns();
        let sym = if np == 0 { 8 } else { 2 };
        for a in Square::ALL {
            for b in Square::ALL {
                if a == b {
                    continue;
                }
                'triple: for c in Square::ALL {
                    let p = [a, b, c];
                    if a == c
                        || b == c
                        || p[..np]
                            .iter()
                            .any(|sq| !(1..7).contains(&sq.rank().to_usize()))
                    {
                        continue;
                    }
                    let mut mirror = 0;
                    for t in 0..sym {
                        let mut q = p.map(|s| transform(s, t));
                        m.sort(&mut q);
                        if q < p {
                            continue 'triple;
                        }
                        if q == p {
                            mirror = t;
                        }
                    }
                    planes.push(Plane { extra: p, mirror });
                }
            }
        }
        // Within a pawn arrangement reversible moves stay in the same
        // contiguous slice. Every pawn advance goes to a completed slice.
        if np != 0 {
            planes.sort_by_cached_key(|p| std::cmp::Reverse(m.progress(p.extra)));
        }
        let [a, b, c] = m.0;
        for (i, plane) in planes.iter().enumerate() {
            for t in 0..sym {
                let inv = match t {
                    5 => 6,
                    6 => 5,
                    _ => t,
                };
                let entry = ((i as u32) << 6) | (u32::from(plane.mirror) << 3) | u32::from(inv);
                let [x, y, z] = plane.extra.map(|s| transform(s, t));
                map[triple([x, y, z])] = entry;
                if a == b {
                    map[triple([y, x, z])] = entry;
                }
                if b == c {
                    map[triple([x, z, y])] = entry;
                }
                if a == b && b == c {
                    map[triple([y, z, x])] = entry;
                    map[triple([z, x, y])] = entry;
                    map[triple([z, y, x])] = entry;
                }
            }
        }
        Self { planes, map }
    }
    pub fn len(&self) -> usize {
        self.planes.len() * PLANE
    }
    pub fn is_empty(&self) -> bool {
        self.planes.is_empty()
    }

    #[inline]
    pub fn index(&self, extra: [Square; 3], kings: [Square; 2], turn: Color) -> usize {
        let entry = self.map[triple(extra)];
        debug_assert_ne!(entry, u32::MAX);
        let kings = kings.map(|s| transform(s, entry as u8 & 7));
        (entry as usize >> 6) * PLANE + offset(kings, turn, (entry >> 3) as u8 & 7)
    }
}

#[inline]
pub fn offset(mut kings: [Square; 2], turn: Color, mirror: u8) -> usize {
    if mirror != 0 {
        kings = kings.min(kings.map(|s| transform(s, mirror)));
    }
    usize::from(turn == Black) * 4096 + kings[0].to_usize() * 64 + kings[1].to_usize()
}

fn coordinates(board: &Board, mut turn: Color) -> (Material, [Square; 3], [Square; 2], Color) {
    let mut squares = (board.occupied() ^ board.kings()).into_iter();
    let mut p = [(); 3].map(|_| {
        let sq = squares.next().unwrap();
        (board.piece_at(sq).unwrap(), sq)
    });
    let mut kings = [board.king_of(White).unwrap(), board.king_of(Black).unwrap()];
    if board.black().count() > 2 {
        for (piece, sq) in &mut p {
            piece.color = !piece.color;
            *sq = sq.flip_vertical();
        }
        kings.reverse();
        kings = kings.map(Square::flip_vertical);
        turn = !turn;
    }
    p.sort_unstable_by_key(|(piece, _)| code(*piece));
    let m = Material(p.map(|(piece, _)| piece));
    (m, p.map(|(_, sq)| sq), kings, turn)
}

/// Canonical slot of a legal five-piece board.
pub fn address(board: &Board, turn: Color) -> (Material, usize) {
    let (m, p, kings, side) = coordinates(board, turn);
    (m, m.layout().index(p, kings, side))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn material_ids_and_promotion_order() {
        let all = Material::classes();
        assert_eq!(all.len(), 110);
        assert!(all.windows(2).all(|p| p[0].pawns() <= p[1].pawns()));
        let mut ids = BTreeSet::new();
        for mat in all {
            assert!(mat.id() < IDS && ids.insert(mat.id()));
            let [a, b, c] = mat.0;
            assert_eq!(mat, Material::new([c, a, b]));
        }
    }

    #[test]
    fn symmetries_and_identical_pieces_agree() {
        use shakmaty::Role::*;
        for pieces in [
            [Knight.of(White); 3],
            [Knight.of(White), Knight.of(White), Rook.of(Black)],
            [Bishop.of(Black), Rook.of(White), Rook.of(White)],
            [Pawn.of(White), Pawn.of(White), Pawn.of(Black)],
            [Pawn.of(Black), Rook.of(White), Queen.of(White)],
        ] {
            let m = Material::new(pieces);
            let layout = m.layout();
            let symmetries = if m.pawns() == 0 { 8 } else { 2 };
            for (i, plane) in layout.planes.iter().enumerate().step_by(197) {
                // Exercise both sides of the secondary king-pair reflection.
                for kings in [[Square::B8, Square::F3], [Square::A1, Square::H8]] {
                    for t in 0..symmetries {
                        let mut extra = plane.extra.map(|s| transform(s, t));
                        for j in [0, 1, 0] {
                            if m.0[j] == m.0[j + 1] {
                                extra.swap(j, j + 1);
                            }
                            for side in [White, Black] {
                                let slot =
                                    layout.index(extra, kings.map(|s| transform(s, t)), side);
                                assert_eq!(slot, i * PLANE + offset(kings, side, plane.mirror));
                            }
                        }
                    }
                }
            }
        }
    }
}
