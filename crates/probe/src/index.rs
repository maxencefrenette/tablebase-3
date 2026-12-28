//! One plane per symmetry orbit of the non-kings. The solver always
//! indexes by side, white king, black king. File adapters handle wire order.
use crate::material::{Material, ROLES};
use shakmaty::{Board, Color, Color::*, Role::Pawn, Square};
use std::sync::OnceLock;

pub const PLANE: usize = 8192;
/// Each supported arity owns a cache of layouts. Cache entries are shared
/// across classes with the same pawn directions and identical-piece groups.
pub trait Indexed<const N: usize> {
    fn layout(self) -> &'static Layout<N>;
}

// Bits 0..1 count pawns. Each adjacent identical pair sets one more
// bit, followed by the black pawn flag. With two or three extras the
// normalized side with fewer pieces has at most one pawn.
#[inline]
fn shape<const N: usize>(m: Material<N>) -> usize {
    let mut id = m.pawns();
    for i in 1..N {
        id |= usize::from(m.0[i] == m.0[i - 1]) << (i + 1);
    }
    id | (usize::from(m.0.contains(&Pawn.of(Black))) << (N + 1))
}

impl Indexed<2> for Material<2> {
    fn layout(self) -> &'static Layout<2> {
        static CACHE: [OnceLock<Layout<2>>; 16] = [const { OnceLock::new() }; 16];
        CACHE[shape(self)].get_or_init(|| Layout::new(self))
    }
}
impl Indexed<3> for Material<3> {
    fn layout(self) -> &'static Layout<3> {
        static CACHE: [OnceLock<Layout<3>>; 32] = [const { OnceLock::new() }; 32];
        CACHE[shape(self)].get_or_init(|| Layout::new(self))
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
fn key<const N: usize>(p: [Square; N]) -> usize {
    p.into_iter().fold(0, |n, s| 64 * n + s.to_usize())
}

#[derive(Clone, Copy)]
pub struct Plane<const N: usize> {
    pub extra: [Square; N],
    /// Bit t marks a non-identity transform fixing the set of extras.
    /// Identical pieces can admit several such transforms.
    pub symmetries: u8,
}

pub struct Layout<const N: usize> {
    pub planes: Vec<Plane<N>>,
    // Plane number, eight stabilizer bits, then three inverse transform bits.
    map: Vec<u32>,
}

impl<const N: usize> Layout<N> {
    fn new(m: Material<N>) -> Self {
        let np = m.pawns();
        let mut planes = Vec::new();
        let mut map = vec![u32::MAX; 64usize.pow(N as u32)];
        let transforms = if np == 0 { 8 } else { 2 };
        // Enumerate in lexicographic order to preserve archive offsets.
        'placement: for k in 0..map.len() {
            let p: [Square; N] =
                std::array::from_fn(|i| Square::new(((k >> (6 * (N - 1 - i))) & 63) as u32));
            for (i, &s) in p.iter().enumerate() {
                if p[..i].contains(&s) || (i < np && !(1..7).contains(&s.rank().to_usize())) {
                    continue 'placement;
                }
            }
            let mut symmetries = 0;
            for t in 0..transforms {
                let mut q = p.map(|s| transform(s, t));
                let mut i = 0;
                for group in m.0.chunk_by(|a, b| a == b) {
                    q[i..i + group.len()].sort_unstable();
                    i += group.len();
                }
                if q < p {
                    continue 'placement;
                }
                if t != 0 && q == p {
                    symmetries |= 1 << t
                }
            }
            planes.push(Plane {
                extra: p,
                symmetries,
            });
        }
        if np != 0 {
            planes.sort_by_cached_key(|p| {
                std::cmp::Reverse(
                    m.0.iter()
                        .zip(p.extra)
                        .take(np)
                        .map(|(piece, s)| {
                            let rank = s.rank().to_usize();
                            if piece.color == White { rank } else { 7 - rank }
                        })
                        .sum::<usize>(),
                )
            });
        }
        // Register every permutation of indistinguishable pieces.
        fn register<const N: usize>(
            map: &mut [u32],
            m: Material<N>,
            mut p: [Square; N],
            i: usize,
            entry: u32,
        ) {
            if i == N {
                map[key(p)] = entry;
                return;
            }
            for j in i..N {
                if m.0[i] != m.0[j] {
                    break;
                }
                p.swap(i, j);
                register(map, m, p, i + 1, entry);
                p.swap(i, j);
            }
        }
        for (i, plane) in planes.iter().enumerate() {
            for t in 0..transforms {
                let inv = match t {
                    5 => 6,
                    6 => 5,
                    _ => t,
                };
                let entry =
                    ((i as u32) << 11) | (u32::from(plane.symmetries) << 3) | u32::from(inv);
                register(&mut map, m, plane.extra.map(|s| transform(s, t)), 0, entry);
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
    pub fn index(&self, extra: [Square; N], kings: [Square; 2], turn: Color) -> usize {
        let entry = self.map[key(extra)];
        debug_assert_ne!(entry, u32::MAX);
        let kings = kings.map(|s| transform(s, entry as u8 & 7));
        (entry as usize >> 11) * PLANE + offset(kings, turn, (entry >> 3) as u8)
    }
}

#[inline]
pub fn canonical(kings: [Square; 2], mut symmetries: u8) -> [Square; 2] {
    let mut best = kings;
    while symmetries != 0 {
        let t = symmetries.trailing_zeros() as u8;
        best = best.min(kings.map(|s| transform(s, t)));
        symmetries &= symmetries - 1;
    }
    best
}
#[inline]
pub fn offset(kings: [Square; 2], turn: Color, symmetries: u8) -> usize {
    usize::from(turn == Black) * 4096 + key(canonical(kings, symmetries))
}
pub(crate) fn coordinates<const N: usize>(
    board: &Board,
    mut turn: Color,
) -> (Material<N>, [Square; N], [Square; 2], Color) {
    const { assert!(N == 2 || N == 3) }
    // Bit planes for the role index in ROLES. Pawns are 000, knights
    // 001, bishops 010, rooks 011 and queens 100. Sort by material code
    // with the square in the low bits to keep identical pieces together.
    let low = board.knights() | board.rooks();
    let mid = board.bishops() | board.rooks();
    let mut squares = (board.occupied() ^ board.kings()).into_iter();
    let mut men = [(); N].map(|_| {
        let sq = squares.next().unwrap();
        let role = u32::from(low.contains(sq))
            | (u32::from(mid.contains(sq)) << 1)
            | (u32::from(board.queens().contains(sq)) << 2);
        (role << 7) | (u32::from(board.black().contains(sq)) << 6) | u32::from(sq)
    });
    let mut kings = [board.king_of(White).unwrap(), board.king_of(Black).unwrap()];
    // Same canonical orientation as Material::reversed for two or three
    // extra pieces. If counts tie, the lowest material code goes first.
    let reverse = if N == 2 {
        men[0].min(men[1]) & 64 != 0
    } else {
        board.black().count() > 2
    };
    if reverse {
        for man in &mut men {
            *man ^= 64 | 56; // Exchange colors and reflect the rank.
        }
        kings.reverse();
        kings = kings.map(Square::flip_vertical);
        turn = !turn;
    }
    men.sort_unstable();
    let pieces =
        men.map(|man| ROLES[(man >> 7) as usize].of(if man & 64 == 0 { White } else { Black }));
    (
        Material(pieces),
        men.map(|man| Square::new(man & 63)),
        kings,
        turn,
    )
}

/// Canonical slot of a legal board with N non-kings.
pub fn address<const N: usize>(board: &Board, turn: Color) -> (Material<N>, usize)
where
    Material<N>: Indexed<N>,
{
    let (m, p, kings, side) = coordinates(board, turn);
    (m, m.layout().index(p, kings, side))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bitboard_coordinates_preserve_material_and_colors() {
        fn check<const N: usize>(squares: [Square; N]) {
            for mat in Material::<N>::classes() {
                let mut board = Board::empty();
                board.set_piece_at(Square::A1, shakmaty::Role::King.of(White));
                board.set_piece_at(Square::B8, shakmaty::Role::King.of(Black));
                for (sq, piece) in squares.into_iter().zip(mat.pieces()) {
                    board.set_piece_at(sq, piece);
                }
                for _ in 0..2 {
                    let (m, extra, kings, side) = coordinates::<N>(&board, White);
                    assert_eq!(m, mat);
                    let mut expected = board.clone();
                    if side == Black {
                        expected.mirror();
                    }
                    assert_eq!(kings, [White, Black].map(|c| expected.king_of(c).unwrap()));
                    for (sq, piece) in extra.into_iter().zip(m.pieces()) {
                        assert_eq!(expected.remove_piece_at(sq), Some(piece));
                    }
                    board.mirror();
                }
            }
        }
        check([Square::D5, Square::B2]);
        check([Square::G6, Square::B4, Square::F2]);
    }

    fn check_shapes<const N: usize>() {
        let classes = Material::<N>::classes();
        for &a in &classes {
            for &b in &classes {
                if shape(a) != shape(b) {
                    continue;
                }
                for i in 0..N {
                    let pawn = |p: shakmaty::Piece| (p.role == Pawn).then_some(p.color);
                    assert_eq!(pawn(a.0[i]), pawn(b.0[i]));
                    for j in 0..i {
                        assert_eq!(a.0[i] == a.0[j], b.0[i] == b.0[j]);
                    }
                }
            }
        }
    }

    #[test]
    fn cached_layouts_preserve_geometry() {
        check_shapes::<2>();
        check_shapes::<3>();
    }

    #[test]
    fn identical_pair_with_multiple_symmetries() {
        let mat = Material::new([shakmaty::Role::Bishop.of(White); 2]);
        let layout = mat.layout();
        let extra = [Square::A1, Square::H8];
        let kings = [Square::C3, Square::G7];
        let expected = layout.index(extra, kings, White);
        assert_eq!(layout.planes[expected / PLANE].symmetries.count_ones(), 3);
        for t in 0..8 {
            let mut pair = extra.map(|s| transform(s, t));
            pair.reverse();
            assert_eq!(
                layout.index(pair, kings.map(|s| transform(s, t)), White),
                expected
            );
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
                                assert_eq!(slot, i * PLANE + offset(kings, side, plane.symmetries));
                            }
                        }
                    }
                }
            }
        }
    }
}
