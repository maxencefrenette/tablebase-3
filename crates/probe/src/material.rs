//! Canonical non-king pieces. N is the number of extras, independent of the
//! format used to store their outcomes. Kings are implicit.
use shakmaty::{
    Color,
    Color::*,
    Piece,
    Role::{self, *},
};
pub(crate) const ROLES: [Role; 5] = [Pawn, Knight, Bishop, Rook, Queen];

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Material<const N: usize>(pub(crate) [Piece; N]);

pub(crate) fn code(p: Piece) -> usize {
    2 * (p.role as usize - 1) + usize::from(p.color == Black)
}

impl<const N: usize> Material<N> {
    pub const IDS: usize = 10usize.pow(N as u32);
    const START: usize = (Self::IDS - 1) / 9;
    pub(crate) const END: usize = Self::START + Self::IDS;

    /// Non-kings in the same order as the squares in each index plane.
    pub fn pieces(self) -> [Piece; N] {
        self.0
    }

    pub fn with_kings(self) -> Vec<Piece> {
        let mut pieces = Vec::with_capacity(N + 2);
        pieces.extend([King.of(White), King.of(Black)]);
        pieces.extend(self.0);
        pieces
    }

    /// Prefer the more numerous side. With equal counts, the lowest
    /// unmatched role is white (the dense file's historical orientation).
    #[inline]
    pub(crate) fn reversed(pieces: &[Piece; N]) -> bool {
        if N == 2 {
            return pieces.iter().min_by_key(|&&p| code(p)).unwrap().color == Black;
        }
        let black = pieces.iter().filter(|p| p.color == Black).count();
        if 2 * black != N {
            return 2 * black > N;
        }
        for role in ROLES {
            let count = |color| pieces.iter().filter(|&&p| p == role.of(color)).count();
            let (a, b) = (count(White), count(Black));
            if a != b {
                return a < b;
            }
        }
        false
    }
    /// Normalize colors and sort the non-kings. Both kings are implicit.
    pub fn new(mut pieces: [Piece; N]) -> Self {
        assert!(pieces.iter().all(|p| p.role != King), "kings are implicit");
        if Self::reversed(&pieces) {
            for p in &mut pieces {
                p.color = !p.color;
            }
        }
        pieces.sort_unstable_by_key(|&p| code(p));
        Self(pieces)
    }
    /// Stable within a layer of N non-kings. Leading zeroes denote white pawns.
    pub fn id(self) -> usize {
        self.0.into_iter().fold(0, |n, p| n * 10 + code(p))
    }
    /// Disjoint across arities, including leading white pawns (digit zero).
    #[inline]
    pub fn key(self) -> usize {
        Self::START + self.id()
    }

    pub fn pawns(self) -> usize {
        self.0.iter().take_while(|p| p.role == Pawn).count()
    }
    pub fn name(self) -> String {
        material_name(&self.0)
    }
    /// All color-distinct classes in promotion dependency order.
    pub fn classes() -> Vec<Self> {
        fn enumerate<const N: usize>(
            pieces: &mut [Piece; N],
            i: usize,
            min: usize,
            out: &mut Vec<Material<N>>,
        ) {
            if i == N {
                if !Material::reversed(pieces) {
                    out.push(Material(*pieces))
                }
                return;
            }
            for k in min..10 {
                pieces[i] = ROLES[k / 2].of(if k % 2 == 0 { White } else { Black });
                enumerate(pieces, i + 1, k, out);
            }
        }
        let mut out = Vec::new();
        enumerate(&mut [Pawn.of(White); N], 0, 0, &mut out);
        out.sort_by_key(|m| (m.pawns(), m.id()));
        out
    }
}

// Coverage uses counts instead of the dense file's orientation, so names
// also work for positions outside the current archive.
pub(crate) fn key(a: u32, b: u32, na: u32, nb: u32) -> u32 {
    let (a, b) = if (na, a) >= (nb, b) { (a, b) } else { (b, a) };
    a << 15 | b
}

pub(crate) fn name(key: u32) -> String {
    let side = |n: u32| {
        let mut s = String::from("K");
        for (i, c) in b"PNBRQ".iter().map(|&b| b as char).enumerate().rev() {
            s.extend(std::iter::repeat_n(c, ((n >> (3 * i)) & 7) as usize));
        }
        s
    };
    format!("{}v{}", side(key >> 15), side(key & 32767))
}

/// Normalize color and piece ordering for benchmark keys (up to seven men).
pub fn material_name(pieces: &[Piece]) -> String {
    let side = |color| {
        pieces
            .iter()
            .filter(|p| p.color == color && p.role != Role::King)
            .map(|p| 1u32 << (3 * (p.role as u32 - 1)))
            .sum()
    };
    let count = |color| pieces.iter().filter(|p| p.color == color).count() as u32;
    name(key(
        side(Color::White),
        side(Color::Black),
        count(Color::White),
        count(Color::Black),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    fn check<const N: usize>(expected: usize) {
        let all = Material::<N>::classes();
        assert_eq!(all.len(), expected);
        assert!(all.windows(2).all(|p| p[0].pawns() <= p[1].pawns()));
        let mut ids = BTreeSet::new();
        let mut names = BTreeSet::new();
        for m in all {
            assert!(m.id() < Material::<N>::IDS && ids.insert(m.id()));
            assert!(names.insert(m.name()));
            let mut swapped = m.0.map(|p| p.role.of(!p.color));
            swapped.reverse();
            assert_eq!(Material::new(swapped), m);
        }
    }
    #[test]
    fn leading_pawns_do_not_alias_smaller_tables() {
        let pair = Material::new([Rook.of(White), Queen.of(Black)]);
        let triple = Material::new([Pawn.of(White), Rook.of(White), Queen.of(Black)]);
        assert_eq!(pair.id(), triple.id());
        assert_ne!(pair.key(), triple.key());
    }

    #[test]
    fn canonical_classes_and_promotion_order() {
        check::<1>(5);
        check::<2>(30);
        check::<3>(110);
        check::<4>(365);
    }
    #[test]
    fn names() {
        use shakmaty::{Color::*, Role::*};
        assert_eq!(
            material_name(&[
                Pawn.of(Black),
                Rook.of(Black),
                Pawn.of(Black),
                Pawn.of(White),
                Rook.of(White)
            ]),
            "KRPPvKRP"
        );
        assert_eq!(material_name(&[Knight.of(White), Queen.of(Black)]), "KQvKN");
    }
}
