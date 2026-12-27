use crate::{
    format::packet::{Plane, SIDE},
    index::Indexed,
    material::Material,
};
use shakmaty::{Bitboard, Color, Square, attacks};
pub(crate) fn king_win<const N: usize>(
    mat: Material<N>,
    i: usize,
    mask: Option<(&Plane, bool)>,
) -> Option<bool>
where
    Material<N>: Indexed<N>,
{
    let half = (i / SIDE) & 1;
    let packet = i / SIDE;
    let kings = [
        Square::new((i >> 6 & 63) as u32),
        Square::new((i & 63) as u32),
    ];
    let (from, other) = (kings[half], kings[1 - half]);
    let mut moves = attacks::king_attacks(from) & !attacks::king_attacks(other);
    if let Some((losses, transpose)) = mask {
        if transpose == (half == 0) {
            moves &= Bitboard(losses[other.to_usize()]);
        } else {
            for sq in moves {
                if losses[sq.to_usize()] >> other.to_usize() & 1 == 0 {
                    moves ^= sq;
                }
            }
        }
    }
    if moves.is_empty() {
        return Some(false);
    }
    let extra = mat.layout().planes[packet / 2].extra;
    let occ = extra.into_iter().collect::<Bitboard>() | other;
    moves &= !occ;
    for (sq, piece) in extra.into_iter().zip(mat.0) {
        if (piece.color == Color::Black) == (half == 0) {
            moves &= !attacks::attacks(sq, piece, occ);
        }
    }
    Some(moves.any())
}

// A legal loss with fewer than 100 plies left proves a win for
// adjacent placements of the other king, if a quiet move can reach it.
// Skip the whole packet at the horizon and on diagonal stabilizers.
pub fn by_king(others: &[u8], side: usize) -> Plane {
    let expand = |mask: u64| {
        let left = (mask >> 1) & 0x7f7f7f7f7f7f7f7f;
        let right = (mask << 1) & 0xfefefefefefefefe;
        let wide = mask | left | right;
        left | right | (wide << 8) | (wide >> 8)
    };
    let mut rows = [0u64; 64];
    for (i, &v) in others.iter().enumerate() {
        if v == 201 {
            return [0; 64];
        }
        if v & 1 != 0 && v != u8::MAX {
            if side == 1 {
                rows[i / 64] |= 1u64 << (i % 64);
            } else {
                rows[i % 64] |= 1u64 << (i / 64);
            }
        }
    }
    rows.map(expand)
}
