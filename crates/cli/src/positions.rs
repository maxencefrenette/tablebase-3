//! Material parsing and random legal positions shared by both benchmarks.
use fastrand::Rng;
use shakmaty::{
    CastlingMode, Chess,
    Color::{Black, White},
    Piece, Setup, Square,
};
pub(super) use tablebase_3::config::material;
pub(super) fn sample(rng: &mut Rng, pieces: &[Piece]) -> Chess {
    'retry: loop {
        let mut setup = Setup::empty();
        setup.turn = if rng.bool() { White } else { Black };
        for &piece in pieces {
            let square = Square::new(rng.u32(0..64));
            if setup.board.occupied().contains(square) {
                continue 'retry;
            }
            setup.board.set_piece_at(square, piece);
        }
        if let Ok(pos) = setup.position(CastlingMode::Standard) {
            return pos;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use shakmaty::{Position, Role::*};

    #[test]
    fn table_filter() {
        assert_eq!(
            material("kqVkr").unwrap(),
            [
                King.of(White),
                Queen.of(White),
                King.of(Black),
                Rook.of(Black)
            ]
        );
        for invalid in ["", "Kv", "QvK", "KKvK", "KXvK", "KPPPPPPPPPvKR", "KvKvK"] {
            assert!(material(invalid).is_err(), "{invalid}");
        }
    }

    #[test]
    fn random_positions_keep_material() {
        let mut rng = Rng::with_seed(42);
        for table in ["KvK", "KvKP", "KNNvK", "KPvKP", "KQvKR"] {
            let pieces = material(table).unwrap();
            for _ in 0..100 {
                let pos = sample(&mut rng, &pieces);
                let mut expected = pieces.clone();
                for sq in pos.board().occupied() {
                    let piece = pos.board().piece_at(sq).unwrap();
                    expected.swap_remove(expected.iter().position(|&p| p == piece).unwrap());
                }
                assert!(expected.is_empty());
            }
        }
    }
}
