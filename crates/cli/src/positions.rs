//! Material parsing and random legal positions shared by both benchmarks.
use fastrand::Rng;
use shakmaty::{
    CastlingMode, Chess,
    Color::{Black, White},
    Piece,
    Role::{self, King},
    Setup, Square,
};
pub(super) fn material(name: &str) -> Result<Vec<Piece>, &'static str> {
    let invalid = "expected a table like KQvKR, KBNvK or KPvK";
    let name = name.to_ascii_uppercase();
    let (white, black) = name.split_once('V').ok_or(invalid)?;
    if white.len() > 16 || black.len() > 16 {
        return Err(invalid);
    }
    let mut pieces = Vec::new();
    for (side, color) in [(white, White), (black, Black)] {
        if side.matches('P').count() > 8 {
            return Err(invalid);
        }
        pieces.push(King.of(color));
        for c in side.strip_prefix('K').ok_or(invalid)?.chars() {
            let role = Role::from_char(c).filter(|&r| r != King).ok_or(invalid)?;
            pieces.push(role.of(color));
        }
    }
    Ok(pieces)
}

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
