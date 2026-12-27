//! Rules that can answer a probe or supplement a stored result.
use super::*;
mod bare_king;
mod captures;
mod king_moves;
pub(crate) mod kpk;
mod pawn_push;
pub(crate) use kpk::probe_kpk;
pub(crate) use {
    bare_king::bare_king, captures::captures, king_moves::king_win, pawn_push::pawn_win,
};
pub use {king_moves::by_king, pawn_push::single_push};

/// The stored position covers all non-EP moves. If EP is forced, ignore
/// the terminal value of the position with the right removed.
pub fn with_ep(
    pos: &Chess,
    lookup: impl Fn(&Chess) -> Result<Wdl, &'static str>,
) -> Result<Wdl, &'static str> {
    let regular = lookup(pos)?;
    if regular == Wdl::Win || pos.legal_ep_square().is_none() {
        return Ok(regular);
    }
    let moves = pos.legal_moves();
    let mut best = if moves.iter().all(|m| m.is_en_passant()) {
        Wdl::Loss
    } else {
        regular
    };
    for m in moves.into_iter().filter(|m| m.is_en_passant()) {
        let mut child = pos.clone();
        child.play_unchecked(m);
        match lookup(&child)? {
            Wdl::Loss => return Ok(Wdl::Win),
            Wdl::Draw => best = Wdl::Draw,
            Wdl::Win => (),
        }
    }
    Ok(best)
}

#[cfg(test)]
mod tests {
    use super::*;
    use shakmaty::{CastlingMode, fen::Fen};

    #[test]
    fn optional_en_passant_cannot_replace_a_better_result() {
        let pos = "8/8/8/8/2pP4/8/8/K5k1 b - d3 0 1"
            .parse::<Fen>()
            .unwrap()
            .into_position::<Chess>(CastlingMode::Standard)
            .unwrap();
        let lookup = |p: &Chess| {
            Ok(if p.board().occupied().count() == 4 {
                Wdl::Win
            } else {
                Wdl::Draw
            })
        };
        assert_eq!(with_ep(&pos, lookup), Ok(Wdl::Win));
    }
}
