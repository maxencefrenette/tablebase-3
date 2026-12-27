//! Replay recorded UCI moves. A timed-out search has no corresponding move.
use super::{Game, Result};
use shakmaty::{CastlingMode, Chess, Position, fen::Fen, uci::UciMove};
use tablebase_probe::material_name;

pub(super) fn name(p: &Chess) -> String {
    let b = p.board();
    material_name(
        &b.occupied()
            .into_iter()
            .map(|s| b.piece_at(s).unwrap())
            .collect::<Vec<_>>(),
    )
}
pub(super) fn parse(game: &Game) -> Result<(Chess, &str)> {
    let (fen, moves) = game
        .history
        .strip_prefix("position fen ")
        .and_then(|s| s.split_once(" moves"))
        .ok_or("missing benchmark history")?;
    Ok((
        fen.parse::<Fen>()?.into_position(CastlingMode::Standard)?,
        moves,
    ))
}

// Select on the observed transition, never the score. Keep the parent so
// both engines can decline the exchange. Preserve its live halfmove clock.
fn before(game: &Game, target: &str) -> Result<Option<Chess>> {
    let (mut pos, moves) = parse(game)?;
    let mut moves = moves.split_whitespace().peekable();
    if name(&pos) == target && (moves.peek().is_some() || game.termination == "time") {
        return Ok(Some(pos));
    }
    while let Some(uci) = moves.next() {
        let m = uci.parse::<UciMove>()?.to_move(&pos)?;
        let parent = pos.clone();
        pos.play_unchecked(m);
        if pos.board().occupied().count() + 1 < target.len() {
            break;
        }
        if (m.is_capture() || m.is_promotion())
            && name(&pos) == target
            && (moves.peek().is_some() || game.termination == "time")
        {
            return Ok(Some(parent));
        }
    }
    Ok(None)
}

pub(super) fn starts(games: &[Game], target: &str, seed: u64) -> Result<Vec<Chess>> {
    // Use at most one start per historical opening so color-pair inference
    // does not count two continuations of the same opening independently.
    let mut rng = fastrand::Rng::with_seed(seed);
    let mut starts = Vec::new();
    for pair in games.as_chunks::<2>().0 {
        let i = usize::from(rng.bool());
        for g in [&pair[i], &pair[1 - i]] {
            if let Some(p) = before(g, target)? {
                starts.push(p);
                break;
            }
        }
    }
    Ok(starts)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parent_preserves_clock_and_pairs_are_unique() -> Result<()> {
        let mut g = Game {
            history: "position fen 6k1/5pp1/8/8/8/8/4KPP1/R6r w - - 41 40 moves a1h1".into(),
            ..Game::default()
        };
        assert!(before(&g, "KRPPvKPP")?.is_none());
        g.history.push_str(" g8f8");
        let p = starts(&[g.clone(), g], "KRPPvKPP", 42)?;
        assert_eq!(p.len(), 1);
        assert_eq!(p[0].halfmoves(), 41);
        assert_eq!(p[0].board().occupied().count(), 8);
        Ok(())
    }
}
