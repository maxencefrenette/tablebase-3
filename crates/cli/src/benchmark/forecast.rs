//! Estimate the part of a head-to-head score earned after the larger
//! tables become eligible. A separate baseline search sees just the
//! position at entry. It never sees the continuation or the final score.
use super::{Engine, Game, Mode, Result};
use shakmaty::{CastlingMode, Chess, Color, EnPassantMode, Position, fen::Fen, uci::UciMove};
use std::{path::Path, thread};
use tablebase_probe::{Tablebase, Wdl};

// Replay after both clocks have stopped. Only count positions where a
// player had a turn, including the last attempted move on a time loss.
fn entry(game: &Game) -> Result<Option<Chess>> {
    let (fen, moves) = game
        .history
        .strip_prefix("position fen ")
        .and_then(|s| s.split_once(" moves"))
        .ok_or("missing benchmark history")?;
    let mut pos: Chess = fen.parse::<Fen>()?.into_position(CastlingMode::Standard)?;
    for uci in moves.split_whitespace() {
        if pos.board().occupied().count() <= 7 {
            return Ok(Some(pos));
        }
        pos.play_unchecked(uci.parse::<UciMove>()?.to_move(&pos)?);
    }
    Ok((game.termination == "time" && pos.board().occupied().count() <= 7).then_some(pos))
}

fn assign(games: &mut [Game], mut predict: impl FnMut(&Chess) -> Result<f64>) -> Result<()> {
    for pair in games.as_chunks_mut::<2>().0 {
        for (game, color) in pair.iter_mut().zip([Color::White, Color::Black]) {
            let Some(pos) = entry(game)? else { continue };
            let value = predict(&pos)?;
            game.prior = Some(if pos.turn() == color { value } else { -value });
        }
    }
    Ok(())
}

fn evaluate(tb: &Tablebase, engine: &mut Engine, games: &mut [Game]) -> Result<()> {
    engine.send("setoption name UCI_ShowWDL value true")?;
    // Even a known reset-clock outcome is only a prediction here.
    assign(games, |pos| match tb.probe_wdl(pos) {
        Ok(Wdl::Win) => Ok(1.),
        Ok(Wdl::Draw) => Ok(0.),
        Ok(Wdl::Loss) => Ok(-1.),
        Err(_) => {
            engine.new_game()?;
            let fen = Fen::from_position(pos, EnPassantMode::Legal);
            engine.choose(pos, &format!("position fen {fen}"), "go movetime 60")?;
            Ok(engine.last_wdl)
        }
    })
}

pub(super) fn apply(binary: &Path, base: &Path, jobs: usize, games: &mut [Game]) -> Result<()> {
    assert!(games.len().is_multiple_of(2));
    let tb = &Tablebase::load(base)?;
    let batch = 2 * (games.len() / 2).div_ceil(jobs);
    eprintln!("Forecasting from the baseline at ≤7 pieces (60 ms per unsolved position)");
    thread::scope(|scope| {
        let mut workers = Vec::new();
        for group in games.chunks_mut(batch) {
            workers.push(scope.spawn(move || {
                Engine::start(binary, Some(base), Mode::Native)
                    .and_then(|mut engine| evaluate(tb, &mut engine, group))
                    .map_err(|e| e.to_string())
            }));
        }
        for worker in workers {
            worker.join().unwrap()?;
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entry_requires_a_live_turn_at_or_below_seven() -> Result<()> {
        let mut game = Game {
            history: "position fen 6k1/5pp1/8/8/8/8/4KPP1/R6r w - - 0 40 moves a1h1".into(),
            ..Game::default()
        };
        let ended = game.clone();
        assert!(entry(&ended)?.is_none());
        game.termination = "time".into();
        let pos = entry(&game)?.unwrap();
        assert_eq!(pos.board().occupied().count(), 7);
        assert_eq!(pos.turn(), Color::Black);
        game.termination = "repetition".into();
        game.history.push_str(" g8f8 h1h8");
        assert_eq!(entry(&game)?, Some(pos));
        let mut games = [game.clone(), game.clone(), ended, game];
        assign(&mut games, |_| Ok(0.75))?;
        assert_eq!(
            games.map(|g| g.prior),
            [Some(-0.75), Some(0.75), None, Some(0.75)]
        );
        Ok(())
    }
}
