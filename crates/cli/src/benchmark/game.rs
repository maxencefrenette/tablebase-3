//! Clock accounting, legal play and game termination.
use super::{Engine, Mode, Result};
use serde::{Deserialize, Serialize};
use shakmaty::{Chess, Color, Color::Black, EnPassantMode, Position, fen::Fen, uci::UciMove};
use std::{collections::BTreeSet, time::Duration};
#[derive(Clone, Default, Serialize, Deserialize)]
pub(super) struct Game {
    pub(super) coverage: Vec<String>,
    pub(super) flagged: Option<usize>,
    pub(super) points: usize, // half-points for the assisted side
    #[serde(default)]
    pub(super) prior: Option<f64>, // assisted expectation in [-1, 1] at the selected trigger
    pub(super) termination: String,
    pub(super) history: String,
    pub(super) hits: u64,
    pub(super) control_hits: u64,
    pub(super) first_hit: Option<usize>,
    pub(super) micros: [u128; 2],
    pub(super) plies: [u64; 2],
    pub(super) nodes: [u64; 2],
    pub(super) interior: u64,
}

struct Clock([Duration; 2]);

impl Clock {
    fn go(&self) -> String {
        format!(
            "go wtime {} btime {} winc 10 binc 10",
            self.0[0].as_millis().max(1),
            self.0[1].as_millis().max(1)
        )
    }
    fn charge(&mut self, side: Color, elapsed: Duration) -> bool {
        let time = &mut self.0[usize::from(side == Black)];
        if elapsed >= *time {
            return false;
        }
        *time = *time - elapsed + Duration::from_millis(10);
        true
    }
}

pub(super) fn terminal(
    pos: &Chess,
    assisted: Color,
    seen: &[Chess],
) -> Option<(usize, &'static str)> {
    if pos.is_checkmate() {
        return Some((if pos.turn() == assisted { 0 } else { 2 }, "mate"));
    }
    if pos.is_stalemate() {
        return Some((1, "stalemate"));
    }
    if pos.is_insufficient_material() {
        return Some((1, "material"));
    }

    if pos.halfmoves() >= 100 {
        return Some((1, "50-move"));
    }
    if seen.iter().filter(|&p| p == pos).count() >= 2 {
        return Some((1, "repetition"));
    }
    None
}
// Never adjudicate a game using WDL or an engine evaluation.
pub(super) fn play(
    mut engines: [&mut Engine; 2],
    mut pos: Chess,
    assisted: Color,
    watch: Option<&BTreeSet<String>>,
) -> Result<Game> {
    let mut clock = Clock([Duration::from_secs(1); 2]);
    for engine in &mut engines {
        engine.new_game()?;
    }
    let before = engines.each_ref().map(|e| (e.elapsed, e.plies, e.nodes));
    let hits = engines[1].total_hits;
    let control_hits = engines[0].total_hits;
    let interior = engines[1].interior_hits;
    let mut first_hit = None;
    let mut coverage = Vec::new();
    let mut prior = None;
    let mut flagged = None;
    let mut history = format!(
        "position fen {} moves",
        Fen::from_position(&pos, EnPassantMode::Legal)
    );
    let mut seen = Vec::new();
    let (points, termination) = loop {
        if pos.halfmoves() == 0 {
            seen.clear();
        }
        if let Some(result) = terminal(&pos, assisted, &seen) {
            break result;
        }
        let enabled = pos.turn() == assisted;
        let engine = &mut engines[usize::from(enabled)];
        let before_move = engine.elapsed;
        let m = engine.choose(&pos, &history, &clock.go())?;
        let spent = engine.elapsed - before_move;
        if engine.mode == Mode::Trace
            && prior.is_none()
            && let Some(watch) = watch
        {
            let keys = engine.coverage()?;
            if keys.iter().any(|k| watch.contains(k)) {
                // The other engine's prediction predates this search. A
                // change on the first move gets the neutral forecast.
                prior = Some(if enabled {
                    -engines[0].last_wdl
                } else {
                    engines[1].last_wdl
                });
            }
            if enabled {
                coverage.extend(keys);
            }
        }
        if !clock.charge(pos.turn(), spent) {
            flagged = Some(usize::from(enabled));
            let score = if pos.has_insufficient_material(!pos.turn()) {
                1
            } else if enabled {
                0
            } else {
                2
            };
            break (score, "time");
        }
        if enabled && engines[1].last_hits != 0 && first_hit.is_none() {
            first_hit = Some(pos.board().occupied().count());
        }
        seen.push(pos.clone());
        history.push_str(&format!(" {}", UciMove::from_standard(m)));
        pos.play_unchecked(m);
    };
    if engines[0].mode == Mode::Trace {
        engines[0].coverage()?; // clear control probes between games
    }
    if engines[1].mode == Mode::Trace {
        coverage.extend(engines[1].coverage()?);
        if watch.is_some() {
            coverage.sort_unstable();
            coverage.dedup();
        }
    }
    Ok(Game {
        coverage,
        prior,
        flagged,
        points,
        termination: termination.to_string(),
        history,
        first_hit,
        hits: engines[1].total_hits - hits,
        control_hits: engines[0].total_hits - control_hits,
        interior: engines[1].interior_hits - interior,
        micros: std::array::from_fn(|i| (engines[i].elapsed - before[i].0).as_micros()),
        plies: std::array::from_fn(|i| engines[i].plies - before[i].1),
        nodes: std::array::from_fn(|i| engines[i].nodes - before[i].2),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use shakmaty::Color::White;
    #[test]
    fn increment_is_credited_only_after_a_move_in_time() {
        let mut clock = Clock([Duration::from_secs(1); 2]);
        assert_eq!(clock.go(), "go wtime 1000 btime 1000 winc 10 binc 10");
        assert!(clock.charge(Black, Duration::from_millis(999)));
        assert!(clock.charge(White, Duration::from_micros(12345)));
        assert_eq!(clock.go(), "go wtime 997 btime 11 winc 10 binc 10");
        assert!(!clock.charge(Black, Duration::from_millis(11)));
    }
}
