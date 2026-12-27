//! Capture actual ABI calls from timed searches. Capture overhead is excluded
//! from replay. This is a workload generator, never a source of Elo scores.
use super::{BOOK, Engine, Mode, Result, default_binary, read_book, select};
use crate::positions::sample;
use shakmaty::{Chess, EnPassantMode, Piece, Position, fen::Fen, uci::UciMove};
use std::path::Path;
use tablebase_probe::{Tablebase, Wdl, material_name};

#[derive(Clone, Copy)]
pub(crate) struct Input([u64; 9]);

impl Input {
    pub(crate) fn from_pos(pos: &Chess) -> Self {
        let b = pos.board();
        Self([
            b.white().0,
            b.black().0,
            b.pawns().0,
            b.knights().0,
            b.bishops().0,
            b.rooks().0,
            b.queens().0,
            b.kings().0,
            u64::from(pos.turn().is_black())
                | (pos.legal_ep_square().map_or(64, |s| s.to_usize() as u64) << 1),
        ])
    }
    pub(crate) fn probe(self, t: &Tablebase, dtz: bool) -> Option<i32> {
        let [w, b, p, n, s, r, q, k, x] = self.0;
        let turn = (x & 1) as i32;
        let ep = (x >> 1) as i32;
        if dtz {
            t.probe_dtz_stockfish(w, b, p, n, s, r, q, k, turn, ep)
        } else {
            t.probe_wdl_stockfish(w, b, p, n, s, r, q, k, turn, ep)
                .ok()
                .map(|v| match v {
                    Wdl::Win => 2,
                    Wdl::Draw => 0,
                    Wdl::Loss => -2,
                })
        }
    }
    fn matches(&self, pieces: &[Piece]) -> bool {
        let [w, b, p, n, s, r, q, k, _] = self.0;
        if (w | b).count_ones() as usize != pieces.len() {
            return false;
        }
        [false, true].into_iter().any(|flip| {
            let mut masks = [p, n, s, r, q, k];
            for piece in pieces {
                let side = if piece.color.is_white() ^ flip { w } else { b };
                let mask = &mut masks[piece.role as usize - 1];
                let bits = *mask & side;
                if bits == 0 {
                    return false;
                }
                *mask ^= bits.isolate_lowest_one();
            }
            true
        })
    }
}
fn drain(
    engine: &mut Engine,
    dtz: bool,
    filter: Option<&[Piece]>,
    out: &mut Vec<Input>,
    limit: usize,
) -> Result<()> {
    engine.send("tb3coverage")?;
    let line = engine.until("tb3coverage")?;
    let mut words = line.split_whitespace();
    if words.next() != Some("queries") {
        return Err("rebuild Stockfish with mise run stockfish to record probe inputs".into());
    }
    while out.len() < limit {
        let Some(first) = words.next() else { break };
        let mut data = [0; 9];
        data[0] = u64::from_str_radix(first, 16)?;
        for field in &mut data[1..] {
            *field = u64::from_str_radix(words.next().ok_or("short probe trace")?, 16)?;
        }
        let kind = words.next().ok_or("missing query kind")?;
        let input = Input(data);
        if kind == if dtz { "1" } else { "0" } && filter.is_none_or(|p| input.matches(p)) {
            out.push(input)
        }
    }
    Ok(())
}
pub(crate) fn capture(
    table: &Path,
    filter: Option<&[Piece]>,
    dtz: bool,
    limit: usize,
) -> Result<Vec<Input>> {
    let mut engine = Engine::start(&default_binary(), Some(table), Mode::Queries)?;
    let mut out = Vec::new();
    drain(&mut engine, dtz, filter, &mut out, limit)?;
    let roots = if let Some(p) = filter {
        let mut rng = fastrand::Rng::with_seed(42);
        eprintln!(
            "Recording timed Stockfish searches from sampled {} roots",
            material_name(p)
        );
        (0..128).map(|_| sample(&mut rng, p)).collect()
    } else {
        eprintln!("Recording timed Stockfish searches from {BOOK}");
        select(
            read_book(
                &crate::workspace_root().join(BOOK),
                None,
                Default::default(),
            )?,
            42,
            0,
            8,
        )?
    };
    for mut pos in roots {
        engine.new_game()?;
        let mut history = format!(
            "position fen {} moves",
            Fen::from_position(&pos, EnPassantMode::Legal)
        );
        for _ in 0..if filter.is_some() { 1 } else { 200 } {
            if pos.is_game_over() || pos.halfmoves() >= 100 {
                break;
            }
            let m = engine.choose(&pos, &history, "go movetime 10")?;
            drain(&mut engine, dtz, filter, &mut out, limit)?;
            if out.len() >= limit {
                return Ok(out);
            }
            history.push_str(&format!(" {}", UciMove::from_standard(m)));
            pos.play_unchecked(m);
        }
    }
    if out.is_empty() {
        return Err("no matching Stockfish calls recorded, try --random or another class".into());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::positions::material;
    #[test]
    fn matching_respects_multiplicity_and_color() -> Result<()> {
        let mut rng = fastrand::Rng::with_seed(12);
        let q = Input::from_pos(&sample(&mut rng, &material("KRPPvKR")?));
        assert!(q.matches(&material("KRPPvKR")?));
        assert!(!q.matches(&material("KRPvKRP")?));
        assert!(!q.matches(&material("KRRvKPP")?));
        Ok(())
    }
}
