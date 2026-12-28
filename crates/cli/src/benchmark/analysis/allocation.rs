//! Estimate coverage, not Elo. Each opening contributes a binary observation
//! per group, regardless of repeated captures or the two correlated colors.
use super::{Game, Result, history};
use shakmaty::{Chess, Position, Square, uci::UciMove};
use std::collections::BTreeMap;
use tablebase_probe::{
    Tablebase,
    compression::slices,
    format::{self, Kind},
    material::Material,
};

type Key = (String, String);
fn files([a, b]: [Square; 2]) -> String {
    format!("{}{}", a.file(), b.file())
}

#[derive(Default)]
struct Row {
    bytes: i64,
    opportunities: usize,
    played: usize,
    hits: usize,
    lost: usize,
}

fn sizes(tb: &Tablebase, sign: i64, rows: &mut BTreeMap<Key, Row>) -> Result<()> {
    let names: BTreeMap<_, _> = Material::<4>::classes()
        .into_iter()
        .map(|m| (m.key(), m.name()))
        .collect();
    for stream in tb.streams() {
        for r in format::records(stream) {
            let r = r?;
            if !matches!(r.kind, Kind::Slices | Kind::Distances) {
                continue;
            }
            let Some(name) = names.get(&r.key) else {
                continue;
            };
            for (pair, bytes) in slices::segments(&stream[r.payload]) {
                rows.entry((name.clone(), files(pair))).or_default().bytes +=
                    sign * bytes.len() as i64;
            }
        }
    }
    Ok(())
}

#[derive(Default)]
struct Seen {
    hit: bool,
    played: bool,
    lost: bool,
}

fn replay(g: &Game, mut observe: impl FnMut(&Chess, bool)) -> Result<()> {
    let (mut p, moves) = history::parse(g)?;
    let mut seven = false;
    for mv in moves.split_whitespace().map(Some).chain([None]) {
        let n = p.board().occupied().count();
        if n <= 6 {
            if n == 6 && !p.is_game_over() {
                observe(&p, true)
            }
            break;
        }
        if n == 7 && !seven {
            seven = true;
            for m in p.legal_moves().into_iter().filter(|m| m.is_capture()) {
                let mut child = p.clone();
                child.play_unchecked(m);
                if !child.is_game_over() {
                    observe(&child, false)
                }
            }
        }
        if let Some(mv) = mv {
            p.play_unchecked(mv.parse::<UciMove>()?.to_move(&p)?)
        }
    }
    Ok(())
}

// Wilson score interval for a binomial hit probability. Includes every
// opening with zero opportunities and stays informative at zero hits.
fn interval(hits: usize, n: usize) -> (f64, f64) {
    let z = 1.959963984540054;
    let n = n as f64;
    let p = hits as f64 / n;
    let center = p + z * z / (2. * n);
    let margin = z * ((p * (1. - p) + z * z / (4. * n)) / n).sqrt();
    let scale = 1. + z * z / n;
    (
        ((center - margin) / scale).max(0.),
        ((center + margin) / scale).min(1.),
    )
}

pub(super) fn report(
    games: &BTreeMap<usize, Game>,
    tb: &Tablebase,
    baseline: Option<&Tablebase>,
    filter: Option<&str>,
) -> Result<()> {
    let mut rows = BTreeMap::new();
    sizes(tb, 1, &mut rows)?;
    if let Some(old) = baseline {
        sizes(old, -1, &mut rows)?
    }
    if games.keys().any(|id| !games.contains_key(&(id ^ 1))) {
        return Err("allocation requires paired games".into());
    }
    let n = games.len() / 2;
    for (&id, g) in games.iter().filter(|(id, _)| **id % 2 == 0) {
        let mut seen = BTreeMap::<Key, Seen>::new();
        for game in [g, &games[&(id + 1)]] {
            replay(game, |p, played| {
                if p.castles().any() {
                    return;
                }
                let Some((m, pair)) = slices::placement(p.board()) else {
                    return;
                };
                let entry = seen.entry((m.name(), files(pair))).or_default();
                let old = baseline.is_some_and(|b| b.probe_wdl(p).is_ok());
                let new = tb.probe_wdl(p).is_ok();
                entry.hit |= new && !old;
                entry.played |= played && new && !old;
                entry.lost |= old && !new;
            })?;
        }
        for (key, seen) in seen {
            let row = rows.entry(key).or_default();
            row.opportunities += 1;
            row.played += usize::from(seen.played);
            row.hits += usize::from(seen.hit);
            row.lost += usize::from(seen.lost);
        }
    }
    println!(
        "{n} opening pairs | first six-piece position or legal captures from first seven | one hit per opening per group"
    );
    println!(
        "{} | played excludes hypothetical captures | decimal payload MB excluding shared directories and record headers",
        if baseline.is_some() {
            "Additional WDL hits and storage change vs baseline"
        } else {
            "WDL hits and storage vs no coverage"
        }
    );
    println!(
        "Material\tFiles\tMB\tOpportunities\tPlayed\tHits\tLost\tHit % [95% Wilson CI]\tHits/MB [95% CI]"
    );
    let rate = |r: &Row| {
        if r.bytes > 0 {
            r.hits as f64 * 1e6 / r.bytes as f64
        } else {
            -1.
        }
    };
    let mut rows: Vec<_> = rows.into_iter().collect();
    rows.sort_by(|(_, a), (_, b)| {
        rate(b)
            .total_cmp(&rate(a))
            .then(b.opportunities.cmp(&a.opportunities))
    });
    for ((name, files), r) in rows {
        if filter.is_some_and(|f| name != f) {
            continue;
        }
        let (lo, hi) = interval(r.hits, n);
        let mb = r.bytes as f64 / 1e6;
        let density = if mb > 0. {
            let scale = n as f64 / mb;
            format!("{:.2} [{:.2}, {:.2}]", rate(&r), lo * scale, hi * scale)
        } else {
            "—".into()
        };
        println!(
            "{name}\t{files}\t{mb:.4}\t{}\t{}\t{}\t{}\t{:.3} [{:.3}, {:.3}]\t{density}",
            r.opportunities,
            r.played,
            r.hits,
            r.lost,
            100. * r.hits as f64 / n as f64,
            100. * lo,
            100. * hi
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn capture_and_played_position_have_the_same_canonical_files() -> Result<()> {
        let g = Game {
            history: "position fen 7k/pr6/8/8/8/1n6/P6K/R7 w - - 0 1 moves a2b3".into(),
            ..Default::default()
        };
        let mut seen = Vec::new();
        replay(&g, |p, played| {
            if let Some((m, pair)) = slices::placement(p.board()) {
                seen.push((m.name(), files(pair), played))
            }
        })?;
        assert_eq!(
            seen,
            [
                ("KRPvKRP".into(), "ab".into(), false),
                ("KRPvKRP".into(), "ab".into(), true)
            ]
        );
        Ok(())
    }
    #[test]
    fn wilson_handles_rare_hits() {
        let (lo, hi) = interval(0, 10);
        assert!(lo.abs() < 1e-12 && (hi - 0.27753).abs() < 0.00001);
        assert!(interval(0, 100).1 < hi);
        assert!((interval(5, 10).0 - 0.23659).abs() < 0.00001);
    }
}
