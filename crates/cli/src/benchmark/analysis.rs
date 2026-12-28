//! Post-game diagnostics only. Never feed probe results into adjudication.
mod allocation;
use super::{Cache, Game, LOG_HEADER, Result, cache, game::terminal, history, material};
use shakmaty::{Chess, Color, EnPassantMode, Move, Position, fen::Fen, uci::UciMove};
use std::io::{BufWriter, Write};
use std::{collections::BTreeMap, fs, path::Path};
use tablebase_probe::{Tablebase, Wdl, material_name};

const HELP: &str = "Usage: tablebase-3 analyze-benchmark NAME | --log FILE | --frontier NAME
    [--table CLASS] [--tables FILE] [--verbose] [--entries FILE]
    [--allocation [--baseline-tables FILE]]
--allocation ranks six-piece file pairs by WDL coverage per MB with 95% intervals.
--frontier replays the large tier games from a saved frontier, using active tables.
Use the saved candidate snapshot (active tables for TSV), or override with --tables.
Count each game at its first playable matching WDL with a reset halfmove clock.
--entries creates a TSV of entry positions and outcomes for paired analysis.
--verbose prints score changes, first demonstrably worse moves and timeouts.";

fn read_log(text: &str) -> Result<BTreeMap<usize, Game>> {
    let mut lines = text.lines();
    if lines.next() != Some(LOG_HEADER) {
        return Err("invalid benchmark TSV header".into());
    }
    let mut games = BTreeMap::new();
    for row in lines {
        let f: Vec<_> = row.split('\t').collect();
        if f.len() != 9 || !matches!(f[1], "w" | "b") {
            return Err("invalid game row".into());
        }
        let id = f[0]
            .parse::<usize>()?
            .checked_mul(2)
            .ok_or("invalid pair")?
            + usize::from(f[1] == "b");
        let game = Game {
            points: f[2].parse()?,
            termination: f[3].into(),
            micros: [f[6].parse()?, f[7].parse()?],
            history: f[8].into(),
            ..Game::default()
        };
        if games.insert(id, game).is_some() {
            return Err("duplicate game".into());
        }
    }
    for (&id, g) in &games {
        let other = games.get(&(id ^ 1)).ok_or("incomplete pair")?;
        if g.history.split_once(" moves").map(|v| v.0)
            != other.history.split_once(" moves").map(|v| v.0)
        {
            return Err("mismatched pair".into());
        }
    }
    Ok(games)
}

fn score(tb: &Tablebase, p: &Chess, side: Color) -> Option<usize> {
    let v = match tb.probe_wdl(p).ok()? {
        Wdl::Draw => 1,
        Wdl::Win => 2,
        Wdl::Loss => 0,
    };
    Some(if p.turn() == side { v } else { 2 - v })
}

// Half-point bounds for the mover. A quiet decisive child with unknown
// distance might draw under the live fifty-move clock.
fn bounds(tb: &Tablebase, p: &Chess, m: Move, seen: &[Chess]) -> (usize, usize) {
    let mut next = p.clone();
    next.play_unchecked(m);
    if let Some((s, _)) = terminal(&next, p.turn(), seen) {
        return (s, s);
    }
    let Some(s) = score(tb, &next, p.turn()) else {
        return (0, 2);
    };
    if s == 1 || m.is_zeroing() {
        return (s, s);
    }
    match tb.probe_dtz(&next) {
        None => (s.min(1), s.max(1)),
        Some(d) if next.halfmoves() + d.unsigned_abs() > 100 => (1, 1),
        _ => (s, s),
    }
}

#[derive(Default)]
struct Row {
    games: usize,
    wins: usize,
    converted: usize,
    missing: usize,
    gain: usize,
    loss: usize,
    flags: [usize; 2],
}
fn analyze(
    tb: &Tablebase,
    id: usize,
    g: &Game,
    filter: Option<&str>,
    verbose: bool,
    rows: &mut BTreeMap<String, Row>,
    entries: &mut Option<BufWriter<fs::File>>,
) -> Result<()> {
    let side = if id.is_multiple_of(2) {
        Color::White
    } else {
        Color::Black
    };
    let (mut p, moves) = history::parse(g)?;
    let mut path = Vec::new();
    let mut seen = Vec::new();
    let mut entry = None;
    let mut origin = None;
    let mut budget = [1_000_000u128; 2];
    for (ply, mv) in moves.split_whitespace().map(Some).chain([None]).enumerate() {
        if p.halfmoves() == 0 {
            seen.clear()
        }
        if let Some((points, reason)) = terminal(&p, side, &seen) {
            if mv.is_some() || points != g.points || reason != g.termination {
                return Err("inconsistent game result".into());
            }
            break;
        }
        if entry.is_none()
            && p.halfmoves() == 0
            && p.board().occupied().count() <= tb.max_pieces()
            && let Some(s) = score(tb, &p, side)
        {
            let class = history::name(&p);
            if filter.is_none_or(|f| f == class) {
                if entries.is_some() {
                    origin = Some((ply, Fen::from_position(&p, EnPassantMode::Legal)))
                }
                entry = Some((class, s, s != 1 && tb.probe_dtz(&p).is_none()))
            }
        }
        let i = usize::from(side == p.turn());
        let Some(mv) = mv else {
            let expected = if p.has_insufficient_material(!p.turn()) {
                1
            } else {
                2 - 2 * i
            };
            if g.termination != "time" || g.points != expected {
                return Err("inconsistent timeout".into());
            }
            if verbose && (entry.is_some() || filter.is_none()) {
                println!(
                    "pair {} candidate {side} | {} flagged in {} | spent {} us, budget {} us | {}",
                    id / 2,
                    p.turn(),
                    history::name(&p),
                    g.micros[i],
                    budget[i],
                    Fen::from_position(&p, EnPassantMode::Legal)
                );
            }
            break;
        };
        let m = mv.parse::<UciMove>()?.to_move(&p)?;
        seen.push(p.clone());
        if verbose
            && let Some((_, s, _)) = &entry
            && *s != g.points
        {
            path.push((p.clone(), m))
        }
        p.play_unchecked(m);
        budget[i] += 10_000;
    }
    for (i, limit) in budget.into_iter().enumerate() {
        let flagged = g.termination == "time" && i == usize::from(side == p.turn());
        if (g.micros[i] >= limit) != flagged {
            return Err("inconsistent clock totals".into());
        }
    }
    if let Some(out) = entries {
        let color = if side.is_white() { "w" } else { "b" };
        let (class, prior) = entry
            .as_ref()
            .map_or(("-", g.points), |(k, s, _)| (k.as_str(), *s));
        let (ply, fen) = origin.map_or_else(
            || (moves.split_whitespace().count(), "-".into()),
            |(n, p)| (n, p.to_string()),
        );
        writeln!(
            out,
            "{}\t{color}\t{}\t{}\t{}\t{class}\t{}\t{ply}\t{fen}",
            id / 2,
            g.points as i32 - 1,
            g.termination,
            class.len() - 1,
            prior as i32 - 1
        )?;
    }
    if entry.is_none() && filter.is_some() {
        return Ok(());
    }
    let (class, s, missing) = entry.unwrap_or_else(|| ("uncovered".into(), g.points, false));
    let row = rows.entry(class.clone()).or_default();
    row.games += 1;
    if g.termination == "time" {
        row.flags[usize::from(side == p.turn())] += 1
    }
    if class == "uncovered" {
        return Ok(());
    }
    row.wins += usize::from(s == 2);
    row.converted += usize::from(s == 2 && g.points == 2);
    row.missing += usize::from(missing);
    row.gain += g.points.saturating_sub(s);
    row.loss += s.saturating_sub(g.points);
    if verbose && s != g.points {
        print!(
            "pair {} candidate {side} | {class} {} -> {} ({})",
            id / 2,
            s as f64 / 2.,
            g.points as f64 / 2.,
            g.termination
        );
        let mut prior = Vec::new();
        for (pos, m) in path {
            if pos.halfmoves() == 0 {
                prior.clear()
            }
            prior.push(pos.clone());
            if (side == pos.turn()) != (s > g.points) {
                continue;
            }
            let (_, hi) = bounds(tb, &pos, m, &prior);
            if hi < 2
                && let Some(better) = pos
                    .legal_moves()
                    .into_iter()
                    .find(|&alt| bounds(tb, &pos, alt, &prior).0 > hi)
            {
                println!(
                    " | {} played {}, better {} | DTZ {:?} | {}",
                    pos.turn(),
                    UciMove::from_standard(m),
                    UciMove::from_standard(better),
                    tb.probe_dtz(&pos),
                    Fen::from_position(&pos, EnPassantMode::Legal)
                );
                return Ok(());
            }
        }
        println!(" | no proven move gap");
    }
    Ok(())
}

pub(crate) fn run(args: &[String], default: &Path) -> Result<()> {
    let mut export = None;
    let (mut allocation, mut baseline, mut frontier) = (false, None, None);
    let mut args = args.iter();
    let (mut name, mut log, mut tables, mut filter, mut verbose) = (None, None, None, None, false);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--help" | "-h" => {
                println!("{HELP}");
                return Ok(());
            }
            "--allocation" => allocation = true,
            "--baseline-tables" => baseline = Some(Path::new(args.next().ok_or(HELP)?)),
            "--frontier" if frontier.is_none() => frontier = Some(args.next().ok_or(HELP)?),
            "--log" if name.is_none() && log.is_none() => log = Some(args.next().ok_or(HELP)?),
            "--tables" => tables = Some(Path::new(args.next().ok_or(HELP)?)),
            "--table" => filter = Some(material_name(&material(args.next().ok_or(HELP)?)?)),
            "--entries" => export = Some(args.next().ok_or(HELP)?),
            "--verbose" => verbose = true,
            s if !s.starts_with('-') && name.is_none() && log.is_none() => name = Some(s),
            _ => return Err(HELP.into()),
        }
    }
    if (allocation && (export.is_some() || verbose)) || (!allocation && baseline.is_some()) {
        return Err(HELP.into());
    }
    let (games, path) = if let Some(run) = frontier {
        if log.is_some() || name.is_some() {
            return Err(HELP.into());
        }
        (
            super::frontier::large_games(run)?,
            tables.unwrap_or(default).to_owned(),
        )
    } else if let Some(file) = log {
        (
            read_log(&fs::read_to_string(file)?)?,
            tables.unwrap_or(default).to_owned(),
        )
    } else {
        let c = Cache::load(name.ok_or(HELP)?)?;
        let path = tables.map_or_else(|| c.snapshot(), Path::to_owned);
        if tables.is_none() && cache::archive_hash(&path)? != c.database {
            return Err("snapshot checksum mismatch".into());
        }
        let games = c.measured_games().collect();
        (games, path)
    };
    if games.is_empty() {
        return Err("no games".into());
    }
    let tb = Tablebase::load(&path)?;
    if allocation {
        let old = baseline.map(Tablebase::load).transpose()?;
        return allocation::report(&games, &tb, old.as_ref(), filter.as_deref());
    }
    let mut entries = export
        .map(fs::File::create_new)
        .transpose()?
        .map(BufWriter::new);
    if let Some(out) = &mut entries {
        writeln!(
            out,
            "id\tcolor\tresult\tend\tpiece_count\tmaterial\tprior\tply\tfen"
        )?
    }
    let mut rows = BTreeMap::new();
    for (&id, g) in &games {
        analyze(
            &tb,
            id,
            g,
            filter.as_deref(),
            verbose,
            &mut rows,
            &mut entries,
        )
        .map_err(|e| format!("pair {}: {e}", id / 2))?
    }
    if let Some(mut out) = entries {
        out.flush()?
    }
    println!(
        "{} games | {} | first known WDL at halfmove 0 | candidate points vs entry",
        games.len(),
        path.display()
    );
    println!(
        "material\tgames\tconverted/wins\tdecisive_no_dtz\tgained\tlost\tnet\tflags_control/candidate"
    );
    for (k, r) in rows {
        let gain = r.gain as f64 / 2.;
        let loss = r.loss as f64 / 2.;
        println!(
            "{k}\t{}\t{}/{}\t{}\t{gain}\t{loss}\t{:+}\t{}/{}",
            r.games,
            r.converted,
            r.wins,
            r.missing,
            gain - loss,
            r.flags[0],
            r.flags[1]
        )
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn log_requires_unique_matching_colors() {
        let white = "4\tw\t1\trepetition\t0\t0\t0\t0\tposition fen A moves";
        let black = white.replace("\tw\t", "\tb\t");
        let one = format!("{LOG_HEADER}\n{white}");
        assert!(read_log(&one).is_err());
        assert!(read_log(&format!("{one}\n{white}")).is_err());
        let other = black.replace("A moves", "B moves");
        assert!(read_log(&format!("{one}\n{other}")).is_err());
        assert_eq!(read_log(&format!("{one}\n{black}")).unwrap().len(), 2)
    }
}
