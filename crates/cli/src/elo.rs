//! Paired, color-reversed matches with and without tablebases.

use crate::benchmark::sample;
use fastrand::Rng;
use shakmaty::{
    CastlingMode, Chess,
    Color::{self, Black, White},
    EnPassantMode, Move, Position,
    Role::{Bishop, King, Knight, Pawn, Queen, Rook},
    fen::Fen,
    uci::UciMove,
};
use std::{
    error::Error,
    fs::{self, File},
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdout, Command, Stdio},
    sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const LOG_HEADER: &str =
    "pair\tassisted\thalfpoints\tend\thits\tfirst_hit_men\traw_us\tassisted_us\tposition";
const HELP: &str = "usage: tablebase-3 benchmark elo [--nodes 100] [--pairs 1000] [--seed 42]
    [--pieces 5|6 | --book FILE] [--skip 0] [--jobs 1] [--log games.tsv]
    [--engine stockfish/src/stockfish] [--tables FILE]
Play both colors from each start. A book has one standard FEN or four-field
EPD per line. Shuffle by seed, skip starts, then take pairs without replacement.
Without a book each side has a king and the same random piece (P/N/B/R/Q).
White has an extra pawn, as does Black with --pieces 6.
Both sides use the same executable, 1 thread and a 4 MiB hash each.
Only the assisted side loads the tablebase. The baseline runs with tables disabled.";

struct Engine {
    child: Child,
    output: BufReader<ChildStdout>,
    cardinality: usize,
    last_hits: u64,
    last_nodes: u64,
    nodes: u64,
    interior_hits: u64,
    total_hits: u64,
    elapsed: Duration,
    plies: u64,
}

impl Drop for Engine {
    fn drop(&mut self) {
        let _ = self.send("quit");
        let _ = self.child.wait();
    }
}

impl Engine {
    fn start(binary: &Path, table: Option<&Path>) -> Result<Self> {
        if !binary.is_file() {
            return Err(format!(
                "missing engine {} (build with mise run stockfish)",
                binary.display()
            )
            .into());
        }
        let mut child = Command::new(binary)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let output = BufReader::new(child.stdout.take().unwrap());
        let mut engine = Self {
            child,
            output,
            cardinality: 0,
            last_hits: 0,
            last_nodes: 0,
            nodes: 0,
            interior_hits: 0,
            total_hits: 0,
            elapsed: Duration::ZERO,
            plies: 0,
        };
        engine.send("uci")?;
        engine.until("id name ")?;
        engine.until("uciok")?;
        for (option, value) in [("Threads", 1), ("Hash", 4)] {
            engine.send(&format!("setoption name {option} value {value}"))?;
        }
        if let Some(path) = table {
            engine.send(&format!(
                "setoption name SyzygyPath value tb3:{}",
                path.display()
            ))?;
        }
        engine.send("isready")?;
        engine.until("readyok")?;
        if (engine.cardinality != 0) != table.is_some() {
            return Err("failed to activate the tablebase in Stockfish".into());
        }
        Ok(engine)
    }

    fn send(&mut self, cmd: &str) -> Result<()> {
        writeln!(self.child.stdin.as_mut().unwrap(), "{cmd}")?;
        Ok(())
    }

    fn until(&mut self, prefix: &str) -> Result<String> {
        let mut line = String::new();
        loop {
            line.clear();
            if self.output.read_line(&mut line)? == 0 {
                return Err("Stockfish exited unexpectedly".into());
            }
            if let Some(count) = line.strip_prefix("info string tb3 cardinality ") {
                self.cardinality = count.trim().parse()?;
            }
            if line.starts_with("info string ERROR:") || line.starts_with("No such option:") {
                return Err(line.trim().to_owned().into());
            }
            // Only the last iteration's counters apply to this search.
            for (field, target) in [
                (" tbhits ", &mut self.last_hits),
                (" nodes ", &mut self.last_nodes),
            ] {
                if let Some((_, tail)) = line.split_once(field) {
                    *target = tail
                        .split_whitespace()
                        .next()
                        .ok_or("missing UCI counter")?
                        .parse()?;
                }
            }
            if let Some(value) = line.trim_end().strip_prefix(prefix) {
                return Ok(value.to_owned());
            }
        }
    }

    fn new_game(&mut self) -> Result<()> {
        self.send("ucinewgame")?;
        self.send("isready")?;
        self.until("readyok")?;
        Ok(())
    }

    fn choose(&mut self, pos: &Chess, history: &str, nodes: u64) -> Result<Move> {
        self.last_hits = 0;
        self.last_nodes = 0;
        let start = Instant::now();
        self.send(history)?;
        self.send(&format!("go nodes {nodes}"))?;
        let reply = self.until("bestmove ")?;
        self.elapsed += start.elapsed();
        self.plies += 1;
        self.nodes += self.last_nodes;
        self.total_hits += self.last_hits;
        if pos.board().occupied().count() > self.cardinality {
            self.interior_hits += self.last_hits;
        }
        if self.cardinality == 0 && self.last_hits != 0 {
            return Err("unexpected tablebase hits in control".into());
        }
        let m = reply
            .split_whitespace()
            .next()
            .ok_or("empty bestmove")?
            .parse::<UciMove>()?
            .to_move(pos)?;
        Ok(m)
    }
}

fn starting_position(rng: &mut Rng, count: usize) -> Chess {
    let role = [Pawn, Knight, Bishop, Rook, Queen][rng.usize(..5)];
    let pieces = [
        King.of(White),
        King.of(Black),
        role.of(White),
        role.of(Black),
        Pawn.of(White),
        Pawn.of(Black),
    ];
    loop {
        let pos = sample(rng, &pieces[..count]);
        if !pos.is_game_over() {
            return pos;
        }
    }
}

struct Game {
    points: usize, // half-points for the assisted side
    termination: &'static str,
    history: String,
    hits: u64,
    first_hit: Option<usize>,
    micros: [u128; 2],
    plies: [u64; 2],
    nodes: [u64; 2],
    interior: u64,
}

// Never adjudicate a game using WDL or an engine evaluation.
fn play(engines: &mut [Engine; 2], mut pos: Chess, assisted: Color, nodes: u64) -> Result<Game> {
    for engine in &mut *engines {
        engine.new_game()?;
    }
    let before = engines.each_ref().map(|e| (e.elapsed, e.plies, e.nodes));
    let hits = engines[1].total_hits;
    let interior = engines[1].interior_hits;
    let mut first_hit = None;
    let mut history = format!(
        "position fen {} moves",
        Fen::from_position(&pos, EnPassantMode::Legal)
    );
    let mut seen = Vec::new();
    let (points, termination) = loop {
        if pos.is_checkmate() {
            break (if pos.turn() == assisted { 0 } else { 2 }, "mate");
        }
        if pos.is_stalemate() {
            break (1, "stalemate");
        }
        if pos.is_insufficient_material() {
            break (1, "material");
        }
        if pos.halfmoves() == 0 {
            seen.clear();
        }
        if pos.halfmoves() >= 100 {
            break (1, "50-move");
        }
        if seen.iter().filter(|&p| p == &pos).count() >= 2 {
            break (1, "repetition");
        }
        let enabled = pos.turn() == assisted;
        let m = engines[usize::from(enabled)].choose(&pos, &history, nodes)?;
        if enabled && engines[1].last_hits != 0 && first_hit.is_none() {
            first_hit = Some(pos.board().occupied().count());
        }
        seen.push(pos.clone());
        history.push_str(&format!(" {}", UciMove::from_standard(m)));
        pos.play_unchecked(m);
    };
    Ok(Game {
        points,
        termination,
        history,
        first_hit,
        hits: engines[1].total_hits - hits,
        interior: engines[1].interior_hits - interior,
        micros: std::array::from_fn(|i| (engines[i].elapsed - before[i].0).as_micros()),
        plies: std::array::from_fn(|i| engines[i].plies - before[i].1),
        nodes: std::array::from_fn(|i| engines[i].nodes - before[i].2),
    })
}

fn elo(score: f64) -> f64 {
    400.0 * (score / (1.0 - score)).log10()
}

fn report(results: [usize; 3], pairs: &[usize]) {
    let score = pairs.iter().sum::<usize>() as f64 / (4 * pairs.len()) as f64;
    let [losses, draws, wins] = results;
    println!(
        "Assisted W/D/L {wins}/{draws}/{losses} | score {:.2}% | Elo {:+.1}",
        score * 100.0,
        elo(score)
    );
    let mut histogram = [0usize; 5];
    for &p in pairs {
        histogram[p] += 1;
    }
    println!("Pair counts for 0, 0.5, 1, 1.5, 2 points {histogram:?}");
    interval(pairs);
}

// Resample whole openings so the two colors stay paired.
fn interval(pairs: &[usize]) {
    if pairs.iter().all(|&p| p == pairs[0]) {
        println!("No variation between pairs. Confidence interval unavailable.");
        return;
    }
    let mut rng = Rng::with_seed(123);
    let mut ratings = Vec::with_capacity(10000);
    let rating = |s: usize| elo(s as f64 / (4 * pairs.len()) as f64);
    for _ in 0..10000 {
        let score = (0..pairs.len())
            .map(|_| pairs[rng.usize(..pairs.len())])
            .sum();
        ratings.push(rating(score));
    }
    ratings.sort_unstable_by(f64::total_cmp);
    println!(
        "95% paired bootstrap interval [{:+.1}, {:+.1}] Elo",
        ratings[250], ratings[9749]
    );
}

fn default_binary() -> PathBuf {
    crate::workspace_root().join("stockfish/src/stockfish")
}

fn starts(
    book: Option<&str>,
    pieces: usize,
    seed: u64,
    skip: usize,
    pairs: usize,
) -> Result<Vec<Chess>> {
    let mut rng = Rng::with_seed(seed);
    if let Some(path) = book {
        let contents = fs::read_to_string(path)?;
        let mut lines: Vec<_> = contents
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty())
            .collect();
        if skip.saturating_add(pairs) > lines.len() {
            return Err(format!(
                "requested {pairs} pairs after skipping {skip}, book has {} starts",
                lines.len()
            )
            .into());
        }
        rng.shuffle(&mut lines);
        lines[skip..skip + pairs]
            .iter()
            .map(|line| {
                let pos = line
                    .parse::<Fen>()?
                    .into_position::<Chess>(CastlingMode::Standard)?;
                if pos.is_game_over() || pos.halfmoves() >= 100 {
                    return Err(format!("finished game in book: {line}").into());
                }
                Ok(pos)
            })
            .collect()
    } else {
        Ok(
            std::iter::repeat_with(|| starting_position(&mut rng, pieces))
                .skip(skip)
                .take(pairs)
                .collect(),
        )
    }
}

pub fn run(args: &[String], path: &Path) -> Result<()> {
    let (mut nodes, mut pairs, mut seed) = (100u64, 1000usize, 42u64);
    let (mut skip, mut jobs) = (0usize, 1usize);
    let (mut book, mut log, mut pieces) = (None, None, None);
    let mut binary = default_binary();
    let mut table = path.to_path_buf();
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--pieces" => pieces = Some(args.next().ok_or(HELP)?.parse::<usize>()?),
            "--nodes" => nodes = args.next().ok_or(HELP)?.parse()?,
            "--pairs" => pairs = args.next().ok_or(HELP)?.parse()?,
            "--seed" => seed = args.next().ok_or(HELP)?.parse()?,
            "--book" => book = Some(args.next().ok_or(HELP)?.as_str()),
            "--skip" => skip = args.next().ok_or(HELP)?.parse()?,
            "--jobs" => jobs = args.next().ok_or(HELP)?.parse()?,
            "--log" => log = Some(args.next().ok_or(HELP)?),
            "--engine" => binary = args.next().ok_or(HELP)?.into(),
            "--tables" => table = args.next().ok_or(HELP)?.into(),
            "--help" | "-h" => {
                println!("{HELP}");
                return Ok(());
            }
            _ => return Err(HELP.into()),
        }
    }
    if nodes == 0 || pairs == 0 || jobs == 0 {
        return Err("nodes, pairs and jobs must be positive".into());
    }
    if !matches!(pieces, None | Some(5 | 6)) || (pieces.is_some() && book.is_some()) {
        return Err(HELP.into());
    }
    let table = table.canonicalize()?;
    let bytes = table.metadata()?.len();
    let cardinality = tablebase_probe::Tablebase::load(&table)?.max_pieces();
    let pieces = pieces.unwrap_or(5);
    let starts = starts(book, pieces, seed, skip, pairs)?;
    let mut log = log.map(File::create).transpose()?;
    if let Some(f) = &mut log {
        writeln!(f, "{LOG_HEADER}")?;
    }
    let source = book.map_or_else(|| format!("{pieces}-man starts"), str::to_owned);
    println!("{pairs} pairs | {nodes} nodes/move | seed {seed} | skip {skip} | {source}");
    println!(
        "{} | 1 thread, 4 MiB hash each | baseline tables disabled | assisted tables {} ({bytes} bytes, up to {cardinality} pieces)",
        binary.display(),
        table.display()
    );
    let start = Instant::now();
    let mut results = [0; 3];
    let mut scores = vec![0; pairs];
    let (mut hits, mut games_hit, mut interior) = (0, 0, 0);
    let mut searched = [0u64; 2];
    let (mut micros, mut plies) = ([0u128; 2], [0u64; 2]);
    let next = AtomicUsize::new(0);
    thread::scope(|scope| -> Result<()> {
        let (tx, rx) = mpsc::channel();
        for _ in 0..jobs.min(pairs) {
            let tx = tx.clone();
            let (binary, table, starts, next) = (&binary, &table, &starts, &next);
            scope.spawn(move || {
                let worker = || -> Result<()> {
                    let mut engines = [
                        Engine::start(binary, None)?,
                        Engine::start(binary, Some(table))?,
                    ];
                    if engines[1].cardinality != cardinality {
                        return Err("engine loaded an unexpected tablebase size".into());
                    }
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(pos) = starts.get(i) else {
                            return Ok(());
                        };
                        let games = [
                            play(&mut engines, pos.clone(), White, nodes)?,
                            play(&mut engines, pos.clone(), Black, nodes)?,
                        ];
                        if tx.send(Ok((i, games))).is_err() {
                            return Ok(());
                        }
                    }
                };
                if let Err(err) = worker() {
                    let _ = tx.send(Err(err.to_string()));
                }
            });
        }
        drop(tx);
        for complete in 1..=pairs {
            let (i, games) = rx.recv()??;
            for (color, g) in ["w", "b"].into_iter().zip(games) {
                results[g.points] += 1;
                scores[i] += g.points;
                hits += g.hits;
                interior += g.interior;
                games_hit += usize::from(g.hits != 0);
                for j in 0..2 {
                    micros[j] += g.micros[j];
                    plies[j] += g.plies[j];
                    searched[j] += g.nodes[j];
                }
                if let Some(f) = &mut log {
                    writeln!(
                        f,
                        "{}\t{color}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                        i + skip,
                        g.points,
                        g.termination,
                        g.hits,
                        g.first_hit.unwrap_or(0),
                        g.micros[0],
                        g.micros[1],
                        g.history
                    )?;
                }
            }
            if complete % 100 == 0 {
                eprintln!(
                    "{complete}/{pairs} pairs complete in {:.1}s",
                    start.elapsed().as_secs_f64()
                );
            }
        }
        Ok(())
    })?;
    println!(
        "UCI tbhits {hits} assisted, 0 control | {interior} hits above {cardinality} pieces | {games_hit}/{} games with hits",
        2 * pairs
    );
    let avg = |i: usize| micros[i] as f64 / plies[i] as f64;
    println!(
        "Mean elapsed per move (incl. UCI) {:.1} us raw, {:.1} us assisted",
        avg(0),
        avg(1)
    );
    println!(
        "Mean reported nodes per move {:.1} raw, {:.1} assisted",
        searched[0] as f64 / plies[0] as f64,
        searched[1] as f64 / plies[1] as f64
    );
    report(results, &scores);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use shakmaty::CastlingMode;

    #[test]
    fn elo_scale() {
        assert_eq!(elo(0.5), 0.0);
        assert!((elo(0.75) - 190.849).abs() < 0.001);
        assert!((elo(0.25) + elo(0.75)).abs() < 1e-10);
    }

    #[test]
    fn book_splits_are_reproducible_and_disjoint() -> Result<()> {
        let file = std::env::temp_dir().join(format!("tb3-book-{}.epd", std::process::id()));
        fs::write(
            &file,
            "8/1p6/8/8/8/7K/8/k7 w - -  \n8/2p5/8/8/8/7K/8/k7 b - - 0 2\n8/3p4/8/8/8/7K/8/k7 w - -\n",
        )?;
        let book = file.to_str();
        let all = starts(book, 5, 42, 0, 3)?;
        assert_eq!(all[..1], starts(book, 5, 42, 0, 1)?);
        assert_eq!(all[1..], starts(book, 5, 42, 1, 2)?);
        assert!(!all[1..].contains(&all[0]));
        assert!(starts(book, 5, 42, 2, 2).is_err());
        fs::remove_file(file)?;
        Ok(())
    }

    #[test]
    #[ignore = "requires mise run stockfish and data/4man.wdl"]
    fn probes_agree_with_rust() -> Result<()> {
        use tablebase_probe::{Tablebase, Wdl};
        let path = crate::workspace_root().join("data/4man.wdl");
        let tb = Tablebase::load(&path)?;
        let mut engine = Engine::start(&default_binary(), Some(&path))?;
        let mut check = |pos: Chess| -> Result<()> {
            let fen = Fen::from_position(&pos, EnPassantMode::Legal);
            engine.send(&format!("position fen {fen}"))?;
            engine.send("d")?;
            let reply = engine.until("Tablebases WDL:")?;
            let expected = match tb.probe_wdl(&pos)? {
                Wdl::Loss => -2,
                Wdl::Draw => 0,
                Wdl::Win => 2,
            };
            assert_eq!(reply.trim(), format!("{expected} (1)"), "{fen}");
            assert_eq!(
                engine.until("Tablebases DTZ:")?.trim(),
                format!("{} (1)", tb.probe_dtz(&pos).unwrap()),
                "{fen}"
            );
            Ok(())
        };
        let mut rng = Rng::with_seed(42);
        for mut pieces in tb.material_classes() {
            for _ in 0..32 {
                check(sample(&mut rng, &pieces))?;
                for piece in &mut pieces {
                    piece.color = !piece.color;
                }
            }
        }
        for ep in ["d3", "-"] {
            let fen = format!("8/8/8/8/2pP4/8/8/K5k1 b - {ep} 0 1");
            check(fen.parse::<Fen>()?.into_position(CastlingMode::Standard)?)?;
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires mise run stockfish and data/4man.wdl"]
    fn probes_inside_search() -> Result<()> {
        let path = crate::workspace_root().join("data/4man.wdl");
        let fen = "7k/8/8/8/8/8/p2K4/R5r1 w - - 0 1";
        let pos = fen
            .parse::<Fen>()?
            .into_position::<Chess>(CastlingMode::Standard)?;
        for option in [None, Some(path.as_path())] {
            let mut engine = Engine::start(&default_binary(), option)?;
            engine.new_game()?;
            engine.choose(&pos, &format!("position fen {fen}"), 1000)?;
            assert_eq!(engine.interior_hits > 0, option.is_some());
        }
        Ok(())
    }
}
