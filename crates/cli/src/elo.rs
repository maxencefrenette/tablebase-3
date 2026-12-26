//! Paired, color-reversed matches with and without tablebases.

use crate::positions::material;

use fastrand::Rng;
use shakmaty::{
    CastlingMode, Chess,
    Color::{self, Black, White},
    EnPassantMode, Move, Piece, Position,
    Role::{Bishop, Knight, Pawn, Queen, Rook},
    fen::Fen,
    uci::UciMove,
};
use std::{
    error::Error,
    fs::File,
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
    "pair\tassisted\thalfpoints\tend\thits\tfirst_hit_men\tbaseline_us\tassisted_us\tposition";
const BOOK: &str = "books/UHO_endgames_4555_v2.epd.zip";
const HELP: &str = "Usage: tablebase-3 benchmark [options]

Measure endgame Elo on UHO_endgames_4555_v2. Play both colors with the
same Stockfish executable, one thread and 4 MiB hash per side. The baseline
uses no tables by default. Run mise run benchmark-setup once to get started.

  --pairs N       Sample without replacement (default 2500).
  --seed N        Shuffle seed (default 42).
  --skip N        Skip shuffled positions after filtering (default 0).
  --nodes N       Nodes per move (default 1000).
  --jobs N        Concurrent pairs (default all available cores).
  --table NAME    Keep starts with material that can reach NAME in either
                  orientation, allowing captures and promotions.
  --captures-only Exclude starts requiring promotions to reach NAME.
  --count         Show eligibility without running games.
  --engine FILE   Stockfish binary (default stockfish/src/stockfish).
  --tables FILE   Candidate tablebase.
  --baseline-tables FILE  Compare against an earlier version.
  --log FILE      Write one TSV row per game.
  --verbose       Include probe counts, timing, nodes and pair histogram.

Filtering selects starting positions. All loaded tables remain active.
Use benchmark-speed for random probe timing.";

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

struct Game {
    points: usize, // half-points for the assisted side
    termination: &'static str,
    history: String,
    hits: u64,
    control_hits: u64,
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
    let control_hits = engines[0].total_hits;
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
        control_hits: engines[0].total_hits - control_hits,
        interior: engines[1].interior_hits - interior,
        micros: std::array::from_fn(|i| (engines[i].elapsed - before[i].0).as_micros()),
        plies: std::array::from_fn(|i| engines[i].plies - before[i].1),
        nodes: std::array::from_fn(|i| engines[i].nodes - before[i].2),
    })
}

fn elo(score: f64) -> f64 {
    400.0 * (score / (1.0 - score)).log10()
}

fn report(results: [usize; 3], pairs: &[usize], verbose: bool) {
    let score = pairs.iter().sum::<usize>() as f64 / (4 * pairs.len()) as f64;
    let [losses, draws, wins] = results;
    if verbose {
        let mut histogram = [0usize; 5];
        for &p in pairs {
            histogram[p] += 1;
        }
        println!("Pair counts for 0, 0.5, 1, 1.5, 2 points {histogram:?}");
    }
    println!(
        "Candidate W/D/L {wins}/{draws}/{losses} | score {:.2}%",
        score * 100.0
    );
    let ci = match interval(pairs) {
        Some([lo, hi]) => format!("95% paired bootstrap CI [{:+.1}, {:+.1}]", elo(lo), elo(hi)),
        None => "CI unavailable (no variation between pairs)".to_owned(),
    };
    println!("Endgame Elo {:+.1} | {ci}", elo(score));
}

// Resample whole openings so the two colors stay paired.
fn interval(pairs: &[usize]) -> Option<[f64; 2]> {
    if pairs.iter().all(|&p| p == pairs[0]) {
        return None;
    }
    let mut rng = Rng::with_seed(123);
    let mut sums = Vec::with_capacity(10000);
    for _ in 0..10000 {
        sums.push(
            (0..pairs.len())
                .map(|_| pairs[rng.usize(..pairs.len())])
                .sum::<usize>(),
        );
    }
    sums.sort_unstable();
    Some([250, 9749].map(|i| sums[i] as f64 / (4 * pairs.len()) as f64))
}

fn default_binary() -> PathBuf {
    crate::workspace_root().join("stockfish/src/stockfish")
}

// Necessary material condition, independent of either engine's choices.
// Each missing non-pawn costs one promotion in addition to pawns retained.
fn reachable(pos: &Chess, target: &[Piece], captures_only: bool) -> bool {
    [White, Black].into_iter().any(|first| {
        [White, Black].into_iter().all(|side| {
            let color = if side == White { first } else { !first };
            let have = |role: shakmaty::Role| pos.board().by_piece(role.of(color)).count();
            let need =
                |role: shakmaty::Role| target.iter().filter(|&&p| p == role.of(side)).count();
            let promotions: usize = [Knight, Bishop, Rook, Queen]
                .into_iter()
                .map(|role| need(role).saturating_sub(have(role)))
                .sum();
            (!captures_only || promotions == 0) && have(Pawn) >= need(Pawn) + promotions
        })
    })
}

fn read_book(path: &Path, target: Option<&[Piece]>, captures_only: bool) -> Result<Vec<Chess>> {
    if !path.is_file() {
        return Err(format!("missing {}, run mise run benchmark-setup", path.display()).into());
    }
    let out = Command::new("unzip").arg("-p").arg(path).output()?;
    if !out.status.success() {
        return Err(format!(
            "cannot extract {}: {}",
            path.display(),
            String::from_utf8_lossy(&out.stderr)
        )
        .into());
    }
    let mut positions = Vec::new();
    for line in std::str::from_utf8(&out.stdout)?
        .lines()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let pos = line
            .parse::<Fen>()?
            .into_position::<Chess>(CastlingMode::Standard)?;
        if pos.is_game_over() || pos.halfmoves() >= 100 {
            return Err(format!("finished game in book: {line}").into());
        }
        if target.is_none_or(|t| reachable(&pos, t, captures_only)) {
            positions.push(pos);
        }
    }
    Ok(positions)
}

fn select(mut positions: Vec<Chess>, seed: u64, skip: usize, pairs: usize) -> Result<Vec<Chess>> {
    if skip.saturating_add(pairs) > positions.len() {
        return Err(format!(
            "requested {pairs} pairs after skipping {skip}, only {} eligible starts",
            positions.len()
        )
        .into());
    }
    Rng::with_seed(seed).shuffle(&mut positions);
    Ok(positions.into_iter().skip(skip).take(pairs).collect())
}

struct Match<'a> {
    binary: &'a Path,
    jobs: usize,
    baseline: Option<&'a Path>,
    table: &'a Path,
    cardinality: usize,
}

impl Match<'_> {
    fn run(
        &self,
        starts: &[Chess],
        nodes: u64,
        mut collect: impl FnMut(usize, [Game; 2]) -> Result<()>,
    ) -> Result<()> {
        let start = Instant::now();
        let pairs = starts.len();
        let next = AtomicUsize::new(0);
        thread::scope(|scope| -> Result<()> {
            let (tx, rx) = mpsc::channel();
            for _ in 0..self.jobs.min(pairs) {
                let tx = tx.clone();
                let next = &next;
                scope.spawn(move || {
                    let worker = || -> Result<()> {
                        let mut engines = [
                            Engine::start(self.binary, self.baseline)?,
                            Engine::start(self.binary, Some(self.table))?,
                        ];
                        if engines[1].cardinality != self.cardinality {
                            return Err("engine loaded an unexpected tablebase size".into());
                        }
                        loop {
                            let i = next.fetch_add(1, Ordering::Relaxed);
                            let Some(pos) = starts.get(i) else {
                                return Ok(());
                            };
                            let output = [
                                play(&mut engines, pos.clone(), White, nodes)?,
                                play(&mut engines, pos.clone(), Black, nodes)?,
                            ];
                            if tx.send(Ok((i, output))).is_err() {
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
                let (i, output) = rx.recv()??;
                collect(i, output)?;
                if complete % 100 == 0 {
                    eprintln!(
                        "{complete}/{pairs} starts complete in {:.1}s",
                        start.elapsed().as_secs_f64()
                    );
                }
            }
            Ok(())
        })
    }
}

pub fn run(args: &[String], path: &Path) -> Result<()> {
    let started = Instant::now();
    let (mut nodes, mut pairs, mut seed, mut skip) = (1000u64, 2500usize, 42u64, 0usize);
    let mut jobs = thread::available_parallelism().map_or(1, usize::from);
    let mut binary = default_binary();
    let (mut table, mut baseline, mut log, mut filter) = (path, None, None, None);
    let (mut count, mut captures_only, mut verbose) = (false, false, false);
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--nodes" => nodes = args.next().ok_or(HELP)?.parse()?,
            "--pairs" => pairs = args.next().ok_or(HELP)?.parse()?,
            "--seed" => seed = args.next().ok_or(HELP)?.parse()?,
            "--skip" => skip = args.next().ok_or(HELP)?.parse()?,
            "--jobs" => jobs = args.next().ok_or(HELP)?.parse()?,
            "--engine" => binary = args.next().ok_or(HELP)?.into(),
            "--verbose" => verbose = true,
            "--captures-only" => captures_only = true,
            "--count" => count = true,
            "--table" => filter = Some(args.next().ok_or(HELP)?.as_str()),
            "--baseline-tables" => baseline = Some(Path::new(args.next().ok_or(HELP)?)),
            "--log" => log = Some(args.next().ok_or(HELP)?),
            "--tables" => table = Path::new(args.next().ok_or(HELP)?),
            "--help" | "-h" => {
                println!("{HELP}");
                return Ok(());
            }
            "--dtz" | "--probes" => return Err(format!("use benchmark-speed for {arg}").into()),
            _ => return Err(format!("unknown option {arg}, see benchmark --help").into()),
        }
    }
    if nodes == 0 || jobs == 0 || pairs == 0 {
        return Err("nodes, jobs and pairs must be positive".into());
    }
    if captures_only && filter.is_none() {
        return Err("--captures-only requires --table".into());
    }
    let target = filter.map(material).transpose()?;
    let source = crate::workspace_root().join(BOOK);
    let positions = read_book(&source, target.as_deref(), captures_only)?;
    println!(
        "{BOOK} | {} eligible starts | {}{}",
        positions.len(),
        filter.unwrap_or("all material"),
        if captures_only {
            " (captures only)"
        } else {
            ""
        }
    );
    if count {
        return Ok(());
    }
    let starts = select(positions, seed, skip, pairs)?;
    if !table.is_file() {
        return Err(format!(
            "missing tables at {}, run generate or supply --tables",
            table.display()
        )
        .into());
    }
    let table = table.canonicalize()?;
    let bytes = table.metadata()?.len();
    let cardinality = tablebase_probe::Tablebase::load(&table)?.max_pieces();

    let baseline = baseline.map(Path::canonicalize).transpose()?;
    let control = baseline
        .as_ref()
        .map_or_else(|| "disabled".to_string(), |p| p.display().to_string());
    if let Some(name) = filter
        && name.len() - 1 > cardinality
    {
        return Err(format!("{name} exceeds the {cardinality}-piece candidate database. Use --count to inspect eligibility.").into());
    }
    if let Some(file) = log
        && let Ok(file) = Path::new(file).canonicalize()
        && (file == table
            || Some(&file) == baseline.as_ref()
            || file == source.canonicalize()?
            || file == binary.canonicalize()?)
    {
        return Err("--log cannot overwrite a benchmark input".into());
    }
    let mut log = log.map(File::create).transpose()?;
    if let Some(f) = &mut log {
        writeln!(f, "{LOG_HEADER}")?;
    }
    println!(
        "{pairs} pairs | {nodes} nodes/move | seed {seed} | skip {skip} | jobs {}",
        jobs.min(pairs)
    );
    println!(
        "Candidate {} (up to {cardinality} pieces) | baseline tables {control}",
        table.display()
    );
    if verbose {
        println!("{} | 1 thread, 4 MiB hash each", binary.display());
    }
    let mut results = [0; 3];
    let mut scores = vec![0; pairs];
    let (mut hits, mut games_hit, mut interior) = (0, 0, 0);
    let mut control_hits = 0;
    let mut searched = [0u64; 2];
    let (mut micros, mut plies) = ([0u128; 2], [0u64; 2]);
    Match {
        binary: &binary,
        jobs,
        baseline: baseline.as_deref(),
        table: &table,
        cardinality,
    }
    .run(&starts, nodes, |i, games| {
        for (color, g) in ["w", "b"].into_iter().zip(games) {
            results[g.points] += 1;
            scores[i] += g.points;
            hits += g.hits;
            control_hits += g.control_hits;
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
        Ok(())
    })?;
    if verbose {
        println!(
            "UCI tbhits {hits} candidate, {control_hits} baseline | {interior} hits above {cardinality} pieces | {games_hit}/{} games with hits",
            2 * pairs
        );
        let avg = |i: usize| micros[i] as f64 / plies[i] as f64;
        println!(
            "Mean elapsed per move (incl. UCI) {:.1} us baseline, {:.1} us candidate",
            avg(0),
            avg(1)
        );
        println!(
            "Mean reported nodes per move {:.1} baseline, {:.1} candidate",
            searched[0] as f64 / plies[0] as f64,
            searched[1] as f64 / plies[1] as f64
        );
    }
    report(results, &scores, verbose);
    println!(
        "Database {bytes} bytes | elapsed {:.2}s",
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::positions::sample;
    use shakmaty::CastlingMode;

    #[test]
    fn material_and_promotions() -> Result<()> {
        let target = material("KRPPvKRP")?;
        let fits = |name: &str, captures_only| {
            let pos = crate::positions::sample(&mut Rng::with_seed(17), &material(name).unwrap());
            reachable(&pos, &target, captures_only)
        };
        assert!(fits("KRPvKQRPP", true)); // swapped colors and extra queen
        assert!(!fits("KRPvKRP", false));
        assert!(fits("KPPPvKRP", false));
        assert!(!fits("KPPPvKRP", true));
        assert!(!fits("KPPvKRP", false)); // can't promote a required pawn
        assert!(!fits("KRRPPPPvKP", false)); // can't transfer a rook
        Ok(())
    }

    #[test]
    fn elo_scale() {
        assert_eq!(elo(0.5), 0.0);
        assert!((elo(0.75) - 190.849).abs() < 0.001);
        assert!((elo(0.25) + elo(0.75)).abs() < 1e-10);
    }

    #[test]
    fn book_splits_are_reproducible_and_disjoint() -> Result<()> {
        let mut rng = Rng::with_seed(123);
        let positions: Vec<_> = (0..3)
            .map(|_| sample(&mut rng, &material("KQvK").unwrap()))
            .collect();
        let starts = |skip, pairs| select(positions.clone(), 42, skip, pairs);
        let all = starts(0, 3)?;
        assert_eq!(all[..1], starts(0, 1)?);
        assert_eq!(all[1..], starts(1, 2)?);
        assert!(!all[1..].contains(&all[0]));
        assert!(starts(2, 2).is_err());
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
