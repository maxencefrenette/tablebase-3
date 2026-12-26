//! Paired, color-reversed matches with and without tablebases.

mod cache;
mod stats;
use crate::positions::material;
use cache::{Cache, Index, Settings};
use serde::{Deserialize, Serialize};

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
    collections::BTreeSet,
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
  --save NAME     Save games, coverage and timed table snapshot under target/elo/cache.
  --against NAME  Compare against a saved incumbent. Inherit its settings.
  --changed LIST  Replay probes of e.g. KRPPvKRP,dtz:KQvKR (includes misses).
                  Other changed payloads are added automatically.
  --audit N       Check N random skipped games (fixed nodes, default 1%).
  --coverage      List probe frequencies by material and kind.
  --nodes N       Deterministic diagnostic instead of the 1s + 10ms clock.
  --jobs N        Concurrent pairs (default all available cores).
  --table NAME    Keep starts with material that can reach NAME in either
                  orientation, allowing captures and promotions.
  --captures-only Exclude starts requiring promotions to reach NAME.
  --count         Show eligibility without running games.
  --engine FILE   Stockfish binary (default stockfish/src/stockfish).
  --tables FILE   Candidate tablebase.
  --baseline-tables FILE  Compare against an earlier version.
  --log FILE      Write each replayed candidate game to TSV.
  --verbose       Include probe counts, timing, nodes and pair histogram.

Timed screens rerun both versions against raw Stockfish on affected pairs.
These screens and timed --coverage --baseline-tables matches also report a
delta adjusted by the forecast before the first changed probe. This assumes
no earlier effect and zero gain on skipped games. For full confirmation omit
--changed and --coverage. Fixed --nodes reuses unaffected scores.
Use --against NAME --count [--coverage] to inspect a saved run.
Filtering selects starting positions. All loaded tables remain active.
Use benchmark-speed for random probe timing.";

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Native,
    Plain,
    Trace,
}

struct Engine {
    mode: Mode,
    child: Child,
    output: BufReader<ChildStdout>,
    cardinality: usize,
    last_hits: u64,
    last_wdl: f64,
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
    fn start(binary: &Path, table: Option<&Path>, mode: Mode) -> Result<Self> {
        if !binary.is_file() {
            return Err(format!(
                "missing engine {} (build with mise run stockfish)",
                binary.display()
            )
            .into());
        }
        let mut child = Command::new(binary)
            .env(
                "TB3_BENCHMARK",
                match mode {
                    Mode::Native => "",
                    Mode::Plain => "plain",
                    Mode::Trace => "trace",
                },
            )
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let output = BufReader::new(child.stdout.take().unwrap());
        let mut engine = Self {
            mode,
            child,
            output,
            cardinality: 0,
            last_hits: 0,
            last_wdl: 0.0,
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
        if mode != Mode::Native && engine.cardinality != 7 {
            return Err(
                "rebuild Stockfish with mise run stockfish for seven-piece benchmark probes".into(),
            );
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
            if line.starts_with("Unknown command")
                || line.starts_with("info string ERROR:")
                || line.starts_with("No such option:")
            {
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
            if let Some((_, tail)) = line.split_once(" wdl ") {
                let mut values = tail.split_whitespace();
                let w: f64 = values.next().ok_or("missing UCI wins")?.parse()?;
                let l: f64 = values.nth(1).ok_or("missing UCI losses")?.parse()?;
                self.last_wdl = (w - l) / 1000.0;
            }
            if let Some(value) = line.trim_end().strip_prefix(prefix) {
                return Ok(value.to_owned());
            }
        }
    }

    fn new_game(&mut self) -> Result<()> {
        self.last_wdl = 0.0;
        self.send("ucinewgame")?;
        self.send("isready")?;
        self.until("readyok")?;
        Ok(())
    }

    fn coverage(&mut self) -> Result<Vec<String>> {
        self.send("tb3coverage")?;
        Ok(self
            .until("tb3coverage")?
            .split_whitespace()
            .map(str::to_owned)
            .collect())
    }

    fn choose(&mut self, pos: &Chess, history: &str, go: &str) -> Result<Move> {
        self.last_hits = 0;
        self.last_wdl = 0.0;
        self.last_nodes = 0;
        self.send(history)?;
        let start = Instant::now();
        self.send(go)?;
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

#[derive(Clone, Default, Serialize, Deserialize)]
struct Game {
    coverage: Vec<String>,
    flagged: Option<usize>,
    points: usize, // half-points for the assisted side
    #[serde(skip)]
    prior: Option<f64>, // assisted expectation in [-1, 1] before the first relevant probe
    termination: String,
    history: String,
    hits: u64,
    control_hits: u64,
    first_hit: Option<usize>,
    micros: [u128; 2],
    plies: [u64; 2],
    nodes: [u64; 2],
    interior: u64,
}

struct Clock([Duration; 2]);

impl Clock {
    fn go(&self, nodes: Option<u64>) -> String {
        match nodes {
            Some(n) => format!("go nodes {n}"),
            None => format!(
                "go wtime {} btime {} winc 10 binc 10",
                self.0[0].as_millis().max(1),
                self.0[1].as_millis().max(1)
            ),
        }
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

// Never adjudicate a game using WDL or an engine evaluation.
fn play(
    mut engines: [&mut Engine; 2],
    mut pos: Chess,
    assisted: Color,
    nodes: Option<u64>,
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
        let engine = &mut engines[usize::from(enabled)];
        let before_move = engine.elapsed;
        let m = engine.choose(&pos, &history, &clock.go(nodes))?;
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
        if nodes.is_none() && !clock.charge(pos.turn(), spent) {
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
    incumbent: Option<&'a Path>,
    watch: Option<BTreeSet<String>>,
    mode: Mode,
    cardinality: usize,
}

impl Match<'_> {
    fn run(
        &self,
        starts: &[Chess],
        nodes: Option<u64>,
        work: &[usize],
        mut collect: impl FnMut(usize, Game, Option<Game>) -> Result<()>,
    ) -> Result<()> {
        let start = Instant::now();
        let next = AtomicUsize::new(0);
        thread::scope(|scope| -> Result<()> {
            let (tx, rx) = mpsc::channel();
            for _ in 0..self.jobs.min(work.len()) {
                let tx = tx.clone();
                let next = &next;
                scope.spawn(move || {
                    let worker = || -> Result<()> {
                        let mut engines = [
                            Engine::start(
                                self.binary,
                                self.baseline,
                                if self.baseline.is_some() {
                                    self.mode
                                } else {
                                    Mode::Native
                                },
                            )?,
                            Engine::start(self.binary, Some(self.table), self.mode)?,
                        ];
                        engines[1].cardinality = self.cardinality;
                        let mut incumbent = self
                            .incumbent
                            .map(|p| Engine::start(self.binary, Some(p), self.mode))
                            .transpose()?;
                        if self.watch.is_some() {
                            for engine in engines.iter_mut().chain(&mut incumbent) {
                                engine.send("setoption name UCI_ShowWDL value true")?;
                            }
                        }
                        loop {
                            let i = next.fetch_add(1, Ordering::Relaxed);
                            let Some(&id) = work.get(i) else {
                                return Ok(());
                            };
                            let pos = &starts[id / 2];
                            let color = if id.is_multiple_of(2) { White } else { Black };
                            let [control, candidate] = &mut engines;
                            let mut play_one = |opponent: &mut Engine| {
                                play(
                                    [control, opponent],
                                    pos.clone(),
                                    color,
                                    nodes,
                                    self.watch.as_ref(),
                                )
                            };
                            // Counterbalance order within each pair. Each timed run
                            // has a fresh raw opponent game and independent clocks.
                            let (game, reference) = if (i / 2 + i % 2).is_multiple_of(2) {
                                (
                                    play_one(candidate)?,
                                    incumbent.as_mut().map(play_one).transpose()?,
                                )
                            } else {
                                let old = incumbent.as_mut().map(&mut play_one).transpose()?;
                                (play_one(candidate)?, old)
                            };
                            if tx.send(Ok((id, game, reference))).is_err() {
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
            for complete in 1..=work.len() {
                let (id, g, old) = rx.recv()??;
                collect(id, g, old)?;
                if complete % 100 == 0 {
                    eprintln!(
                        "{complete}/{} games complete in {:.1}s",
                        work.len(),
                        start.elapsed().as_secs_f64()
                    );
                }
            }
            Ok(())
        })
    }
}

fn log_game(f: &mut File, id: usize, skip: usize, g: &Game) -> Result<()> {
    let color = if id.is_multiple_of(2) { "w" } else { "b" };
    writeln!(
        f,
        "{}\t{color}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
        id / 2 + skip,
        g.points,
        g.termination,
        g.hits,
        g.first_hit.unwrap_or(0),
        g.micros[0],
        g.micros[1],
        g.history
    )?;
    Ok(())
}

pub fn run(args: &[String], path: &Path) -> Result<()> {
    let started = Instant::now();
    let mut jobs = thread::available_parallelism().map_or(1, usize::from);
    let mut binary = default_binary();
    let (mut table, mut baseline, mut log) = (path, None, None);
    let (mut count, mut verbose, mut coverage, mut captures_only) = (false, false, false, false);
    let (mut changed, mut against, mut save, mut audit) = (None, None, None, None::<usize>);
    let (mut pairs, mut seed, mut skip, mut nodes, mut filter) = (None, None, None, None, None);
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let mut value = || args.next().map(String::as_str).ok_or(HELP);
        match arg.as_str() {
            "--nodes" => nodes = Some(value()?.parse()?),
            "--pairs" => pairs = Some(value()?.parse()?),
            "--seed" => seed = Some(value()?.parse()?),
            "--skip" => skip = Some(value()?.parse()?),
            "--jobs" => jobs = value()?.parse()?,
            "--engine" => binary = value()?.into(),
            "--verbose" => verbose = true,
            "--captures-only" => captures_only = true,
            "--count" => count = true,
            "--table" => filter = Some(value()?.to_owned()),
            "--baseline-tables" => baseline = Some(Path::new(value()?)),
            "--log" => log = Some(Path::new(value()?)),
            "--tables" => table = Path::new(value()?),
            "--save" => save = Some(value()?),
            "--against" => against = Some(value()?),
            "--changed" => changed = Some(value()?),
            "--audit" => audit = Some(value()?.parse()?),
            "--coverage" => coverage = true,
            "--help" | "-h" => {
                println!("{HELP}");
                return Ok(());
            }
            "--dtz" | "--probes" => return Err(format!("use benchmark-speed for {arg}").into()),
            _ => return Err(format!("unknown option {arg}, see benchmark --help").into()),
        }
    }
    if changed.is_some() && against.is_none() {
        return Err("--changed requires --against".into());
    }
    if baseline.is_some() && (against.is_some() || save.is_some()) {
        return Err("saved comparisons always use raw Stockfish as opponent".into());
    }
    if count && (save.is_some() || log.is_some()) {
        return Err("--count does not write games".into());
    }
    if let Some(name) = save
        && cache::path(name)?.exists()
    {
        return Err(format!("cache {name} already exists; choose a new name").into());
    }
    let old = against.map(Cache::load).transpose()?;
    let mut settings = old.as_ref().map(|c| c.settings.clone()).unwrap_or_default();
    if let Some(n) = nodes {
        settings.nodes = Some(n)
    }
    if let Some(n) = pairs {
        settings.pairs = n
    }
    if let Some(n) = seed {
        settings.seed = n
    }
    if let Some(n) = skip {
        settings.skip = n
    }
    if filter.is_some() {
        settings.filter = filter
    }
    settings.captures_only |= captures_only;
    let Settings {
        nodes,
        pairs,
        seed,
        skip,
        ref filter,
        captures_only,
    } = settings;
    if jobs == 0 || pairs == 0 || nodes == Some(0) {
        return Err("nodes, jobs and pairs must be positive".into());
    }
    if audit.is_some() && (changed.is_none() || nodes.is_none()) {
        return Err("--audit requires a fixed-node --changed comparison".into());
    }
    if captures_only && filter.is_none() {
        return Err("--captures-only requires --table".into());
    }
    let source = crate::workspace_root().join(BOOK);
    let target = filter.as_deref().map(material).transpose()?;
    let positions = read_book(&source, target.as_deref(), captures_only)?;
    println!(
        "{BOOK} | {} eligible starts | {}{}",
        positions.len(),
        filter.as_deref().unwrap_or("all material"),
        if captures_only {
            " (captures only)"
        } else {
            ""
        }
    );
    if count && old.is_none() {
        if coverage {
            return Err("--coverage --count needs --against NAME".into());
        }
        return Ok(());
    }
    if !binary.is_file() {
        return Err(format!(
            "missing engine {} (run mise run stockfish)",
            binary.display()
        )
        .into());
    }
    let engine = cache::hash(&binary)?;
    let book = cache::hash(&source)?;
    if let Some(c) = &old {
        c.validate(&settings, &engine, &book)?;
        if count {
            let index = Index::build(&c.games);
            let mask = if let Some(list) = changed {
                index.affected(&c.changes(list, &c.tables)?, c.games.len())
            } else {
                vec![true; c.games.len()]
            };
            let n = mask.iter().filter(|v| **v).count();
            let pairs = mask
                .as_chunks::<2>()
                .0
                .iter()
                .filter(|[a, b]| *a || *b)
                .count();
            println!(
                "{n}/{} cached games selected across {pairs} pairs",
                c.games.len()
            );
            if coverage {
                index.report();
            }
            return Ok(());
        }
    }
    let starts = select(positions, seed, skip, pairs)?;
    if !table.is_file() {
        return Err(format!(
            "missing tables {} (run generate or use --tables)",
            table.display()
        )
        .into());
    }
    let table = table.canonicalize()?;
    let bytes = table.metadata()?.len();
    let database = cache::hash(&table)?;
    // Confirmation runs pay no per-probe tracing overhead unless saving.
    let trace = save.is_some() || changed.is_some() || coverage;
    let tb = tablebase_probe::Tablebase::load(&table)?;
    let cardinality = tb.max_pieces();
    let tables = if trace {
        cache::payloads(&tb)
    } else {
        Default::default()
    };
    drop(tb);
    let baseline = baseline.map(Path::canonicalize).transpose()?;
    let control_hash = baseline.as_deref().map(cache::hash).transpose()?;
    let control = baseline
        .as_ref()
        .map_or_else(|| "disabled".to_string(), |p| p.display().to_string());
    if let Some(name) = filter
        && name.len() - 1 > 7
    {
        return Err(format!("{name} exceeds the seven-piece benchmark limit.").into());
    }
    let mut selected = vec![true; 2 * pairs];
    let mut keys = None;
    if let (Some(c), Some(list)) = (&old, changed) {
        let changed_keys = c.changes(list, &tables)?;
        selected = Index::build(&c.games).affected(&changed_keys, 2 * pairs);
        keys = Some(changed_keys);
        let n = selected.iter().filter(|&&v| v).count();
        println!("{n}/{} cached games touched the changed tables", 2 * pairs);
        if nodes.is_none() {
            for pair in selected.as_chunks_mut::<2>().0 {
                let any = pair[0] || pair[1];
                pair.fill(any);
            }
            println!(
                "Timed screen: fresh comparisons on selected pairs only. Omit --changed for full confirmation."
            );
        }
    }
    let mut work: Vec<_> = (0..2 * pairs).filter(|&i| selected[i]).collect();
    if nodes.is_some() && changed.is_some() {
        let mut rest: Vec<_> = (0..2 * pairs).filter(|&i| !selected[i]).collect();
        Rng::with_seed(seed ^ fastrand::u64(..)).shuffle(&mut rest);
        let n = audit.unwrap_or(rest.len().div_ceil(100)).min(rest.len());
        println!(
            "Replaying {} games, auditing {n}, reusing {} results",
            work.len(),
            rest.len() - n
        );
        work.extend_from_slice(&rest[..n]);
    }
    if nodes.is_none() && work.is_empty() {
        println!("No selected pairs. No timed estimate available.");
        return Ok(());
    }
    let incumbent = old
        .as_ref()
        .filter(|_| nodes.is_none())
        .map(Cache::snapshot);
    if let (Some(c), Some(snapshot)) = (&old, &incumbent)
        && cache::hash(snapshot)? != c.database
    {
        return Err("incumbent snapshot changed".into());
    }
    if let Some(file) = log
        && let Ok(file) = file.canonicalize()
        && (file == table
            || Some(&file) == baseline.as_ref()
            || file == source.canonicalize()?
            || file == binary.canonicalize()?
            || file.starts_with(
                cache::directory()
                    .canonicalize()
                    .unwrap_or_else(|_| cache::directory()),
            ))
    {
        return Err("--log cannot overwrite a benchmark input".into());
    }
    let mut log = log.map(File::create).transpose()?;
    if let Some(f) = &mut log {
        writeln!(f, "{LOG_HEADER}")?;
    }
    if let Some(c) = &old {
        println!(
            "Incumbent {} ({} bytes) | candidate size change {:+} bytes",
            against.unwrap(),
            c.bytes,
            i128::from(bytes) - i128::from(c.bytes)
        );
    }
    let budget = nodes.map_or_else(
        || "1s + 10ms/move per side".to_string(),
        |n| format!("{n} nodes/move"),
    );
    println!(
        "{pairs} source pairs | {budget} | seed {seed} | skip {skip} | jobs {}",
        jobs.min(work.len())
    );
    // Only coverage and cache replays need probes of missing classes.
    let mode = if trace {
        Mode::Trace
    } else if nodes.is_some() && old.is_some() {
        Mode::Plain
    } else {
        Mode::Native
    };
    let limit = if mode == Mode::Native { cardinality } else { 7 };
    println!(
        "Candidate {} ({cardinality} pieces) | baseline tables {control} | probe limit {limit}",
        table.display()
    );
    let mut games: Vec<Option<Game>> = (0..2 * pairs).map(|_| None).collect();
    let mut fresh: Vec<Option<Game>> = (0..2 * pairs).map(|_| None).collect();
    let watch = if nodes.is_some() {
        None
    } else if let Some(base) = baseline.as_ref().filter(|_| coverage) {
        let prior = cache::payloads(&tablebase_probe::Tablebase::load(base)?);
        let changed = cache::different(&prior, &tables);
        (!changed.is_empty()).then(|| cache::probe_keys(&changed))
    } else {
        keys.as_ref().map(cache::probe_keys)
    };
    let runner = Match {
        binary: &binary,
        jobs,
        baseline: baseline.as_deref(),
        table: &table,
        incumbent: incumbent.as_deref(),
        mode,
        watch,
        cardinality,
    };
    runner.run(&starts, nodes, &work, |id, g, other| {
        if !selected[id] {
            let prior = &old.as_ref().unwrap().games[id];
            if prior.history != g.history
                || prior.points != g.points
                || prior.coverage != g.coverage
            {
                return Err(format!(
                    "audit failed for game {id}: skipped game diverged, rebuild the cache"
                )
                .into());
            }
        }
        if let Some(f) = &mut log {
            log_game(f, id, skip, &g)?;
        }
        games[id] = Some(g);
        fresh[id] = other;
        Ok(())
    })?;
    if let (Some(c), Some(snapshot)) = (&old, &incumbent)
        && cache::hash(snapshot)? != c.database
    {
        return Err("incumbent snapshot changed during run".into());
    }
    if cache::hash(&table)? != database
        || baseline.as_deref().map(cache::hash).transpose()? != control_hash
        || cache::hash(&binary)? != engine
        || cache::hash(&source)? != book
    {
        return Err("benchmark inputs changed during run".into());
    }
    let ids: Vec<_> = (0..2 * pairs)
        .filter(|&i| nodes.is_some() || selected[i])
        .collect();
    let prior = old.map(|c| c.games).unwrap_or_default();
    let games: Vec<Game> = games
        .into_iter()
        .enumerate()
        .map(|(i, g)| g.unwrap_or_else(|| prior[i].clone()))
        .collect();
    let actual: Vec<_> = ids.iter().map(|&i| &games[i]).collect();
    let reference: Vec<_> = if prior.is_empty() {
        Vec::new()
    } else {
        ids.iter()
            .map(|&i| fresh[i].as_ref().unwrap_or(&prior[i]))
            .collect()
    };
    if let Some(keys) = keys {
        let touched = Index::build(&games).affected(&keys, games.len());
        let n = work.iter().filter(|&&i| touched[i]).count();
        println!(
            "Candidate reached changed tables in {n}/{} replays",
            work.len()
        );
    }
    println!("Scored {} color-reversed pairs", actual.len() / 2);
    stats::summary(&actual, &reference, verbose, cardinality);
    if runner.watch.is_some() {
        stats::screen(&actual, &reference, pairs);
    }
    println!(
        "Database {bytes} bytes | elapsed {:.2}s",
        started.elapsed().as_secs_f64()
    );
    let frequencies = coverage.then(|| Index::build(&games));
    if let Some(name) = save {
        if nodes.is_none() && ids.len() < games.len() {
            println!(
                "Untested games retained for coverage only. Timed scores are always replayed."
            );
        }
        Cache {
            settings,
            engine,
            book,
            database,
            bytes,
            tables,
            games,
        }
        .save(name, &table)?;
    }
    if let Some(index) = frequencies {
        index.report();
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::positions::sample;
    use shakmaty::CastlingMode;

    #[test]
    fn increment_is_credited_only_after_a_move_in_time() {
        let mut clock = Clock([Duration::from_secs(1); 2]);
        assert_eq!(clock.go(None), "go wtime 1000 btime 1000 winc 10 binc 10");
        assert!(clock.charge(Black, Duration::from_millis(999)));
        assert!(clock.charge(White, Duration::from_micros(12345)));
        assert_eq!(clock.go(None), "go wtime 997 btime 11 winc 10 binc 10");
        assert!(!clock.charge(Black, Duration::from_millis(11)));
        assert_eq!(clock.go(Some(1000)), "go nodes 1000");
    }

    #[test]
    #[ignore = "requires mise run benchmark-setup"]
    fn trace_includes_misses_and_resets_between_games() -> Result<()> {
        let path = crate::workspace_root().join("data/4man.wdl");
        let mut engine = Engine::start(&default_binary(), Some(&path), Mode::Trace)?;
        let fen = "7k/8/8/8/8/8/p2K4/R5r1 w - - 0 1";
        let pos = fen
            .parse::<Fen>()?
            .into_position::<Chess>(CastlingMode::Standard)?;
        engine.choose(&pos, &format!("position fen {fen}"), "go nodes 1000")?;
        engine.send("tb3coverage")?;
        let keys = engine.until("tb3coverage")?;
        assert!(keys.split_whitespace().any(|s| s == "w:KRPvKR"));
        assert!(keys.split_whitespace().any(|s| s == "d:KRPvKR"));
        assert!(keys.split_whitespace().any(|s| s == "w:KRvKR"));
        engine.send("tb3coverage")?;
        assert_eq!(engine.until("tb3coverage")?, "");
        Ok(())
    }

    #[test]
    #[ignore = "requires mise run benchmark-setup"]
    fn coverage_cannot_rank_a_forced_capture_above_the_table_limit() -> Result<()> {
        // Kxa2 is forced. Every child of this five-piece root is covered by
        // four pieces, but Stockfish normally searches the root unaided.
        let path = crate::workspace_root().join("data/4man.wdl");
        let fen = "8/5pp1/8/8/8/8/r1k5/K7 w - - 0 1";
        let pos = fen
            .parse::<Fen>()?
            .into_position::<Chess>(CastlingMode::Standard)?;
        let search = |mode| -> Result<_> {
            let mut engine = Engine::start(&default_binary(), Some(&path), mode)?;
            let mv = engine.choose(&pos, &format!("position fen {fen}"), "go nodes 8192")?;
            if mode == Mode::Trace {
                assert!(engine.coverage()?.iter().any(|k| k == "w:KRPPvK"));
            }
            Ok((mv, engine.last_nodes, engine.last_hits))
        };
        let native = search(Mode::Native)?;
        assert_eq!(native, search(Mode::Trace)?);
        assert_eq!(native, search(Mode::Plain)?);
        Ok(())
    }

    #[test]
    #[ignore = "requires mise run benchmark-setup"]
    fn trace_preserves_fixed_work_games() -> Result<()> {
        let path = crate::workspace_root().join("data/4man.wdl");
        let starts = select(
            read_book(&crate::workspace_root().join(BOOK), None, false)?,
            42,
            0,
            8,
        )?;
        let run = |mode| -> Result<_> {
            let mut engines = [
                Engine::start(&default_binary(), None, Mode::Native)?,
                Engine::start(&default_binary(), Some(&path), mode)?,
            ];
            let mut results = Vec::new();
            let start = Instant::now();
            for pos in &starts {
                for color in [White, Black] {
                    let g = play(engines.each_mut(), pos.clone(), color, Some(1000), None)?;
                    results.push((g.history, g.points));
                }
            }
            eprintln!("16 games in {:?}", start.elapsed());
            Ok(results)
        };
        let native = run(Mode::Native)?;
        let plain = run(Mode::Plain)?;
        let trace = run(Mode::Trace)?;
        assert_eq!(trace, plain);
        assert_eq!(native, plain);
        Ok(())
    }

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
        let dir = crate::workspace_root().join("data");
        let path = if dir.join("5man.wdl").is_file() {
            dir.join("5man.wdl")
        } else {
            dir.join("4man.wdl")
        };
        let tb = Tablebase::load(&path)?;
        let mut engine = Engine::start(&default_binary(), Some(&path), Mode::Native)?;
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
                tb.probe_dtz(&pos)
                    .map_or_else(|| "0 (0)".into(), |d| format!("{d} (1)")),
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
            let mut engine = Engine::start(&default_binary(), option, Mode::Native)?;
            engine.new_game()?;
            engine.choose(&pos, &format!("position fen {fen}"), "go nodes 1000")?;
            assert_eq!(engine.interior_hits > 0, option.is_some());
        }
        Ok(())
    }
}
