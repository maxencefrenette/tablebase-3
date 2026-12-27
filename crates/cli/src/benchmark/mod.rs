//! Paired, color-reversed matches with and without tablebases.
pub(crate) mod frontier;
pub(crate) mod queries;

pub(crate) mod analysis;
mod cache;
mod checkpoint;
mod stats;
use crate::positions::material;
use cache::{Cache, Index, Settings};

mod engine;
mod forecast;
mod game;
mod history;
mod openings;
#[cfg(test)]
mod tests;
use engine::{Engine, Mode, default_binary};
use game::{Game, play};
use openings::{BOOK, read_book, select};
use shakmaty::{
    Chess,
    Color::{Black, White},
};
use std::{
    collections::BTreeSet,
    error::Error,
    fs::File,
    io::Write,
    path::Path,
    sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc,
    },
    thread,
    time::Instant,
};
use tablebase_probe::format;
type Result<T> = std::result::Result<T, Box<dyn Error>>;
const LOG_HEADER: &str =
    "pair\tassisted\thalfpoints\tend\thits\tfirst_hit_men\tbaseline_us\tassisted_us\tposition";
const HELP: &str = "Usage: tablebase-3 benchmark [options]

Measure endgame Elo on 12-piece Fishtest positions. Play both colors with the
same Stockfish executable, one thread and 4 MiB hash per side. The baseline
uses no tables by default. Each side gets 1s + 10ms per move.
Run mise run benchmark-setup once to get started.

  --pairs N       Sample without replacement (default 2500).
  --seed N        Shuffle seed (default 42).
  --skip N        Skip shuffled positions after filtering (default 0).
  --save NAME     Save games, coverage and timed table snapshot under data/elo/cache.
  --resume NAME   Resume a saved run with matching inputs. Optionally override --jobs.
  --replay NAME    Restart both colors one move before entering --table in saved games.
                   One start per original opening, fresh clocks and repetition history.
  --against NAME  Compare against a saved incumbent. Inherit its settings.
  --changed LIST  Replay probes of e.g. KRPPvKRP,dtz:KQvKR (includes misses).
                  Other changed payloads are added automatically.
  --coverage      List probe frequencies by material and kind.
  --jobs N        Concurrent pairs (default all available cores).
  --table NAME    Keep starts with material that can reach NAME in either
                  orientation, allowing captures and promotions.
  --no-underpromotions Allow queen promotions only when filtering starts.
  --captures-only Exclude starts requiring promotions to reach NAME.
  --count         Show eligibility without running games.
  --engine FILE   Stockfish binary (default stockfish/src/stockfish).
  --tier NAME     Use small, medium or large (default largest installed).
  --tables FILE   Candidate tablebase instead of --tier.
  --baseline-tables FILE  Compare against an earlier version.
  --forecast      With --baseline-tables, add a post-match estimate using
                  the first playable position with at most seven pieces.
                  Assume no earlier effect. Use without --coverage.
  --log FILE      Write each replayed candidate game to TSV.
  --verbose       Include probe counts, timing, nodes and pair histogram.

Timed screens rerun both versions against raw Stockfish on affected pairs.
These screens and timed --coverage --baseline-tables matches also report a
delta adjusted by the forecast before the first changed probe. This assumes
no earlier effect and zero gain on skipped games. For full confirmation omit
--changed and --coverage.
Use --against NAME --count [--coverage] to inspect a saved run.
Filtering selects starting positions. All loaded tables remain active.
Use benchmark-speed for Stockfish trace or random probe timing.";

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
                                play([control, opponent], pos.clone(), color, self.watch.as_ref())
                            };
                            // Counterbalance order within each pair. Each timed run
                            // has a fresh raw opponent game and independent clocks.
                            let (game, reference) = if (id / 2 + id % 2).is_multiple_of(2) {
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
    let resume = args.iter().position(|a| a == "--resume");
    let mut journal = None;
    let mut original = args.to_vec();
    let mut override_jobs = None;
    if let Some(i) = resume {
        let name = args.get(i + 1).ok_or(HELP)?;
        original.drain(i..i + 2);
        match original.as_slice() {
            [] => (),
            [flag, n] if flag == "--jobs" => override_jobs = Some(n.parse::<usize>()?),
            _ => return Err("use --resume NAME [--jobs N] alone".into()),
        }
        let j = checkpoint::Journal::open(name, true)?;
        original = j.header()?.args;
        if !original
            .windows(2)
            .any(|a| a[0] == "--save" && a[1] == *name)
        {
            return Err("wrong checkpoint name".into());
        }
        journal = Some(j);
    }
    let args = &original;
    let mut jobs = thread::available_parallelism().map_or(1, usize::from);
    let mut binary = default_binary();
    let mut forecast = false;
    let mut replay = None;
    let (mut table, mut baseline, mut log) = (path, None, None);
    let mut no_underpromotions = false;
    let (mut count, mut verbose, mut coverage, mut captures_only) = (false, false, false, false);
    let (mut changed, mut against, mut save) = (None, None, None);
    let (mut pairs, mut seed, mut skip, mut filter) = (None, None, None, None);
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let mut value = || args.next().map(String::as_str).ok_or(HELP);
        match arg.as_str() {
            "--pairs" => pairs = Some(value()?.parse()?),
            "--seed" => seed = Some(value()?.parse()?),
            "--skip" => skip = Some(value()?.parse()?),
            "--jobs" => jobs = value()?.parse()?,
            "--engine" => binary = value()?.into(),
            "--verbose" => verbose = true,
            "--no-underpromotions" => no_underpromotions = true,
            "--captures-only" => captures_only = true,
            "--count" => count = true,
            "--table" => filter = Some(value()?.to_owned()),
            "--baseline-tables" => baseline = Some(Path::new(value()?)),
            "--log" => log = Some(Path::new(value()?)),
            "--tables" => table = Path::new(value()?),
            "--save" => save = Some(value()?),
            "--replay" => replay = Some(value()?),
            "--against" => against = Some(value()?),
            "--changed" => changed = Some(value()?),
            "--coverage" => coverage = true,
            "--forecast" => forecast = true,
            "--help" | "-h" => {
                println!("{HELP}");
                return Ok(());
            }
            "--dtz" | "--probes" => return Err(format!("use benchmark-speed for {arg}").into()),
            _ => return Err(format!("unknown option {arg}, see benchmark --help").into()),
        }
    }
    if let Some(n) = override_jobs {
        jobs = n
    }
    if replay.is_some()
        && (filter.is_none()
            || captures_only
            || no_underpromotions
            || against.is_some()
            || forecast)
    {
        return Err(
            "--replay requires --table and cannot use --against, --forecast or promotion filters"
                .into(),
        );
    }
    if changed.is_some() && against.is_none() {
        return Err("--changed requires --against".into());
    }
    if baseline.is_some() && against.is_some() {
        return Err("saved comparisons always use raw Stockfish as opponent".into());
    }
    if forecast && (baseline.is_none() || coverage || count) {
        return Err("--forecast requires --baseline-tables without --coverage or --count".into());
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
    settings.no_underpromotions |= no_underpromotions;
    let mode = match (settings.captures_only, settings.no_underpromotions) {
        (true, true) => return Err("choose only one promotion filter".into()),
        (true, false) => openings::Promotions::None,
        (false, true) => openings::Promotions::Queens,
        _ => openings::Promotions::All,
    };
    if jobs == 0 || settings.pairs == 0 {
        return Err("jobs and pairs must be positive".into());
    }
    if (settings.captures_only || settings.no_underpromotions) && settings.filter.is_none() {
        return Err("promotion filters require --table".into());
    }
    let target = settings.filter.as_deref().map(material).transpose()?;
    if target.as_ref().is_some_and(|p| p.len() > 7) {
        return Err("material exceeds the seven-piece benchmark limit".into());
    }
    let (source, positions) = if let Some(name) = replay {
        let c = Cache::load(name)?;
        let class = tablebase_probe::material_name(target.as_ref().unwrap());
        let games: Vec<_> = c.measured_games().map(|(_, g)| g).collect();
        let starts = history::starts(&games, &class, settings.seed)?;
        println!(
            "Conditional replay from {name} | {} eligible opening pairs entering {class} | fresh clocks",
            starts.len()
        );
        if pairs.is_none() {
            settings.pairs = starts.len().saturating_sub(settings.skip);
        }
        (cache::path(name)?, openings::Openings::Replay(starts))
    } else {
        let source = crate::workspace_root().join(BOOK);
        let positions = read_book(&source, target.as_deref(), mode)?;
        println!(
            "{BOOK} | {} eligible starts | {}{}",
            positions.len(),
            settings.filter.as_deref().unwrap_or("all material"),
            if settings.captures_only {
                " (captures only)"
            } else if settings.no_underpromotions {
                " (queen promotions only)"
            } else {
                ""
            }
        );
        (source, positions)
    };
    let Settings {
        pairs, seed, skip, ..
    } = settings;
    if count && old.is_none() {
        if coverage {
            return Err("--coverage --count needs --against NAME".into());
        }
        return Ok(());
    }
    if pairs == 0 {
        return Err("no matching replay starts after skipping".into());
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
        if c.baseline.is_some() || c.replay.is_some() {
            return Err("--against needs a saved raw-opponent comparison".into());
        }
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
    let bytes = format::size(&table)?;
    let database = cache::archive_hash(&table)?;
    // Confirmation runs pay no per-probe tracing overhead unless saving.
    let trace = (save.is_some() && baseline.is_none()) || changed.is_some() || coverage;
    let tb = tablebase_probe::Tablebase::load(&table)?;
    let cardinality = tb.max_pieces();
    let tables = if trace {
        cache::payloads(&tb)
    } else {
        Default::default()
    };
    drop(tb);
    let baseline = baseline.map(Path::canonicalize).transpose()?;
    let control_hash = baseline.as_deref().map(cache::archive_hash).transpose()?;
    let control = baseline
        .as_ref()
        .map_or_else(|| "disabled".to_string(), |p| p.display().to_string());
    let mut selected = vec![true; 2 * pairs];
    let mut keys = None;
    if let (Some(c), Some(list)) = (&old, changed) {
        let changed_keys = c.changes(list, &tables)?;
        selected = Index::build(&c.games).affected(&changed_keys, 2 * pairs);
        keys = Some(changed_keys);
        let n = selected.iter().filter(|&&v| v).count();
        println!("{n}/{} cached games touched the changed tables", 2 * pairs);
        for pair in selected.as_chunks_mut::<2>().0 {
            let any = pair[0] || pair[1];
            pair.fill(any);
        }
        println!(
            "Timed screen: fresh comparisons on selected pairs only. Omit --changed for full confirmation."
        );
    }
    let work: Vec<_> = (0..2 * pairs).filter(|&i| selected[i]).collect();
    if work.is_empty() {
        println!("No selected pairs. No timed estimate available.");
        return Ok(());
    }
    let incumbent = old.as_ref().map(Cache::snapshot);
    if let (Some(c), Some(snapshot)) = (&old, &incumbent)
        && cache::archive_hash(snapshot)? != c.database
    {
        return Err("incumbent snapshot changed".into());
    }
    if let Some(file) = log
        && let Some(file) = file
            .canonicalize()
            .ok()
            .or_else(|| Some(file.parent()?.canonicalize().ok()?.join(file.file_name()?)))
        && (format::files(&table).contains(&file)
            || baseline
                .as_ref()
                .is_some_and(|p| format::files(p).contains(&file))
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
    if let Some(c) = &old {
        println!(
            "Incumbent {} ({} bytes) | candidate size change {:+} bytes",
            against.unwrap(),
            c.bytes,
            i128::from(bytes) - i128::from(c.bytes)
        );
    }
    println!(
        "{pairs} source pairs | 1s + 10ms/move per side | seed {seed} | skip {skip} | jobs {}",
        jobs.min(work.len())
    );
    let mode = if trace { Mode::Trace } else { Mode::Native };
    let limit = if mode == Mode::Native { cardinality } else { 7 };
    println!(
        "Candidate {} ({cardinality} pieces) | baseline tables {control} | probe limit {limit}",
        table.display()
    );
    let mut games: Vec<Option<Game>> = (0..2 * pairs).map(|_| None).collect();
    let mut fresh: Vec<Option<Game>> = (0..2 * pairs).map(|_| None).collect();
    let mut pending = work.clone();
    if let Some(name) = save {
        let header = checkpoint::Header {
            args: original.clone(),
            version: cache::VERSION.into(),
            engine: engine.clone(),
            book: book.clone(),
            database: database.clone(),
            baseline: control_hash.clone(),
            incumbent: against.map(|s| cache::hash(&cache::path(s)?)).transpose()?,
            settings: settings.clone(),
        };
        if let Some(j) = &mut journal {
            j.restore(&header, &selected, &mut games, &mut fresh)?;
            pending.retain(|&i| games[i].is_none());
            println!(
                "Restored {} complete pairs, {} remaining",
                (work.len() - pending.len()) / 2,
                pending.len() / 2
            );
        } else {
            let mut j = checkpoint::Journal::open(name, false)?;
            j.start(&header)?;
            journal = Some(j);
        }
    }
    let mut log = log.map(File::create).transpose()?;
    if let Some(f) = &mut log {
        writeln!(f, "{LOG_HEADER}")?;
        for &id in &work {
            if let Some(g) = &games[id] {
                log_game(f, id, skip, g)?;
            }
        }
    }
    let watch = if let Some(base) = baseline.as_ref().filter(|_| coverage) {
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
    runner.run(&starts, &pending, |id, g, other| {
        if let Some(f) = &mut log {
            log_game(f, id, skip, &g)?;
        }
        games[id] = Some(g);
        fresh[id] = other;
        if let Some(j) = &mut journal {
            j.record(id, &games, &fresh)?;
        }
        Ok(())
    })?;
    if let (Some(c), Some(snapshot)) = (&old, &incumbent)
        && cache::archive_hash(snapshot)? != c.database
    {
        return Err("incumbent snapshot changed during run".into());
    }
    let prior = old.map(|c| c.games).unwrap_or_default();
    let mut games: Vec<Game> = games
        .into_iter()
        .enumerate()
        .map(|(i, g)| g.unwrap_or_else(|| prior[i].clone()))
        .collect();
    if forecast && let Some(base) = &baseline {
        forecast::apply(&binary, base, jobs, &mut games)?;
    }
    if cache::archive_hash(&table)? != database
        || baseline.as_deref().map(cache::archive_hash).transpose()? != control_hash
        || cache::hash(&binary)? != engine
        || cache::hash(&source)? != book
    {
        return Err("benchmark inputs changed during run".into());
    }
    let actual: Vec<_> = work.iter().map(|&i| &games[i]).collect();
    let reference: Vec<_> = fresh.iter().flatten().collect();
    if let Some(keys) = keys {
        let touched = Index::build(&games).affected(&keys, games.len());
        let n = work.iter().filter(|&&i| touched[i]).count();
        println!(
            "Candidate reached changed tables in {n}/{} replays",
            work.len()
        );
    }
    println!("Scored {} color-reversed pairs", actual.len() / 2);
    stats::summary(&actual, &reference, verbose, cardinality, replay.is_some());
    if forecast {
        stats::screen(
            &actual,
            &reference,
            pairs,
            "reached ≤7 pieces (assumes no earlier effect)",
        );
    } else if runner.watch.is_some() {
        stats::screen(&actual, &reference, pairs, "reached a changed probe");
    }
    println!(
        "Database {bytes} bytes | elapsed {:.2}s",
        started.elapsed().as_secs_f64()
    );
    let frequencies = coverage.then(|| Index::build(&games));
    if let Some(name) = save {
        if work.len() < games.len() {
            println!(
                "Untested games retained for coverage only. Timed scores are always replayed."
            );
        }
        Cache {
            settings,
            engine,
            book,
            database,
            layers: format::files(&table).len(),
            baseline: control_hash,
            replay: replay.map(str::to_owned),
            measured: (work.len() < games.len())
                .then(|| work.iter().step_by(2).map(|id| id / 2).collect()),
            bytes,
            tables,
            games,
        }
        .save(name, &table)?;
        if let Some(j) = journal {
            j.finish()?;
        }
    }
    if let Some(index) = frequencies {
        index.report();
    }
    Ok(())
}
