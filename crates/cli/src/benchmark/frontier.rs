//! Matched endgame experiment. One observation is a single opening played
//! with both colors for every tier against the same disabled-table engine.
use super::{
    BOOK, Black, Chess, Engine, Game, Mode, Result, White, cache, default_binary, play, read_book,
    select, stats::elo,
};
use crate::{tiers::NAMES, workspace_root};
use serde::{Deserialize, Serialize};
use std::{
    fs::{self, File},
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc,
    },
    thread,
    time::Instant,
};
use tablebase_probe::format::{self, LAYERS};

const HELP: &str =
    "Usage: tablebase-3 benchmark-frontier [--pairs N] [--jobs N] [--seed N] [--skip N]
         [--dir DIR] [--engine FILE] [--save NAME] [--chart FILE]
       tablebase-3 benchmark-frontier --report NAME [--report NEXT ...] [--against OLD ...] [--chart FILE]
Play 2,500 10-piece Fishtest opening pairs by default. Use all available cores unless
--jobs N is supplied. Each worker holds two engines (Stockfish 12 NNUE by default).
Each opening gets six games, both colors for each tier against raw Stockfish.
One thread per engine, 4 MiB hash, 1 second + 10 ms per move.
--dir defaults to data/tablebase. --save retains complete openings under
data/elo/cache. --report regenerates results without playing games.
Repeat --report for consecutive ranges of the same shuffled book and inputs.
With --report, use --against OLD to measure the change from an earlier allocation.
Repeat --against for consecutive ranges. Both sides must use the same openings
and engine. Each allocation is scored at its own cumulative byte sizes.
--chart writes the measured linear storage curve and paired 95% intervals.";

#[derive(Clone, Serialize, Deserialize, PartialEq)]
struct Run {
    version: String,
    book: String,
    engine: String,
    seed: u64,
    skip: usize,
    pairs: usize,
    sizes: [u64; 3],
    hashes: [String; 3],
}
impl Run {
    // Pool only disjoint, consecutive book ranges. Repeated starts would
    // silently give too much weight to some positions in the bootstrap.
    fn extend(&mut self, next: &Self) -> Result<()> {
        if self.skip.checked_add(self.pairs) != Some(next.skip)
            || *next
                != (Self {
                    skip: next.skip,
                    pairs: next.pairs,
                    ..self.clone()
                })
        {
            return Err("expected the next book range with identical seed, book, engine, protocol and layers".into());
        }
        self.pairs = self
            .pairs
            .checked_add(next.pairs)
            .ok_or("too many openings")?;
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
struct Opening {
    id: usize,
    games: [[Game; 2]; 3],
}
impl Opening {
    fn scores(&self) -> [usize; 3] {
        self.games.each_ref().map(|[w, b]| w.points + b.points)
    }
}

fn inputs(dir: &Path, binary: &Path, seed: u64, skip: usize, pairs: usize) -> Result<Run> {
    let mut sizes = [0; 3];
    let mut hashes = [String::new(), String::new(), String::new()];
    for (i, name) in LAYERS.iter().enumerate() {
        let path = dir.join(name);
        sizes[i] = format::size(&path)?;
        hashes[i] = cache::hash(&path)?;
    }
    if sizes[2] > format::LIMIT {
        return Err(format!("combined tiers exceed {} GB", format::LIMIT_GB).into());
    }
    Ok(Run {
        version: cache::VERSION.into(),
        book: cache::hash(&workspace_root().join(BOOK))?,
        engine: cache::hash(binary)?,
        seed,
        skip,
        pairs,
        sizes,
        hashes,
    })
}

// Reuse the raw engine, but keep only ONE assisted process per worker.
// Amortize startup over a short block. Counterbalance all six possible
// tier orders across successive blocks, and alternate the starting color.
const BLOCK: usize = 8;
fn order(block: usize) -> [usize; 3] {
    let mut tiers = [0, 1, 2];
    tiers.rotate_left(block % 3);
    if block % 2 == 1 {
        tiers.reverse()
    }
    tiers
}

fn matches(
    binary: &Path,
    dir: &Path,
    starts: &[Chess],
    jobs: usize,
    mut collect: impl FnMut(Opening) -> Result<()>,
) -> Result<()> {
    let next = AtomicUsize::new(0);
    let batch = BLOCK.min(starts.len().div_ceil(jobs));
    thread::scope(|scope| -> Result<()> {
        let (tx, rx) = mpsc::channel();
        for _ in 0..jobs.min(starts.len()) {
            let tx = tx.clone();
            let next = &next;
            scope.spawn(move || {
                let worker = || -> Result<()> {
                    let mut raw = Engine::start(binary, None, Mode::Native)?;
                    loop {
                        let first = next.fetch_add(batch, Ordering::Relaxed);
                        if first >= starts.len() {
                            break;
                        }
                        let mut block: Vec<_> = (first..(first + batch).min(starts.len()))
                            .map(|id| Opening {
                                id,
                                games: Default::default(),
                            })
                            .collect();
                        for tier in order(first / batch) {
                            let path = dir.join(LAYERS[tier]);
                            let mut assisted = Engine::start(binary, Some(&path), Mode::Native)?;
                            for row in &mut block {
                                for side in [row.id % 2, 1 - row.id % 2] {
                                    row.games[tier][side] = play(
                                        [&mut raw, &mut assisted],
                                        starts[row.id].clone(),
                                        [White, Black][side],
                                    )?;
                                }
                            }
                        }
                        for row in block {
                            if tx.send(Ok(row)).is_err() {
                                return Ok(());
                            }
                        }
                    }
                    Ok(())
                };
                if let Err(e) = worker() {
                    let _ = tx.send(Err(e.to_string()));
                }
            });
        }
        drop(tx);
        for _ in starts {
            collect(rx.recv()??)?
        }
        Ok(())
    })
}

fn logfile(name: &str) -> Result<PathBuf> {
    Ok(cache::path(name)?.with_extension("frontier.jsonl"))
}
pub(super) fn large_games(name: &str) -> Result<std::collections::BTreeMap<usize, Game>> {
    let (_, rows) = load(BufReader::new(File::open(logfile(name)?)?))?;
    Ok(rows
        .into_iter()
        .flat_map(|o| {
            let [_, _, large] = o.games;
            large
        })
        .enumerate()
        .collect())
}
fn start(g: &Game) -> Option<&str> {
    g.history.split_once(" moves").map(|(fen, _)| fen)
}

fn load(input: impl BufRead) -> Result<(Run, Vec<Opening>)> {
    let mut rows = input.lines();
    let run: Run = serde_json::from_str(&rows.next().ok_or("empty run")??)?;
    let mut data = rows
        .map(|row| Ok(serde_json::from_str::<Opening>(&row?)?))
        .collect::<Result<Vec<_>>>()?;
    data.sort_unstable_by_key(|o| o.id);
    if run.version != cache::VERSION
        || run.pairs == 0
        || data.len() != run.pairs
        || data.iter().enumerate().any(|(i, row)| {
            let fen = start(&row.games[0][0]);
            i != row.id
                || fen.is_none()
                || row.games.iter().flatten().any(|g| {
                    start(g) != fen
                        || g.flagged.is_some() != (g.termination == "time")
                        || g.points > 2
                        || g.flagged.is_some_and(|f| f > 1)
                        || g.control_hits != 0
                })
        })
    {
        return Err("incomplete or invalid frontier log".into());
    }
    Ok((run, data))
}

fn pooled(names: &[&str]) -> Result<(Run, Vec<Opening>)> {
    let (name, rest) = names.split_first().ok_or(HELP)?;
    let read = |name: &str| load(BufReader::new(File::open(logfile(name)?)?));
    let (mut run, mut data) = read(name)?;
    for name in rest {
        let (next, rows) = read(name)?;
        run.extend(&next)?;
        data.extend(rows);
    }
    Ok((run, data))
}

pub(crate) fn run(args: &[String]) -> Result<()> {
    let started = Instant::now();
    let mut dir = workspace_root().join("data/tablebase");
    let mut binary = default_binary();
    let mut jobs = thread::available_parallelism().map_or(1, usize::from);
    let (mut pairs, mut seed, mut skip) = (2500, 42, 0);
    let (mut save, mut reports, mut chart) = (None, Vec::new(), None);
    let mut against = Vec::new();
    let mut options = args.iter();
    while let Some(flag) = options.next() {
        let mut value = || options.next().map(String::as_str).ok_or(HELP);
        match flag.as_str() {
            "--dir" => dir = value()?.into(),
            "--engine" => binary = value()?.into(),
            "--jobs" => jobs = value()?.parse()?,
            "--pairs" => pairs = value()?.parse()?,
            "--seed" => seed = value()?.parse()?,
            "--skip" => skip = value()?.parse()?,
            "--save" => save = Some(value()?),
            "--report" => reports.push(value()?),
            "--against" => against.push(value()?),
            "--chart" => chart = Some(Path::new(value()?)),
            "--help" | "-h" => {
                println!("{HELP}");
                return Ok(());
            }
            _ => return Err(HELP.into()),
        }
    }
    if let Some(file) = chart
        && file.extension().is_none_or(|ext| ext != "svg")
    {
        return Err("expected a .svg chart filename".into());
    }
    if !reports.is_empty() || !against.is_empty() {
        if reports.is_empty()
            || args.len() != 2 * (reports.len() + against.len() + usize::from(chart.is_some()))
        {
            return Err(HELP.into());
        }
        let (run, data) = pooled(&reports)?;
        if !against.is_empty() {
            let (old, rows) = pooled(&against)?;
            let change = comparison(&run, &data, &old, &rows)?;
            println!(
                "Paired change from {} | small {} | medium {} | large {} | normalized AUC {}",
                against.join(" + "),
                change[0],
                change[1],
                change[2],
                change[3]
            );
        }
        return summarize(&run, &data, chart);
    }
    if pairs == 0 || jobs == 0 {
        return Err("pairs and jobs must be positive".into());
    }
    let dir = dir.canonicalize()?;
    let starts = select(
        read_book(&workspace_root().join(BOOK), None, Default::default())?,
        seed,
        skip,
        pairs,
    )?;
    let run = inputs(&dir, &binary, seed, skip, pairs)?;
    let mut out = if let Some(name) = save {
        fs::create_dir_all(cache::directory())?;
        let mut file = File::create_new(logfile(name)?)?;
        writeln!(file, "{}", serde_json::to_string(&run)?)?;
        Some(file)
    } else {
        None
    };
    println!(
        "{pairs} openings | {} games | {jobs} workers | seed {seed} | skip {skip} | 1s + 10ms",
        pairs * 6
    );
    let mut data = Vec::new();
    matches(&binary, &dir, &starts, jobs, |row| {
        if let Some(f) = &mut out {
            writeln!(f, "{}", serde_json::to_string(&row)?)?
        }
        data.push(row);
        if data.len().is_multiple_of(25) || data.len() == pairs {
            eprintln!(
                "{}/{pairs} complete openings in {:.1}s",
                data.len(),
                started.elapsed().as_secs_f64()
            )
        }
        Ok(())
    })?;
    if inputs(&dir, &binary, seed, skip, pairs)? != run {
        return Err("benchmark inputs changed".into());
    }
    data.sort_unstable_by_key(|o| o.id);
    summarize(&run, &data, chart)
}

/// Linear interpolation from the origin, then a plateau to the full budget.
/// Keep measured dips: replacing them by a hull would reward noisy estimates.
fn auc(sizes: [u64; 3], elo: [f64; 3]) -> f64 {
    let mut area = 0.;
    let (mut x, mut y) = (0, 0.);
    for (size, rating) in sizes.into_iter().zip(elo) {
        area += (size - x) as f64 * (rating + y) * 0.5;
        (x, y) = (size, rating);
    }
    (area + (format::LIMIT - x) as f64 * y) / format::LIMIT as f64
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Estimate {
    pub value: f64,
    pub ci: Option<[f64; 2]>,
}
impl std::fmt::Display for Estimate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:+.2} Elo", self.value)?;
        match self.ci {
            Some([lo, hi]) => write!(f, " [{lo:+.2}, {hi:+.2}]"),
            None => write!(f, " (CI unavailable)"),
        }
    }
}

fn validate_sizes(sizes: [u64; 3]) -> Result<()> {
    if sizes[0] == 0 || sizes[0] >= sizes[1] || sizes[1] >= sizes[2] || sizes[2] > format::LIMIT {
        return Err("invalid tier sizes".into());
    }
    Ok(())
}

fn ratings(sum: [usize; 3], pairs: usize) -> [f64; 3] {
    sum.map(|n| elo(n as f64 / (4 * pairs) as f64))
}

fn estimate(sizes: [u64; 3], scores: &[[usize; 3]]) -> Result<[Estimate; 6]> {
    validate_sizes(sizes)?;
    bootstrap(scores, |sum| {
        let e = ratings(sum, scores.len());
        [e[0], e[1], e[2], auc(sizes, e), e[1] - e[0], e[2] - e[1]]
    })
}

// The same opening contributes twelve games. A change in compression can
// improve AUC even if every game result stays exactly the same.
fn comparison(run: &Run, data: &[Opening], old: &Run, rows: &[Opening]) -> Result<[Estimate; 4]> {
    if run.engine != old.engine
        || run.book != old.book
        || run.version != old.version
        || (run.seed, run.skip, run.pairs) != (old.seed, old.skip, old.pairs)
        || data.len() != rows.len()
        || data
            .iter()
            .zip(rows)
            .any(|(a, b)| start(&a.games[0][0]) != start(&b.games[0][0]))
    {
        return Err(
            "comparison requires identical openings, seed, book, engine and protocol".into(),
        );
    }
    validate_sizes(run.sizes)?;
    validate_sizes(old.sizes)?;
    let scores = data
        .iter()
        .zip(rows)
        .map(|(a, b)| {
            let [x, y, z] = a.scores();
            let [i, j, k] = b.scores();
            [x, y, z, i, j, k]
        })
        .collect::<Vec<_>>();
    bootstrap(&scores, |[x, y, z, i, j, k]| {
        let a = ratings([x, y, z], scores.len());
        let b = ratings([i, j, k], scores.len());
        [
            a[0] - b[0],
            a[1] - b[1],
            a[2] - b[2],
            auc(run.sizes, a) - auc(old.sizes, b),
        ]
    })
}

// Resample whole openings so AUC uncertainty includes covariance between
// tiers, colors and (when comparing two families) allocations.
fn bootstrap<const N: usize, const M: usize>(
    scores: &[[usize; N]],
    transform: impl Fn([usize; N]) -> [f64; M],
) -> Result<[Estimate; M]> {
    if scores.is_empty() {
        return Err("no opening scores".into());
    }
    let add = |sum: [usize; N], s: &[usize; N]| std::array::from_fn(|i| sum[i] + s[i]);
    let values = transform(scores.iter().fold([0; N], add));
    if !values.iter().all(|v| v.is_finite()) {
        return Err("all wins or all losses in a tier, use more openings to estimate Elo".into());
    }
    let mut rng = fastrand::Rng::with_seed(123);
    let mut draws: [Vec<_>; M] = std::array::from_fn(|_| Vec::with_capacity(10_000));
    for _ in 0..10_000 {
        let sum = scores.iter().fold([0; N], |acc, _| {
            add(acc, &scores[rng.usize(..scores.len())])
        });
        for (dist, v) in draws.iter_mut().zip(transform(sum)) {
            dist.push(v)
        }
    }
    Ok(std::array::from_fn(|i| {
        let d = &mut draws[i];
        d.sort_unstable_by(f64::total_cmp);
        let (lo, hi) = (d[250], d[9749]);
        let ci = (lo.is_finite() && hi.is_finite() && lo < hi && !d.iter().any(|x| x.is_nan()))
            .then_some([lo, hi]);
        Estimate {
            value: values[i],
            ci,
        }
    }))
}

fn summarize(run: &Run, data: &[Opening], chart: Option<&Path>) -> Result<()> {
    let scores: Vec<_> = data.iter().map(Opening::scores).collect();
    let estimates = estimate(run.sizes, &scores)?;
    println!(
        "{} paired openings per tier | seed {} | skip {} | paired 95% intervals by opening",
        run.pairs, run.seed, run.skip
    );
    for (i, name) in NAMES.iter().enumerate() {
        let mut wdl = [0; 3];
        let mut flags = [0; 2];
        for g in data.iter().flat_map(|o| &o.games[i]) {
            wdl[g.points] += 1;
            if let Some(side) = g.flagged {
                flags[side] += 1
            }
        }
        println!(
            "{name}: {} bytes | {} | W/D/L {}/{}/{} | timeouts raw {} assisted {}",
            run.sizes[i], estimates[i], wdl[2], wdl[1], wdl[0], flags[0], flags[1]
        );
    }
    println!(
        "Differences in Elo gain | medium − small {} | large − medium {}",
        estimates[4], estimates[5]
    );
    println!(
        "Normalized linear AUC (0–{} GB): {}",
        format::LIMIT_GB,
        estimates[3]
    );
    if let Some(path) = chart {
        let [small, medium, large, ..] = estimates;
        crate::charts::frontier(path, run.sizes, [small, medium, large], run.pairs)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_contiguous_matching_reports_can_be_pooled() -> Result<()> {
        let mut run = Run {
            version: cache::VERSION.into(),
            book: "book".into(),
            engine: "sf".into(),
            seed: 1,
            skip: 20,
            pairs: 1,
            sizes: [1, 2, 3],
            hashes: NAMES.map(str::to_string),
        };
        let mut game = Game {
            history: "position fen same moves a1a2".into(),
            points: 1,
            ..Default::default()
        };
        let mut row = Opening {
            id: 0,
            games: std::array::from_fn(|_| [game.clone(), game.clone()]),
        };
        let log = |o: &Opening| {
            format!(
                "{}\n{}\n",
                serde_json::to_string(&run).unwrap(),
                serde_json::to_string(o).unwrap()
            )
        };
        assert!(load(log(&row).as_bytes()).is_ok());
        game.history = "position fen other moves".into();
        row.games[1][0] = game;
        assert!(load(log(&row).as_bytes()).is_err());
        let mut next = run.clone();
        assert!(run.extend(&next).is_err());
        next.skip += 1;
        next.pairs = 3;
        next.hashes.swap(0, 1);
        assert!(run.extend(&next).is_err());
        next.hashes.swap(0, 1);
        run.extend(&next)?;
        assert_eq!((run.skip, run.pairs), (20, 4));
        Ok(())
    }

    #[test]
    fn linear_weights_include_unused_budget() {
        let sizes = [format::LIMIT / 20, format::LIMIT / 4, format::LIMIT];
        assert!(validate_sizes(sizes).is_ok());
        assert!(validate_sizes([sizes[0], sizes[1], sizes[2] + 1]).is_err());
        assert_eq!(auc(sizes, [1., 0., 0.]), 0.125);
        assert_eq!(auc(sizes, [0., 1., 0.]), 0.475);
        assert_eq!(auc(sizes, [0., 0., 1.]), 0.375);
        assert_eq!(
            auc([sizes[0], sizes[1], 9 * format::LIMIT / 20], [0., 0., 1.]),
            0.65
        );
        assert_eq!(auc(sizes, [0., -2., 0.]), -0.95);
    }

    #[test]
    fn compression_alone_can_improve_paired_auc() -> Result<()> {
        let run = Run {
            version: cache::VERSION.into(),
            book: "book".into(),
            engine: "sf".into(),
            seed: 4,
            skip: 0,
            pairs: 4,
            sizes: [format::LIMIT / 20, format::LIMIT / 4, format::LIMIT],
            hashes: NAMES.map(str::to_string),
        };
        let mut old = run.clone();
        old.sizes[0] = format::LIMIT / 10;
        let data: Vec<_> = (0..4)
            .map(|id| Opening {
                id,
                games: std::array::from_fn(|_| {
                    [1, usize::from(id > 0) + 1].map(|points| Game {
                        history: format!("position fen {id} moves"),
                        points,
                        ..Default::default()
                    })
                }),
            })
            .collect();
        let change = comparison(&run, &data, &old, &data)?;
        for tier in &change[..3] {
            assert_eq!(tier.value, 0.);
            assert!(tier.ci.is_none());
        }
        assert!((change[3].value - 0.025 * elo(11. / 16.)).abs() < 1e-8);
        assert!(change[3].ci.is_some());
        old.seed += 1;
        assert!(comparison(&run, &data, &old, &data).is_err());
        Ok(())
    }

    #[test]
    fn all_six_orders_occur_once() {
        let mut orders = std::collections::BTreeSet::new();
        for i in 0..6 {
            let mut tiers = order(i);
            orders.insert(tiers);
            tiers.sort();
            assert_eq!(tiers, [0, 1, 2]);
        }
        assert_eq!(orders.len(), 6);
    }

    #[test]
    fn paired_resampling_preserves_identical_tiers() {
        let sizes = [
            format::LIMIT / 20,
            format::LIMIT / 4,
            9 * format::LIMIT / 20,
        ];
        let e = estimate(sizes, &[[1; 3], [2; 3], [3; 3], [3; 3]]).unwrap();
        for i in 0..3 {
            assert_eq!(e[i].ci, e[0].ci);
            assert!((e[3].ci.unwrap()[0] - 0.975 * e[i].ci.unwrap()[0]).abs() < 1e-8);
        }
        assert_eq!(e[4].value, 0.);
        assert_eq!(e[5].value, 0.);
        assert!(estimate(sizes, &[[2; 3]]).unwrap()[3].ci.is_none());
        assert!(estimate(sizes, &[[4; 3]]).is_err());
    }
}
