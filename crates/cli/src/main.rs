mod benchmark;
mod book;
mod charts;
mod inspect;
mod positions;
mod speed;
mod tiers;
#[cfg(feature = "training")]
mod train;

use shakmaty::{CastlingMode, Chess, fen::Fen};
use std::{env, error::Error, fs, path::Path};
use tablebase_probe::{Tablebase, format};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn probe(mut args: &[String], default: &Path) -> Result<()> {
    const HELP: &str = "usage: tablebase-3 probe [--tier NAME | --tables FILE] [--dtz] <FEN>
WDL assumes a reset 50-move clock. DTZ is signed in plies and may be unavailable even for known WDL.";
    let mut distance = false;
    let mut table = default;
    while let Some(arg) = args.first() {
        match arg.as_str() {
            "--tables" => {
                table = Path::new(args.get(1).ok_or(HELP)?);
                args = &args[2..];
            }
            "--dtz" => {
                distance = true;
                args = &args[1..];
            }
            "-h" | "--help" => {
                println!("{HELP}");
                return Ok(());
            }
            _ => break,
        }
    }
    if args.is_empty() {
        return Err(HELP.into());
    }
    let pos: Chess = args
        .join(" ")
        .parse::<Fen>()?
        .into_position(CastlingMode::Standard)?;
    let tables = Tablebase::load(table)?;
    let wdl = tables.probe_wdl(&pos)?;
    if distance {
        match tables.probe_dtz(&pos) {
            Some(d) => println!("{wdl:?} (DTZ {d})"),
            None => println!("{wdl:?} (DTZ unavailable)"),
        }
    } else {
        println!("{wdl:?}");
    }
    Ok(())
}

fn publish(path: &Path, write: impl FnOnce(&Path) -> std::io::Result<()>) -> Result<()> {
    let temp = path.with_extension(format!("wdl.{}.tmp", std::process::id()));
    if let Err(err) = write(&temp).and_then(|_| fs::rename(&temp, path)) {
        let _ = fs::remove_file(&temp);
        return Err(err.into());
    }
    println!(
        "Wrote {} bytes to {}",
        path.metadata()?.len(),
        path.display()
    );
    Ok(())
}

const TARGET_HELP: &str =
    "usage: tablebase-3 generate --table NAME [--tables FILE] [--compression dense|packets | --model FILE]
       tablebase-3 verify --table NAME [--tables FILE]
Rebuild one stored class and missing dependencies, or compare every canonical
legal position. Full tables with DTZ use Bellman checks. WDL-only and partial
tables are regenerated, including unknowns. Defaults to the active archive in data/tablebase/.
A new --tables FILE starts with the slider tables. Use a release build.";

fn targeted(args: &[String], default: &Path, verify: bool) -> Result<()> {
    use tablebase_3::{Codec, Target};
    if matches!(args,[s] if s=="-h"||s=="--help") {
        println!("{TARGET_HELP}");
        return Ok(());
    }
    let mut name = None;
    let mut file = None;
    let mut codec = Codec::Auto;
    for pair in args.chunks(2) {
        let [flag, value] = pair else {
            return Err(TARGET_HELP.into());
        };
        match flag.as_str() {
            "--table" if name.is_none() => name = Some(value),
            "--tables" if file.is_none() => file = Some(Path::new(value)),
            "--model" if !verify && codec == Codec::Auto => codec = Codec::Model(Path::new(value)),
            "--compression" if !verify && codec == Codec::Auto => {
                codec = match value.as_str() {
                    "dense" => Codec::Dense,
                    "packets" => Codec::Packets,
                    _ => return Err(TARGET_HELP.into()),
                }
            }
            _ => return Err(TARGET_HELP.into()),
        }
    }
    let pieces = positions::material(name.ok_or(TARGET_HELP)?)?;
    let target = Target::from_pieces(&pieces)?;
    if verify {
        return Ok(target.verify(&Tablebase::load(file.unwrap_or(default))?)?);
    }
    let base = file.unwrap_or(default);
    let dir = base.parent().unwrap_or(Path::new("."));
    if !dir.as_os_str().is_empty() {
        fs::create_dir_all(dir)?;
    }
    if format::LAYERS
        .iter()
        .any(|name| base.file_name() == Some(name.as_ref()))
    {
        if base.file_name() != Some("large.wdl".as_ref()) {
            return Err("rebuild a class from large.wdl to keep the complete family".into());
        }
        return tiers::rebuild(dir, |_, out| {
            Ok(target.generate(base, out, codec, format::LIMIT)?)
        });
    }
    // Never put a five-piece class in the four-piece base when starting
    // from a smaller installation. An explicit archive is always updated in place.
    let destination = active_archive(dir, pieces.len().min(5));
    let path = file.unwrap_or(&destination);
    let budget = archive_budget(dir, path)?;
    publish(path, |out| target.generate(base, out, codec, budget))
}

fn archive_budget(dir: &Path, path: &Path) -> std::io::Result<u64> {
    let mut budget = format::LIMIT;
    for n in 3..=5 {
        let other = dir.join(format!("{n}man.wdl"));
        if other != path && other.try_exists()? {
            budget = budget.saturating_sub(other.metadata()?.len())
        }
    }
    Ok(budget)
}

fn generate(args: &[String], dir: &Path) -> Result<()> {
    const HELP: &str =
        "usage: tablebase-3 generate [--five | --six [--fresh]] [--jobs N] [--out DIR]
       tablebase-3 generate --tiers [--tables FILE] [--plan FILE] [--out DIR]
Generate through four pieces. --five rebuilds complete five-piece coverage
with selected distances. --six builds all three tiers with partial six-piece
coverage, reusing the five-piece base if available. Use --six --fresh to
rebuild every tier after a compression change. --tiers redistributes existing
records without solving. Each solver job can use around 2 GiB.
The default is up to four jobs. Use a release build.";
    let mut options = args.to_vec();
    let mut output = dir.to_owned();
    if let Some(i) = options.iter().position(|a| a == "--out") {
        output = options.get(i + 1).ok_or(HELP)?.into();
        options.drain(i..i + 2);
    }
    let fresh = if let Some(i) = options.iter().position(|a| a == "--fresh") {
        options.remove(i);
        if options.first().is_none_or(|a| a != "--six") {
            return Err("--fresh requires --six".into());
        }
        true
    } else {
        false
    };
    let dir = &output;
    let args = options.as_slice();
    let jobs = match args {
        [] => None,
        [opt] if opt == "--help" || opt == "-h" => {
            println!("{HELP}\n\n{TARGET_HELP}");
            return Ok(());
        }
        [opt] if matches!(opt.as_str(), "--five" | "--six") => Some(
            std::thread::available_parallelism()
                .map_or(1, usize::from)
                .min(4),
        ),
        [opt, flag, n] if matches!(opt.as_str(), "--five" | "--six") && flag == "--jobs" => {
            Some(n.parse()?)
        }
        _ => return Err(HELP.into()),
    };
    if jobs == Some(0) {
        return Err("jobs must be positive".into());
    }
    fs::create_dir_all(dir)?;
    let full = dir.join("large.wdl");
    let archive = dir.join("5man.wdl");
    if args.first().is_some_and(|s| s == "--six") {
        let jobs = jobs.unwrap();
        return tiers::rebuild(dir, |stage, out| {
            let base = if !fresh && full.is_file() {
                full
            } else if !fresh && archive.is_file() {
                archive
            } else {
                let four = stage.join("4man.wdl");
                let five = stage.join("5man.wdl");
                tablebase_3::generate_four().save(&four)?;
                tablebase_3::generate_five(&four, &five, jobs)?;
                five
            };
            Ok(tablebase_3::generate_six(&base, out, jobs, format::LIMIT)?)
        });
    }
    if dir.join("small.wdl").exists() {
        return Err("use --out DIR for standalone generation, or --six to build the family".into());
    }
    let base = dir.join("4man.wdl");
    publish(&base, |path| tablebase_3::generate_four().save(path))?;
    if let Some(jobs) = jobs {
        publish(&archive, |path| {
            tablebase_3::generate_five(&base, path, jobs)
        })?;
    }
    Ok(())
}

fn workspace_root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .unwrap()
}

fn active_archive(dir: &Path, minimum: usize) -> std::path::PathBuf {
    (minimum + 1..=5)
        .rev()
        .map(|n| dir.join(format!("{n}man.wdl")))
        .find(|p| p.is_file())
        .unwrap_or_else(|| dir.join(format!("{minimum}man.wdl")))
}

fn installed_archive(dir: &Path) -> std::path::PathBuf {
    format::LAYERS
        .iter()
        .rev()
        .map(|s| dir.join(s))
        .find(|p| p.is_file())
        .unwrap_or_else(|| active_archive(dir, 3))
}

fn main() -> Result<()> {
    const HELP: &str = "Usage: tablebase-3 <command> [options]

  prepare-book       Build the 12-piece Fishtest book
  generate           Solve tables (--six) or partition existing data (--tiers)
  verify             Verify a stored class (--table NAME)
  probe              Look up WDL or DTZ for a FEN
  coverage-charts    Regenerate the README WDL coverage charts
  inspect            Report per-class storage and compare archives
  analyze-benchmark  Diagnose conversions and time losses in saved games
  benchmark          Measure Elo in paired Stockfish games
  benchmark-frontier Measure all tiers and the normalized linear Elo AUC
  benchmark-speed    Time Stockfish traces or random probes
  train-nnue         Train a WDL network with mise run train-nnue

Use --tier small|medium|large instead of --tables FILE for read commands.
The default is the largest installed tier. Run benchmark --help for match options.";
    let dir = workspace_root().join("data/tablebase");
    let file = installed_archive(&dir);
    let mut args: Vec<_> = env::args().skip(1).collect();
    if args.first().is_some_and(|a| {
        matches!(
            a.as_str(),
            "probe"
                | "verify"
                | "inspect"
                | "benchmark"
                | "benchmark-speed"
                | "analyze-benchmark"
                | "coverage-charts"
        )
    }) && let Some(i) = args.iter().position(|a| a == "--tier")
    {
        if args
            .iter()
            .filter(|a| matches!(a.as_str(), "--tier" | "--tables"))
            .count()
            != 1
        {
            return Err("select only one --tier or --tables".into());
        }
        let path = tiers::path(&dir, args.get(i + 1).ok_or("missing tier name")?)?;
        args[i] = "--tables".to_owned();
        args[i + 1] = path.to_str().ok_or("non-UTF8 table path")?.to_owned();
    }
    match args.as_slice() {
        #[cfg(feature = "training")]
        [cmd, rest @ ..] if cmd == "train-nnue" => train::run(rest, &file),
        #[cfg(not(feature = "training"))]
        [cmd, ..] if cmd == "train-nnue" => {
            Err("run mise run train-nnue --table NAME or build with --features training".into())
        }
        [cmd, rest @ ..] if cmd == "prepare-book" => book::run(rest),
        [cmd, flag, rest @ ..] if cmd == "generate" && flag == "--tiers" => {
            tiers::run(rest, &file, &dir)
        }
        [cmd, rest @ ..] if cmd == "verify" => targeted(rest, &file, true),
        [cmd, rest @ ..] if cmd == "generate" && rest.iter().any(|a| a == "--table") => {
            targeted(rest, &file, false)
        }
        [cmd, rest @ ..] if cmd == "generate" => generate(rest, &dir),
        [cmd, rest @ ..] if cmd == "probe" => probe(rest, &file),
        [cmd, rest @ ..] if cmd == "coverage-charts" => charts::run(rest, &file),
        [cmd, rest @ ..] if cmd == "inspect" => inspect::run(rest, &file),
        [cmd, rest @ ..] if cmd == "analyze-benchmark" => benchmark::analysis::run(rest, &file),
        [cmd, rest @ ..] if cmd == "benchmark-frontier" => benchmark::frontier::run(rest),
        [cmd, rest @ ..] if cmd == "benchmark" => benchmark::run(rest, &file),
        [cmd, rest @ ..] if cmd == "benchmark-speed" => speed::run(rest, &file),
        [cmd] if cmd == "-h" || cmd == "--help" => {
            println!("{HELP}");
            Ok(())
        }
        _ => Err(HELP.into()),
    }
}
