mod benchmark;
mod charts;
mod inspect;
mod positions;
mod speed;

use shakmaty::{CastlingMode, Chess, fen::Fen};
use std::{env, error::Error, fs, path::Path};
use tablebase_probe::Tablebase;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn probe(mut args: &[String], default: &Path) -> Result<()> {
    const HELP: &str = "usage: tablebase-3 probe [--tables FILE] [--dtz] <FEN>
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
    "usage: tablebase-3 generate --table NAME [--tables FILE] [--compression dense|packets]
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
    // Never put a five-piece class in the four-piece base when starting
    // from a smaller installation. An explicit archive is always updated in place.
    let destination = active_archive(dir, pieces.len().min(5));
    let path = file.unwrap_or(&destination);
    let budget = archive_budget(dir, path)?;
    publish(path, |out| target.generate(base, out, codec, budget))
}

fn archive_budget(dir: &Path, path: &Path) -> std::io::Result<u64> {
    let mut budget = 1_000_000_000u64;
    for n in 3..=5 {
        let other = dir.join(format!("{n}man.wdl"));
        if other != path && other.try_exists()? {
            budget = budget.saturating_sub(other.metadata()?.len())
        }
    }
    Ok(budget)
}

fn generate(args: &[String], dir: &Path) -> Result<()> {
    const HELP: &str = "usage: tablebase-3 generate [--five | --six] [--jobs N]
Generate through four pieces. --five rebuilds complete five-piece coverage
with selected distances. --six adds partial six-piece WDL and DTZ records
to data/tablebase/5man.wdl, generating the five-piece base first if absent. Each job
can use around 2 GiB.
The default is up to four jobs. Use a release build.";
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
    let six = args.first().is_some_and(|s| s == "--six");
    let base = dir.join("4man.wdl");
    let archive = dir.join("5man.wdl");
    if !six || !archive.try_exists()? {
        publish(&base, |path| tablebase_3::generate_four().save(path))?;
        if let Some(jobs) = jobs {
            publish(&archive, |path| {
                tablebase_3::generate_five(&base, path, jobs)
            })?;
        }
    }
    // Keep a single self-contained archive. Its filename denotes the
    // highest complete layer. A failed extension leaves the base intact.
    if six && let Some(jobs) = jobs {
        let budget = archive_budget(dir, &archive)?;
        publish(&archive, |path| {
            tablebase_3::generate_six(&archive, path, jobs, budget)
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

fn main() -> Result<()> {
    const HELP: &str = "Usage: tablebase-3 <command> [options]

  generate           Generate native tables in data/tablebase/ (see --five and --six)
  verify             Verify a stored class (--table NAME)
  probe              Look up WDL or DTZ for a FEN
  coverage-charts    Regenerate the README WDL coverage charts
  inspect            Report per-class storage and compare archives
  analyze-benchmark  Diagnose conversions and time losses in saved games
  benchmark          Measure Elo in paired Stockfish games
  benchmark-speed    Time Stockfish traces or random probes

Run tablebase-3 benchmark --help for match options.";
    let dir = workspace_root().join("data/tablebase");
    let file = active_archive(&dir, 3);
    let args: Vec<_> = env::args().skip(1).collect();
    match args.as_slice() {
        [cmd, rest @ ..] if cmd == "verify" => targeted(rest, &file, true),
        [cmd, rest @ ..] if cmd == "generate" && rest.iter().any(|a| a == "--table") => {
            targeted(rest, &file, false)
        }
        [cmd, rest @ ..] if cmd == "generate" => generate(rest, &dir),
        [cmd, rest @ ..] if cmd == "probe" => probe(rest, &file),
        [cmd, rest @ ..] if cmd == "coverage-charts" => charts::run(rest, &file),
        [cmd, rest @ ..] if cmd == "inspect" => inspect::run(rest, &file),
        [cmd, rest @ ..] if cmd == "analyze-benchmark" => benchmark::analysis::run(rest, &file),
        [cmd, rest @ ..] if cmd == "benchmark" => benchmark::run(rest, &file),
        [cmd, rest @ ..] if cmd == "benchmark-speed" => speed::run(rest, &file),
        [cmd] if cmd == "-h" || cmd == "--help" => {
            println!("{HELP}");
            Ok(())
        }
        _ => Err(HELP.into()),
    }
}
