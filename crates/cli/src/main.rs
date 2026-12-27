mod benchmark;
mod positions;
mod speed;

use shakmaty::{CastlingMode, Chess, fen::Fen};
use std::{env, error::Error, fs, path::Path};
use tablebase_probe::Tablebase;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn probe(mut args: &[String], default: &Path) -> Result<()> {
    const HELP: &str = "usage: tablebase-3 probe [--tables FILE] [--dtz] <FEN>
WDL assumes a reset 50-move clock. DTZ is signed in plies and is unavailable in WDL-only classes.";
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

fn generate(args: &[String], dir: &Path) -> Result<()> {
    const HELP: &str = "usage: tablebase-3 generate [--five [--jobs N]]
Generate through four pieces. Add --five for all five-piece endings with
selected distances. Each generation job can use around 2 GiB.
The default is up to four jobs. Use a release build.";
    let jobs = match args {
        [] => None,
        [opt] if opt == "--help" || opt == "-h" => {
            println!("{HELP}");
            return Ok(());
        }
        [opt] if opt == "--five" => Some(
            std::thread::available_parallelism()
                .map_or(1, usize::from)
                .min(4),
        ),
        [opt, flag, n] if opt == "--five" && flag == "--jobs" => Some(n.parse()?),
        _ => return Err(HELP.into()),
    };
    if jobs == Some(0) {
        return Err("jobs must be positive".into());
    }
    fs::create_dir_all(dir)?;
    let base = dir.join("4man.wdl");
    publish(&base, |path| tablebase_3::generate_four().save(path))?;
    if let Some(jobs) = jobs {
        publish(&dir.join("5man.wdl"), |path| {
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

fn main() -> Result<()> {
    const HELP: &str = "Usage: tablebase-3 <command> [options]

  generate           Generate native tables in data/ (add --five for five pieces)
  probe              Look up WDL or DTZ for a FEN
  benchmark          Measure Elo in paired Stockfish games
  benchmark-speed    Measure random WDL or DTZ probe throughput

Run tablebase-3 benchmark --help for match options.";
    let dir = workspace_root().join("data");
    let file = if dir.join("5man.wdl").exists() {
        dir.join("5man.wdl")
    } else if dir.join("4man.wdl").exists() {
        dir.join("4man.wdl")
    } else {
        dir.join("3man.wdl")
    };
    let args: Vec<_> = env::args().skip(1).collect();
    match args.as_slice() {
        [cmd, rest @ ..] if cmd == "generate" => generate(rest, &dir),
        [cmd, rest @ ..] if cmd == "probe" => probe(rest, &file),
        [cmd, rest @ ..] if cmd == "benchmark" => benchmark::run(rest, &file),
        [cmd, rest @ ..] if cmd == "benchmark-speed" => speed::run(rest, &file),
        [cmd] if cmd == "-h" || cmd == "--help" => {
            println!("{HELP}");
            Ok(())
        }
        _ => Err(HELP.into()),
    }
}
