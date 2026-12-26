mod elo;
mod positions;
mod speed;

use shakmaty::{CastlingMode, Chess, fen::Fen};
use std::{env, error::Error, fs, path::Path};
use tablebase_probe::Tablebase;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn probe(mut args: &[String], default: &Path) -> Result<()> {
    const HELP: &str = "usage: tablebase-3 probe [--tables FILE] [--dtz] <FEN>
WDL assumes a reset 50-move clock. DTZ is signed in plies and is unavailable in older WDL-only files.";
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

fn generate(dir: &Path) -> Result<()> {
    let tb = tablebase_3::generate_four();
    fs::create_dir_all(dir)?;
    let path = dir.join("4man.wdl");
    let temp = path.with_extension(format!("wdl.{}.tmp", std::process::id()));
    if let Err(err) = tb.save(&temp).and_then(|_| fs::rename(&temp, &path)) {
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

fn workspace_root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .unwrap()
}

fn main() -> Result<()> {
    const HELP: &str = "Usage: tablebase-3 <command> [options]

  generate           Generate native tables in data/
  probe              Look up WDL or DTZ for a FEN
  benchmark          Measure Elo in paired Stockfish games
  benchmark-speed    Measure random WDL or DTZ probe throughput

Run tablebase-3 benchmark --help for match options.";
    let dir = workspace_root().join("data");
    let file = if dir.join("4man.wdl").exists() {
        dir.join("4man.wdl")
    } else {
        dir.join("3man.wdl")
    };
    let args: Vec<_> = env::args().skip(1).collect();
    match args.as_slice() {
        [cmd] if cmd == "generate" => generate(&dir),
        [cmd, rest @ ..] if cmd == "probe" => probe(rest, &file),
        [cmd, rest @ ..] if cmd == "benchmark" => elo::run(rest, &file),
        [cmd, rest @ ..] if cmd == "benchmark-speed" => speed::run(rest, &file),
        [cmd] if cmd == "-h" || cmd == "--help" => {
            println!("{HELP}");
            Ok(())
        }
        _ => Err(HELP.into()),
    }
}
