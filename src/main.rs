mod benchmark;
mod elo;

use shakmaty::{CastlingMode, Chess, fen::Fen};
use std::{env, error::Error, fs, path::Path};
use tablebase_3::Tablebase;

fn main() -> Result<(), Box<dyn Error>> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data");
    let path = dir.join("4man.wdl");
    let load = || {
        Tablebase::load(if path.exists() {
            path.clone()
        } else {
            dir.join("3man.wdl")
        })
    };
    let args: Vec<_> = env::args().skip(1).collect();
    match args.as_slice() {
        [cmd] if cmd == "generate" => {
            let tb = tablebase_3::generate_four();
            fs::create_dir_all(&dir)?;
            tb.save(&path)?;
            println!(
                "Wrote {} bytes to {}",
                path.metadata()?.len(),
                path.display()
            );
        }
        [cmd, fen @ ..] if cmd == "probe" && !fen.is_empty() => {
            let pos: Chess = fen
                .join(" ")
                .parse::<Fen>()?
                .into_position(CastlingMode::Standard)?;
            println!("{:?}", load()?.probe(&pos)?);
        }
        [cmd, mode, rest @ ..] if cmd == "benchmark" && mode == "elo" => elo::run(rest, &path)?,
        [cmd, rest @ ..] if cmd == "benchmark" => benchmark::run(rest, load)?,
        _ => return Err(
            "usage: tablebase-3 generate | probe <FEN> | benchmark [--table KQvKR] [--probes N] | benchmark elo --help"
                .into(),
        ),
    }
    Ok(())
}
