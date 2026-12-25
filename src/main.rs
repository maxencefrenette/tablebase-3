use shakmaty::{CastlingMode, Chess, fen::Fen};
use std::{env, error::Error, fs, path::Path};
use tablebase_3::Tablebase;

fn main() -> Result<(), Box<dyn Error>> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data");
    let path = dir.join("4man.wdl");
    let args: Vec<_> = env::args().skip(1).collect();
    match args.as_slice() {
        [cmd] if cmd == "generate" => {
            let tb = Tablebase::generate_four();
            fs::create_dir_all(dir)?;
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
            let path = if path.exists() {
                path
            } else {
                dir.join("3man.wdl")
            };
            println!("{:?}", Tablebase::load(path)?.probe(&pos)?);
        }
        _ => return Err("usage: tablebase-3 generate | probe <FEN>".into()),
    }
    Ok(())
}
