use fastrand::Rng;
use shakmaty::{
    CastlingMode, Chess,
    Color::{Black, White},
    Piece,
    Role::{self, King},
    Setup, Square,
};
use std::{
    error::Error,
    hint::black_box,
    path::Path,
    time::{Duration, Instant},
};
use tablebase_probe::Tablebase;

const HELP: &str = "usage: tablebase-3 benchmark [--table KQvKR] [--probes N]
    [--dtz] [--tables FILE]
Sample all native material classes uniformly or choose one with --table.
Defaults to 1,000,000 probes. Loading and position generation are excluded.
Use benchmark elo --help for Stockfish matches.";

fn material(name: &str) -> Result<Vec<Piece>, &'static str> {
    let invalid = "expected a table like KQvKR, KBNvK or KPvK (up to four pieces)";
    let name = name.to_ascii_uppercase();
    let (white, black) = name.split_once('V').ok_or(invalid)?;
    if name.len() > 5 {
        return Err(invalid);
    }
    let mut pieces = Vec::new();
    for (side, color) in [(white, White), (black, Black)] {
        pieces.push(King.of(color));
        for c in side.strip_prefix('K').ok_or(invalid)?.chars() {
            let role = Role::from_char(c).filter(|&r| r != King).ok_or(invalid)?;
            pieces.push(role.of(color));
        }
    }
    Ok(pieces)
}

pub(super) fn sample(rng: &mut Rng, pieces: &[Piece]) -> Chess {
    'retry: loop {
        let mut setup = Setup::empty();
        setup.turn = if rng.bool() { White } else { Black };
        for &piece in pieces {
            let square = Square::new(rng.u32(0..64));
            if setup.board.occupied().contains(square) {
                continue 'retry;
            }
            setup.board.set_piece_at(square, piece);
        }
        if let Ok(pos) = setup.position(CastlingMode::Standard) {
            return pos;
        }
    }
}

pub fn run(args: &[String], default: &Path) -> Result<(), Box<dyn Error>> {
    let mut table = None;
    let mut path = default;
    let mut distance = false;
    let mut count = 1_000_000usize;
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--help" | "-h" => {
                println!("{HELP}");
                return Ok(());
            }
            "--dtz" => distance = true,
            "--tables" => path = Path::new(args.next().ok_or(HELP)?),
            "--table" => table = Some(args.next().ok_or(HELP)?.as_str()),
            "--probes" => count = args.next().ok_or(HELP)?.parse()?,
            _ => return Err(HELP.into()),
        }
    }
    if count == 0 {
        return Err("--probes must be positive".into());
    }
    let filter = table.map(material).transpose()?;
    let tb = Tablebase::load(path)?;
    let mut classes = tb.material_classes();
    if let Some(pieces) = filter {
        if pieces.len() > tb.max_pieces() {
            return Err(
                format!("loaded tablebase covers at most {} pieces", tb.max_pieces()).into(),
            );
        }
        classes = vec![pieces];
    }

    // Repeatable input stream, bounded memory even for long runs.
    let mut rng = Rng::with_seed(42);
    let mut batch = Vec::with_capacity(16384);
    let mut elapsed = Duration::ZERO;
    let mut remaining = count;
    let mut hits = 0;
    while remaining > 0 {
        batch.clear();
        for _ in 0..remaining.min(batch.capacity()) {
            let pieces = &classes[rng.usize(..classes.len())];
            batch.push(sample(&mut rng, pieces));
        }
        remaining -= batch.len();
        let start = Instant::now();
        for pos in &batch {
            hits += usize::from(if distance {
                black_box(tb.probe_dtz(pos)).is_some()
            } else {
                black_box(tb.probe_wdl(pos)).is_ok()
            });
        }
        elapsed += start.elapsed();
    }
    let seconds = elapsed.as_secs_f64();
    println!(
        "{} | {} | {count} probes | {hits} hits | {:.3} ms | {:.1} ns/probe | {:.2} M probes/s",
        table.unwrap_or("native tables"),
        if distance { "DTZ" } else { "WDL" },
        seconds * 1e3,
        seconds * 1e9 / count as f64,
        count as f64 / seconds / 1e6
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use shakmaty::{Position, Role::*};

    #[test]
    fn table_filter() {
        assert_eq!(
            material("kqVkr").unwrap(),
            [
                King.of(White),
                Queen.of(White),
                King.of(Black),
                Rook.of(Black)
            ]
        );
        for invalid in ["", "Kv", "QvK", "KKvK", "KXvK", "KRPvKR", "KvKvK"] {
            assert!(material(invalid).is_err(), "{invalid}");
        }
    }

    #[test]
    fn random_positions_keep_material() {
        let mut rng = Rng::with_seed(42);
        for table in ["KvK", "KvKP", "KNNvK", "KPvKP", "KQvKR"] {
            let pieces = material(table).unwrap();
            for _ in 0..100 {
                let pos = sample(&mut rng, &pieces);
                let mut expected = pieces.clone();
                for sq in pos.board().occupied() {
                    let piece = pos.board().piece_at(sq).unwrap();
                    expected.swap_remove(expected.iter().position(|&p| p == piece).unwrap());
                }
                assert!(expected.is_empty());
            }
        }
    }
}
