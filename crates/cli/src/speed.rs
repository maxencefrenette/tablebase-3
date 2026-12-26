//! Random probe throughput, excluding position generation.
use crate::positions::{material, sample};
use fastrand::Rng;
use std::{
    error::Error,
    hint::black_box,
    path::Path,
    time::{Duration, Instant},
};
use tablebase_probe::Tablebase;

const HELP: &str = "usage: tablebase-3 benchmark-speed [--table KQvKR] [--probes N]
    [--dtz] [--tables FILE]
Sample all native material classes uniformly or choose one with --table.
Defaults to 1,000,000 probes. Loading and position generation are excluded.
Use benchmark --help for Stockfish matches.";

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
