//! Compare readers with identical Stockfish bitboards. Input preparation,
//! matching and verification happen outside the timed loops.
use crate::{
    Result,
    benchmark::queries::{self, Input},
    positions::{material, sample},
};
use std::{hint::black_box, path::Path, time::Instant};
use tablebase_probe::Tablebase;

const HELP: &str =
    "usage: tablebase-3 benchmark-speed [--trace stockfish | --random] [--table NAME]
       [--dtz] [--tier NAME | --tables FILE] [--baseline-tables FILE] [--probes N]
Default: capture ordered Stockfish calls from up to eight book games, or 128
sampled roots with --table. Searches use 10 ms per move. --probes caps the
trace at N calls (default one million). Replay the same calls on both readers.
Each pass starts with empty answer caches and keeps decoded packets warm.
--random samples N independent legal boards. Loading and capture are excluded.";

fn measure(tb: &Tablebase, batch: &[Input], dtz: bool) -> f64 {
    let start = Instant::now();
    for &q in batch {
        black_box(q.probe(tb, dtz));
    }
    start.elapsed().as_secs_f64() * 1e9
}

pub fn run(args: &[String], default: &Path) -> Result<()> {
    let (mut table, mut path, mut baseline, mut dtz, mut count, mut mode) =
        (None, default, None, false, 1_000_000usize, None);
    let mut args = args.iter();
    while let Some(a) = args.next() {
        match a.as_str() {
            "--help" | "-h" => {
                println!("{HELP}");
                return Ok(());
            }
            "--table" => table = Some(material(args.next().ok_or(HELP)?)?),
            "--tables" => path = Path::new(args.next().ok_or(HELP)?),
            "--baseline-tables" => baseline = Some(Path::new(args.next().ok_or(HELP)?)),
            "--probes" => count = args.next().ok_or(HELP)?.parse()?,
            "--dtz" => dtz = true,
            "--random" if mode.is_none() => mode = Some(false),
            "--trace" if mode.is_none() && args.next().map(String::as_str) == Some("stockfish") => {
                mode = Some(true)
            }
            _ => return Err(HELP.into()),
        }
    }
    if count == 0 {
        return Err("--probes must be positive".into());
    }
    let tb = Tablebase::load(path)?;
    let old = baseline.map(Tablebase::load).transpose()?;
    if table.as_ref().is_some_and(|t| t.len() > tb.max_pieces()) {
        return Err("table exceeds the archive's piece count".into());
    }
    let trace = mode.unwrap_or(true);
    let mut rng = fastrand::Rng::with_seed(42);
    let mut inputs = if trace {
        if count > 1_000_000 {
            return Err("trace limit is one million calls".into());
        }
        queries::capture(path, table.as_deref(), dtz, count)?
    } else {
        Vec::new()
    };
    let classes = table.map_or_else(|| tb.material_classes(), |t| vec![t]);
    let n = if trace { inputs.len() } else { count };
    let (mut hits, mut prev_hits, mut differences, mut conflicts) =
        (0usize, 0usize, 0usize, 0usize);
    let mut times = [[0.; 5]; 2];
    let mut done = 0;
    while done < n {
        if !trace {
            inputs.clear();
            for _ in 0..(n - done).min(16384) {
                let p = &classes[rng.usize(..classes.len())];
                inputs.push(Input::from_pos(&sample(&mut rng, p)));
            }
        }
        for &q in &inputs {
            let v = q.probe(&tb, dtz);
            hits += usize::from(v.is_some());
            if let Some(base) = &old {
                let w = q.probe(base, dtz);
                prev_hits += usize::from(w.is_some());
                differences += usize::from(w != v);
                conflicts += usize::from(w.is_some() && v.is_some() && w != v);
            }
        }
        let [cur, prev] = &mut times;
        for (pass, (a, b)) in cur.iter_mut().zip(prev).enumerate() {
            // Reuse within a search is real. Reuse from the verification
            // loop or a previous pass over the same positions is not.
            tb.clear_memos();
            if let Some(base) = &old {
                base.clear_memos();
            }
            let elapsed = [a, b];
            for (i, block) in inputs.chunks(2048).enumerate() {
                let first = (pass + i) % 2;
                for j in [first, 1 - first] {
                    if let Some(t) = [Some(&tb), old.as_ref()][j] {
                        *elapsed[j] += measure(t, block, dtz);
                    }
                }
            }
        }
        done += inputs.len();
    }
    let [cur, prev] = times.map(|mut a| {
        a.sort_by(f64::total_cmp);
        a[2] / n as f64
    });
    println!(
        "{} | {} | {n} probes | {hits} hits | median of 5 passes (answer caches reset) {cur:.1} ns/probe | {:.2} M probes/s",
        if trace { "Stockfish" } else { "random" },
        if dtz { "DTZ" } else { "WDL" },
        1000. / cur
    );
    if old.is_some() {
        println!(
            "Baseline {prev_hits} hits | {prev:.1} ns/probe | time change {:+.2}% | {differences} changed answers including misses | {conflicts} conflicting known answers",
            100. * (cur / prev - 1.)
        );
    }
    Ok(())
}
