//! The axis uses the same decimal byte budget as AUC.

use crate::{Result, benchmark::frontier::Estimate, tiers::NAMES};
use std::{fmt::Write, fs, path::Path};
use tablebase_probe::format::LIMIT;

const BLUE: &str = "#1f77b4";

fn ticks(points: &[Estimate]) -> (i32, i32, f64) {
    let (mut lo, mut hi) = (0_f64, 0_f64);
    for p in points {
        let [a, b] = p.ci.unwrap_or([p.value; 2]);
        lo = lo.min(a).min(p.value);
        hi = hi.max(b).max(p.value);
    }
    let target = ((hi - lo) / 5.).max(0.1);
    let unit = 10_f64.powf(target.log10().floor());
    let step = [1., 2., 5., 10.]
        .into_iter()
        .map(|n| n * unit)
        .find(|&v| v >= target)
        .unwrap();
    (
        (lo / step).floor().min(-1.) as i32,
        (hi / step).ceil().max(1.) as i32,
        step,
    )
}

pub fn render(path: &Path, sizes: [u64; 3], estimates: [Estimate; 4], pairs: usize) -> Result<()> {
    let (low, high, step) = ticks(&estimates[..3]);
    let x = |bytes: u64| 72. + 824. * bytes as f64 / LIMIT as f64;
    let y = |elo: f64| 76. + 238. * (f64::from(high) - elo / step) / f64::from(high - low);
    let zero = y(0.);
    let mut s = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="940" height="450" viewBox="0 0 940 450" role="img">
<title>Estimated endgame Elo gain over raw Stockfish by storage · {pairs} color-reversed opening pairs per tier</title>
<rect width="940" height="450" fill="white"/>
<g font-family="system-ui, sans-serif" font-size="14" fill="#171717">
<text x="24" y="34" font-size="25" font-family="Georgia, serif">Endgame Elo gain over raw Stockfish</text>
<text x="896" y="33" text-anchor="end">{pairs} pairs per tier · 95% bootstrap intervals</text>
"##
    );
    for i in low..=high {
        let tick = step * f64::from(i);
        let at = y(tick);
        let grid = if i == 0 { "#333333" } else { "#cccccc" };
        let label = if step < 1. {
            format!("{tick:.1}")
        } else {
            format!("{tick:.0}")
        };
        writeln!(s,r#"<path d="M72 {at:.2}H896" stroke="{grid}"/><text x="57" y="{:.2}" text-anchor="end">{label}</text>"#,at+5.).unwrap();
    }
    for mb in (0..=1000).step_by(200) {
        let at = x(mb * 1_000_000);
        writeln!(s,r##"<path d="M{at:.2} 314v5" stroke="#171717"/><text x="{at:.2}" y="339" text-anchor="middle">{mb}</text>"##).unwrap();
    }
    writeln!(s,r##"<text x="484" y="364" text-anchor="middle" font-weight="600">Cumulative storage (MB)</text>"##).unwrap();
    let mut curve = format!("M72 {zero:.2}");
    for (bytes, p) in sizes.into_iter().zip(estimates) {
        write!(curve, " L{:.2} {:.2}", x(bytes), y(p.value)).unwrap();
    }
    writeln!(
        s,
        r##"<path d="{curve} H896" fill="none" stroke="{BLUE}" stroke-width="2"/>
<circle cx="72" cy="{zero:.2}" r="4" fill="{BLUE}"/>"##
    )
    .unwrap();
    for (i, p) in estimates.iter().enumerate() {
        let center = 119 + 234 * i;
        let label = if i < 3 {
            let at = x(sizes[i]);
            if let Some([lo, hi]) = p.ci {
                let (a, b) = (y(lo), y(hi));
                writeln!(s,r##"<path d="M{at:.2} {a:.2}V{b:.2}m-8 0h16 M{at:.2} {a:.2}m-8 0h16" fill="none" stroke="{BLUE}" stroke-width="1.6"/>"##).unwrap();
            }
            writeln!(
                s,
                r##"<circle cx="{at:.2}" cy="{:.2}" r="7" fill="{BLUE}" stroke="white"/>"##,
                y(p.value)
            )
            .unwrap();
            format!("{} · {:.1} MB", NAMES[i], sizes[i] as f64 / 1e6)
        } else {
            "Normalized AUC".to_owned()
        };
        let interval = p.ci.map_or("CI unavailable".into(), |[lo, hi]| {
            format!("[{lo:+.1}, {hi:+.1}]")
        });
        writeln!(
            s,
            r#"<g text-anchor="middle"><text x="{center}" y="400" font-weight="600">{label}</text>
<text x="{center}" y="425">{:+.2} Elo  {interval}</text></g>"#,
            p.value
        )
        .unwrap();
    }
    s.push_str("</g>\n</svg>\n");
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?
    }
    fs::write(path, s)?;
    Ok(())
}
