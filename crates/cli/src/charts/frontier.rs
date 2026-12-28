//! The axis uses the same decimal byte budget as AUC.

use crate::{Result, benchmark::frontier::Estimate};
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
    // Include raw Stockfish at zero. Leave room below it only when an
    // estimate or interval reaches there, or the plot would have no span.
    if lo == hi {
        return (-1, 1, 1.);
    }
    let target = ((hi - lo) / 6.).max(0.1);
    let unit = 10_f64.powf(target.log10().floor());
    let step = [1., 2., 5., 10.]
        .into_iter()
        .map(|n| n * unit)
        .find(|&v| v >= target)
        .unwrap();
    ((lo / step).floor() as i32, (hi / step).ceil() as i32, step)
}

pub fn render(path: &Path, sizes: [u64; 3], estimates: [Estimate; 3], pairs: usize) -> Result<()> {
    let (low, high, step) = ticks(&estimates);
    let x = |bytes: u64| 72. + 824. * bytes as f64 / LIMIT as f64;
    let y = |elo: f64| 76. + 238. * (f64::from(high) - elo / step) / f64::from(high - low);
    let zero = y(0.);
    let mut s = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="940" height="384" viewBox="0 0 940 384" role="img">
<title>Estimated endgame Elo gain over raw Stockfish by storage · {pairs} color-reversed opening pairs per tier</title>
<rect width="940" height="384" fill="white"/>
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
    let max_mb = LIMIT / 1_000_000;
    for mb in (0..=max_mb).step_by((max_mb / 5) as usize) {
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
    for (bytes, p) in sizes.into_iter().zip(estimates) {
        let at = x(bytes);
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
    }
    s.push_str("</g>\n</svg>\n");
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?
    }
    fs::write(path, s)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scale_includes_zero_and_both_ends_of_each_interval() {
        let bounds = |value, ci| {
            let (lo, hi, step) = ticks(&[Estimate { value, ci }]);
            (f64::from(lo) * step, f64::from(hi) * step)
        };
        assert_eq!(bounds(23., Some([19., 27.])), (0., 30.));
        assert_eq!(bounds(-23., Some([-27., -19.])), (-30., 0.));
        assert_eq!(bounds(2., Some([-3., 7.])), (-4., 8.));
        let (lo, hi) = bounds(0., None);
        assert!(lo < 0. && hi > 0.);
    }
}
