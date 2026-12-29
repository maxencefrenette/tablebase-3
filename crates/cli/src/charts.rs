//! Estimate WDL coverage without walking the archive's position space.
use crate::{Result, tiers::NAMES, workspace_root};

use shakmaty::{CastlingMode, Chess, Color, Piece, Role::Pawn, Setup, Square};
use std::{fmt::Write, fs, path::Path};
use tablebase_probe::{Tablebase, format, material::Material};

mod frontier;
pub use frontier::render as frontier;

// Three stops of Viridis for stacked coverage.
const COLORS: [&str; 3] = ["#440154", "#21918c", "#fde725"];

#[derive(Default, Clone, Copy)]
struct Coverage {
    covered: [f64; 3],
    total: f64,
}

// Place pawns first on ranks 2–7, then all remaining pieces including kings.
// Divide out permutations of identical men. Color-reversed classes share an
// archive key, but count as separate boards unless the material is symmetric.
fn placements<const N: usize>(m: Material<N>) -> u64 {
    let pieces = m.pieces();
    let symmetric = pieces.iter().all(|p| {
        let count = |piece| pieces.iter().filter(|&&q| q == piece).count();
        count(*p) == count(p.role.of(!p.color))
    });
    let mut n = if symmetric { 2 } else { 4 }; // both turns
    for (i, &piece) in pieces.iter().enumerate() {
        let squares = if piece.role == Pawn { 48 } else { 64 };
        let copies = pieces[..=i].iter().filter(|&&p| p == piece).count();
        n = n * (squares - i) as u64 / copies as u64;
    }
    n * (64 - N) as u64 * (63 - N) as u64
}

// One trial, without retrying rejected boards. The legal fraction corrects
// the theoretical placement count for checks and adjacent kings.
fn trial(rng: &mut fastrand::Rng, pieces: &[Piece]) -> Option<Chess> {
    let mut setup = Setup::empty();
    setup.turn = if rng.bool() {
        Color::White
    } else {
        Color::Black
    };
    for &p in pieces {
        loop {
            let s = Square::new(if p.role == Pawn {
                rng.u32(8..56)
            } else {
                rng.u32(0..64)
            });
            if !setup.board.occupied().contains(s) {
                setup.board.set_piece_at(s, p);
                break;
            }
        }
    }
    setup.position(CastlingMode::Standard).ok()
}

fn estimate<const N: usize>(tiers: &[Tablebase]) -> Coverage {
    let mut result = Coverage::default();
    for m in Material::<N>::classes() {
        let first = tiers.iter().position(|tb| tb.has_dtz(m.key()).is_some());
        let loaded = first.is_some();
        let mut pieces = m.with_kings();
        pieces.rotate_left(2);
        let mut rng = fastrand::Rng::with_seed(m.key() as u64);
        // Keep the denominator independent of which classes are loaded.
        const BASE: u32 = 4096;
        let samples = if N == 4 && loaded { 65_536 } else { BASE };
        let mut valid = 0;
        let mut known = [0u32; 3];
        for i in 0..samples {
            if let Some(pos) = trial(&mut rng, &pieces) {
                valid += u32::from(i < BASE);
                // Smaller classes are complete. Six-man slices can return
                // Unknown even on a pawn placement present in the archive.
                if let Some(first) = first {
                    for (i, tb) in tiers.iter().enumerate().skip(first) {
                        if N < 4 || tb.probe_wdl(&pos).is_ok() {
                            known[i] += 1;
                            break;
                        }
                    }
                }
            }
        }
        let weight = placements(m) as f64;
        result.total += weight * f64::from(valid) / f64::from(BASE);
        // Later layers can add coverage to a class already present.
        let mut cumulative = 0;
        for (count, extra) in result.covered.iter_mut().zip(known) {
            cumulative += extra;
            *count += weight * f64::from(cumulative) / f64::from(samples);
        }
    }
    result
}

fn compact(n: f64) -> String {
    for (unit, suffix) in [(1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")] {
        if n >= unit {
            let x = n / unit;
            return if x >= 100. {
                format!("{x:.0}{suffix}")
            } else if x >= 10. {
                format!("{x:.1}{suffix}")
            } else {
                format!("{x:.2}{suffix}")
            };
        }
    }
    format!("{n:.0}")
}

fn chart(data: &[Coverage], relative: bool, layers: usize) -> String {
    let (title, scale) = if relative {
        ("Share of positions", "Percent covered")
    } else {
        ("Covered positions", "Logarithmic scale")
    };
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 480 340" width="480" height="340" role="img">
<title>{title} by piece count · {scale}</title>
<rect width="480" height="340" fill="white"/>
<g font-family="system-ui, sans-serif" fill="#171717">
<text x="22" y="33" font-family="Georgia, serif" font-size="23">{title}</text>
"##
    );
    if layers > 1 {
        for i in 0..layers {
            let x = 61 + 116 * i;
            writeln!(svg,r#"<rect x="{x}" y="48" width="18" height="12" fill="{}"/><text x="{}" y="59" font-size="14">{}</text>"#,COLORS[i],x+25,NAMES[i]).unwrap();
        }
    }
    let log_labels = ["100K", "1M", "10M", "100M", "1B", "10B", "100B", "1T"];
    let labels = if relative {
        &["0%", "20%", "40%", "60%", "80%", "100%"][..]
    } else {
        &log_labels[..]
    };
    let ticks = labels.len() - 1;
    for (i, label) in labels.iter().enumerate() {
        let y = 292. - 210. * i as f64 / ticks as f64;
        writeln!(svg,r##"<path d="M60 {y}H458" stroke="#cbcbcb"/><text x="51" y="{}" text-anchor="end" font-size="13">{label}</text>"##,y+4.).unwrap();
    }
    for (i, c) in data.iter().enumerate() {
        let x = 100 + 80 * i;
        let mut bottom = 292.;
        // Transform cumulative endpoints, not the individual increments.
        for (tier, &count) in c.covered[..layers].iter().enumerate() {
            let y = if relative {
                292. - 210. * count / c.total
            } else {
                292. - (count.max(100_000.).log10() - 5.) * 30.
            };
            let height = bottom - y;
            if height > 0. {
                let label = if layers == 1 { "total" } else { NAMES[tier] };
                writeln!(svg,r#"<rect x="{}" y="{y:.3}" width="48" height="{height:.3}" fill="{}"><title>{label} · {} cumulative ({:.3}%)</title></rect>"#,x-24,COLORS[tier],compact(count),100.*count/c.total).unwrap();
            }
            bottom = y;
        }
        writeln!(
            svg,
            r#"<text x="{x}" y="319" text-anchor="middle" font-size="14">{}-man</text>"#,
            i + 3
        )
        .unwrap();
    }
    svg.push_str(
        r#"<text x="420" y="319" text-anchor="middle" font-size="14">7-men</text>
</g>
</svg>
"#,
    );
    svg
}

pub fn run(args: &[String], default: &Path) -> Result<()> {
    const HELP: &str = "Usage: tablebase-3 coverage-charts [--tier NAME | --tables FILE]\nWrite estimated WDL coverage to docs/coverage-{absolute,relative}.svg.";
    let path = match args {
        [] => default,
        [opt, file] if opt == "--tables" => Path::new(file),
        [opt] if opt == "--help" || opt == "-h" => {
            println!("{HELP}");
            return Ok(());
        }
        _ => return Err(HELP.into()),
    };
    let tiers = format::files(path)
        .into_iter()
        .map(Tablebase::load)
        .collect::<std::io::Result<Vec<_>>>()?;
    let n = tiers.len();
    let data = [
        estimate::<1>(&tiers),
        estimate::<2>(&tiers),
        estimate::<3>(&tiers),
        estimate::<4>(&tiers),
    ];
    for (i, c) in data.iter().enumerate() {
        print!("{}-man ≈ {} total", i + 3, compact(c.total));
        for (&count, name) in c.covered[..n].iter().zip(NAMES) {
            print!(
                " | {} {} ({:.3}%)",
                if n == 1 { "covered" } else { name },
                compact(count),
                100. * count / c.total
            );
        }
        println!();
    }
    let dir = workspace_root().join("docs");
    fs::create_dir_all(&dir)?;
    for (name, relative) in [("absolute", false), ("relative", true)] {
        fs::write(
            dir.join(format!("coverage-{name}.svg")),
            chart(&data, relative, n),
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    // Independently count boards by choosing pawn squares, then squares for
    // officers, assigning their colors/roles, and placing the two kings.
    fn choose(n: u64, k: u64) -> u64 {
        (0..k).fold(1, |v, i| v * (n - i) / (i + 1))
    }

    fn check<const N: usize>() {
        let n = N as u64;
        let expected: u64 = (0..=n)
            .map(|p| {
                choose(48, p)
                    * 2u64.pow(p as u32)
                    * choose(64 - p, n - p)
                    * 8u64.pow((n - p) as u32)
                    * (64 - n)
                    * (63 - n)
                    * 2
            })
            .sum();
        assert_eq!(
            Material::<N>::classes()
                .into_iter()
                .map(placements)
                .sum::<u64>(),
            expected
        );
    }

    #[test]
    fn weights_count_every_board_once() {
        check::<1>();
        check::<2>();
        check::<3>();
        check::<4>();
    }

    #[test]
    fn three_man_archive_includes_rules_and_no_larger_classes() {
        let tb = Tablebase::from_sliders(&[0; tablebase_probe::BYTES], None);
        let three = estimate::<1>(std::slice::from_ref(&tb));
        let four = estimate::<2>(std::slice::from_ref(&tb));
        assert!(three.total > 0.);
        assert_eq!(three.covered, [three.total; 3]);
        assert_eq!(four.covered, [0.; 3]);
        for relative in [false, true] {
            let svg = chart(&[three, four], relative, 1);
            assert!(!svg.contains("NaN") && !svg.contains("inf"));
        }
    }
}
