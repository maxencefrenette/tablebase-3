//! Estimate WDL coverage without walking the archive's position space.
use crate::{Result, workspace_root};
use shakmaty::{CastlingMode, Chess, Color, Piece, Role::Pawn, Setup, Square};
use std::{fmt::Write, fs, path::Path};
use tablebase_probe::{Tablebase, material::Material};

#[derive(Default, Clone, Copy)]
struct Coverage {
    covered: f64,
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

fn estimate<const N: usize>(tb: &Tablebase) -> Coverage {
    let mut result = Coverage::default();
    for m in Material::<N>::classes() {
        let loaded = tb.has_dtz(m.key()).is_some(); // includes WDL-only tables
        let mut pieces = m.with_kings();
        pieces.rotate_left(2);
        let mut rng = fastrand::Rng::with_seed(m.key() as u64);
        // Keep the denominator independent of which classes are loaded.
        const BASE: u32 = 4096;
        let samples = if N == 4 && loaded { 65_536 } else { BASE };
        let mut valid = 0;
        let mut known = 0u32;
        for i in 0..samples {
            if let Some(pos) = trial(&mut rng, &pieces) {
                valid += u32::from(i < BASE);
                // Smaller classes are complete. Six-man slices can return
                // Unknown even on a pawn placement present in the archive.
                if loaded && (N < 4 || tb.probe_wdl(&pos).is_ok()) {
                    known += 1;
                }
            }
        }
        let weight = placements(m) as f64;
        result.total += weight * f64::from(valid) / f64::from(BASE);
        result.covered += weight * f64::from(known) / f64::from(samples);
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

fn chart(data: &[Coverage], relative: bool) -> String {
    let (title, scale) = if relative {
        ("Share of positions", "Percent covered")
    } else {
        ("Covered positions", "Logarithmic scale")
    };
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 480 340" width="480" height="340" role="img">
<title>{title} by piece count · {scale}</title>
<rect width="480" height="340" rx="14" fill="#f7f9fc"/>
<g font-family="system-ui, sans-serif" fill="#172d43">
<text x="22" y="33" font-size="20" font-weight="700">{title}</text>
<text x="458" y="32" font-size="13" text-anchor="end" fill="#486077">{scale}</text>
"##
    );
    let log_labels = ["100K", "1M", "10M", "100M", "1B", "10B", "100B", "1T"];
    let labels = if relative {
        &["0%", "20%", "40%", "60%", "80%", "100%"][..]
    } else {
        &log_labels[..]
    };
    let ticks = labels.len() - 1;
    for (i, label) in labels.iter().enumerate() {
        let y = 292. - 210. * i as f64 / ticks as f64;
        writeln!(svg,r##"<path d="M60 {y}H458" stroke="#d4dfea"/><text x="51" y="{}" text-anchor="end" font-size="13" fill="#486077">{label}</text>"##,y+4.).unwrap();
    }
    for (i, c) in data.iter().enumerate() {
        let ratio = c.covered / c.total;
        let (height, label) = if relative {
            let pct = 100. * ratio;
            (
                210. * ratio,
                if ratio == 0. || ratio == 1. {
                    format!("{pct:.0}%")
                } else {
                    format!("{pct:.2}%")
                },
            )
        } else {
            let h = if c.covered > 0. {
                ((c.covered.log10() - 5.) * 30.).max(0.)
            } else {
                0.
            };
            (h, compact(c.covered))
        };
        let x = 100 + 80 * i;
        let y = 292. - height;
        let fill = if ratio == 1. { "#087c75" } else { "#cd6018" };
        writeln!(
            svg,
            r##"<g text-anchor="middle" font-size="14">
<rect x="{}" y="{y:.2}" width="48" height="{height:.2}" rx="3" fill="{fill}"/>
<text x="{x}" y="{:.2}" font-weight="700">{label}</text>
<text x="{x}" y="319">{}-man</text></g>"##,
            x - 24,
            y - 9.,
            i + 3
        )
        .unwrap();
    }
    // The reader has no WDL representation beyond six pieces. Log(0)
    // is undefined, so show a label at the baseline without a bar.
    let zero = if relative { "0%" } else { "0" };
    writeln!(
        svg,
        r#"<g text-anchor="middle" font-size="14">
<text x="420" y="283" font-weight="700">{zero}</text>
<text x="420" y="319">7+ men</text></g>
</g>
</svg>"#
    )
    .unwrap();
    svg
}

pub fn run(args: &[String], default: &Path) -> Result<()> {
    const HELP: &str = "Usage: tablebase-3 coverage-charts [--tables FILE]\nWrite estimated WDL coverage to docs/coverage-{absolute,relative}.svg.";
    let path = match args {
        [] => default,
        [opt, file] if opt == "--tables" => Path::new(file),
        [opt] if opt == "--help" || opt == "-h" => {
            println!("{HELP}");
            return Ok(());
        }
        _ => return Err(HELP.into()),
    };
    let tb = Tablebase::load(path)?;
    let data = [
        estimate::<1>(&tb),
        estimate::<2>(&tb),
        estimate::<3>(&tb),
        estimate::<4>(&tb),
    ];
    for (i, c) in data.iter().enumerate() {
        println!(
            "{}-man  ≈ {} / {}  ({:.3}%)",
            i + 3,
            compact(c.covered),
            compact(c.total),
            100. * c.covered / c.total
        );
    }
    let dir = workspace_root().join("docs");
    fs::create_dir_all(&dir)?;
    for (name, relative) in [("absolute", false), ("relative", true)] {
        fs::write(
            dir.join(format!("coverage-{name}.svg")),
            chart(&data, relative),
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
        let three = estimate::<1>(&tb);
        let four = estimate::<2>(&tb);
        assert!(three.total > 0.);
        assert_eq!(three.covered, three.total);
        assert_eq!(four.covered, 0.);
        for relative in [false, true] {
            let svg = chart(&[three, four], relative);
            assert!(!svg.contains("NaN") && !svg.contains("inf"));
        }
    }
}
