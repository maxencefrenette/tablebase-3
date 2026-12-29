//! Generate classes in promotion dependency order, then encode each for its file.

mod cache;
mod family;
mod regions;
mod retrograde;
mod slices;
pub use family::generate_family;
mod sliders;
mod target;
pub use target::{Codec, Target};

use retrograde::{check, solve};
use shakmaty::Role::*;
pub use sliders::generate;
use std::{
    fs::{self, File},
    io,
    path::Path,
    time::Instant,
};
use tablebase_probe::{
    Tablebase,
    compression::{Encoding, ILLEGAL, dense},
    format,
    index::{Indexed, PLANE},
    material::Material,
};

fn dependencies<const N: usize>(m: Material<N>) -> Vec<Material<N>> {
    let mut out = Vec::new();
    for i in 0..m.pawns() {
        for role in [Queen, Rook, Bishop, Knight] {
            let mut p = m.pieces();
            p[i].role = role;
            let other = Material::new(p);
            if !out.contains(&other) {
                out.push(other)
            }
        }
    }
    out
}

// Replace holes with the preceding value within the same side to move.
// Only legal positions can be probed. This removes most noise from checks,
// adjacent kings and occupied squares without storing a legality bitmap.
fn fill(plane: &mut [u8]) {
    for half in plane.chunks_mut(PLANE / 2) {
        let mut prev = half.iter().copied().find(|&v| v != ILLEGAL).unwrap_or(0);
        for x in half {
            if *x == ILLEGAL { *x = prev } else { prev = *x }
        }
    }
}

// Keep only a compact WDL projection for dependent promotions. File formats
// are independent of this temporary, solver-order representation.
fn generate_classes<const N: usize>(
    classes: &[Material<N>],
    tb: &Tablebase,
    jobs: usize,
    plan: Option<&crate::config::Plan>,
    mut publish: impl FnMut(Vec<u8>) -> io::Result<()>,
) -> io::Result<()>
where
    Material<N>: Indexed<N>,
{
    let ids = Material::<N>::IDS;
    let mut last = vec![Vec::new(); ids];
    for layer in classes.chunk_by(|a, b| a.pawns() == b.pawns()) {
        let mut next = vec![Vec::new(); ids];
        let build = |mat: Material<N>| -> io::Result<_> {
            let start = Instant::now();
            let mut promotions = vec![Vec::new(); ids];
            for m in dependencies(mat) {
                let n = m.layout().len() / 4;
                promotions[m.id()] = zstd::bulk::decompress(&last[m.id()], n)?;
                assert_eq!(promotions[m.id()].len(), n);
            }
            let encoder = Encoding::select(mat, plan.is_none_or(|p| p.distances(&mat.name())));
            let (mut data, resets) = solve(mat, tb, &promotions, encoder.pawn_rule());
            check(&data, mat, tb, &promotions);
            drop(promotions);
            let out = encoder.encode(mat, &data, &resets)?;
            drop(resets);
            fill(&mut data);
            let projection = zstd::bulk::compress(&dense::pack_wdl(&data), 1)?;
            eprintln!(
                "Solved {} in {:.1}s",
                mat.name(),
                start.elapsed().as_secs_f64()
            );
            Ok((out, projection))
        };
        for batch in layer.chunks(jobs) {
            let results = std::thread::scope(|s| {
                let tasks: Vec<_> = batch.iter().map(|&m| s.spawn(move || build(m))).collect();
                tasks
                    .into_iter()
                    .map(|w| w.join().unwrap())
                    .collect::<io::Result<Vec<_>>>()
            })?;
            for (mat, (out, projection)) in batch.iter().zip(results) {
                next[mat.id()] = projection;
                publish(out)?;
            }
        }
        last = next;
    }
    Ok(())
}

fn validate_jobs(jobs: usize) -> io::Result<()> {
    if jobs == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "jobs must be positive",
        ));
    }
    Ok(())
}

pub fn generate_four(jobs: usize) -> io::Result<Tablebase> {
    validate_jobs(jobs)?;
    let tb = sliders::sliders(true);
    let mut records = tb.records().to_vec();
    generate_classes(&Material::<2>::classes(), &tb, jobs, None, |section| {
        records.extend(section);
        Ok(())
    })?;
    Tablebase::from_records(records)
}

/// Write the four-man base and all five-man material classes. Only
/// the preceding pawn-count layer is needed as a promotion dependency.
/// Keep that layer compressed in RAM and publish sections in a stable order.
pub fn generate_five(
    base: &Path,
    path: &Path,
    jobs: usize,
    plan: &crate::config::Plan,
) -> io::Result<()> {
    validate_jobs(jobs)?;
    let tb = Tablebase::load(base)?;
    let mut out = format::Writer::new(File::create_new(path)?)?;
    out.append(tb.records())?;
    let three = path
        .with_file_name("3man.wdl")
        .metadata()
        .map_or(0, |f| f.len());
    let mut size =
        format::OVERHEAD as u64 + tb.records().len() as u64 + fs::metadata(base)?.len() + three;
    generate_classes(
        &Material::<3>::classes(),
        &tb,
        jobs,
        Some(plan),
        |section| {
            size += section.len() as u64;
            if size > format::LIMIT {
                return Err(io::Error::other(format!(
                    "generated tables exceed {} GB",
                    format::LIMIT_GB
                )));
            }
            out.append(&section)
        },
    )?;
    out.finish()
}
