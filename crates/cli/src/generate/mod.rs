//! Generate classes in promotion dependency order, then encode each for its file.
mod encode;
mod policy;
mod retrograde;
mod sliders;

use policy::Encoding;
use retrograde::{ILLEGAL, check, solve};
use shakmaty::Role::*;
pub use sliders::generate;
use std::{
    fs::{self, File},
    io,
    path::Path,
    time::Instant,
};
use tablebase_probe::{
    Tablebase, dense,
    index::{Indexed, PLANE},
    material::Material,
    storage,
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

fn pack_wdl(values: &[u8]) -> Vec<u8> {
    values
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| {
            let mut bits = 0;
            for (j, &v) in chunk.iter().enumerate() {
                bits |= match v {
                    0 | ILLEGAL => 0,
                    _ => 1 + (v & 1),
                } << (2 * j);
            }
            bits
        })
        .collect()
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
            let encoder = Encoding::select(mat);
            let (mut data, resets) = solve(mat, tb, &promotions, encoder.pawn_rule());
            check(&data, mat, tb, &promotions);
            drop(promotions);
            let out = encode::class(encoder, mat, &data, &resets)?;
            drop(resets);
            fill(&mut data);
            let projection = zstd::bulk::compress(&pack_wdl(&data), 1)?;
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

pub fn generate_four() -> Tablebase {
    let tb = sliders::sliders(true);
    let mut records = tb.records().to_vec();
    generate_classes(&Material::<2>::classes(), &tb, 4, |section| {
        records.extend(section);
        Ok(())
    })
    .expect("encode base classes");
    Tablebase::from_records(records).expect("generated valid classes")
}

/// Write the four-man base and all five-man material classes. Only
/// the preceding pawn-count layer is needed as a promotion dependency.
/// Keep that layer compressed in RAM and publish sections in a stable order.
pub fn generate_five(base: &Path, path: &Path, jobs: usize) -> io::Result<()> {
    if jobs == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "jobs must be positive",
        ));
    }
    let tb = Tablebase::load(base)?;
    let mut out = storage::Writer::new(File::create_new(path)?)?;
    out.append(tb.records())?;
    let three = path
        .with_file_name("3man.wdl")
        .metadata()
        .map_or(0, |f| f.len());
    let mut size =
        storage::OVERHEAD as u64 + tb.records().len() as u64 + fs::metadata(base)?.len() + three;
    generate_classes(&Material::<3>::classes(), &tb, jobs, |section| {
        size += section.len() as u64;
        if size >= 1_000_000_000 {
            return Err(io::Error::other("generated tables would reach 1 GB"));
        }
        out.append(&section)
    })?;
    out.finish()
}
