//! Generate classes in promotion dependency order, then encode each for its file.
mod encode;
mod policy;
mod retrograde;
mod sliders;

use policy::Policy;
use retrograde::{ILLEGAL, check, solve};
use shakmaty::{Color::*, Role::*, Square};
pub use sliders::generate;
use std::{
    fs::{self, File},
    io::{self, Write},
    path::Path,
    time::Instant,
};
use tablebase_probe::{
    Tablebase, dense,
    index::{Indexed, PLANE, offset},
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
                    0 => 0,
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

// Choose the encoder before solving so it can request the exact reset
// shortcuts it needs. The solver never interprets a file format.
trait Encoder<const N: usize> {
    type Output: Send;
    fn pawn_rule(&self) -> bool {
        false
    }
    fn encode(self, mat: Material<N>, values: &[u8], resets: &[u64]) -> io::Result<Self::Output>;
}

impl Encoder<3> for Policy {
    type Output = Vec<u8>;
    fn pawn_rule(&self) -> bool {
        self.pawn_rule
    }
    fn encode(self, mat: Material<3>, values: &[u8], resets: &[u64]) -> io::Result<Self::Output> {
        encode::section(mat, self, values, resets)
    }
}

// Keep only a compact WDL projection for dependent promotions. File formats
// are independent of this temporary, solver-order representation.
fn generate_classes<const N: usize, E: Encoder<N>>(
    classes: &[Material<N>],
    tb: &Tablebase,
    jobs: usize,
    select: impl Fn(Material<N>) -> E + Sync,
    mut publish: impl FnMut(E::Output) -> io::Result<()>,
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
            let encoder = select(mat);
            let (mut data, resets) = solve(mat, tb, &promotions, encoder.pawn_rule());
            check(&data, mat, tb, &promotions);
            drop(promotions);
            let out = encoder.encode(mat, &data, &resets)?;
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

// The original dense format includes equivalent king pairs and interleaves
// the two sides. Expand only at the serialization boundary.
struct Dense;
impl Encoder<2> for Dense {
    type Output = (Vec<u8>, Vec<u8>);
    fn encode(self, mat: Material<2>, data: &[u8], _: &[u64]) -> io::Result<Self::Output> {
        let mut bits = Vec::with_capacity(data.len() / 4);
        let mut losses = Vec::new();
        for (plane, values) in mat.layout().planes.iter().zip(data.as_chunks::<PLANE>().0) {
            let mut expanded = [0; PLANE];
            for wk in Square::ALL {
                for bk in Square::ALL {
                    for turn in [White, Black] {
                        let i = offset([wk, bk], turn, plane.symmetries);
                        let v = values[i];
                        if v != ILLEGAL {
                            expanded[dense::slot(offset([wk, bk], turn, 0))] = v;
                            if v & 1 != 0 {
                                losses.push(v / 2)
                            }
                        }
                    }
                }
            }
            bits.extend(pack_wdl(&expanded));
        }
        Ok((bits, losses))
    }
}

pub fn generate_four() -> Tablebase {
    let (tb, sliders) = sliders::sliders();
    let mut bits = Vec::new();
    let mut losses = Vec::new();
    generate_classes(
        &dense::CLASSES,
        &tb,
        4,
        |_| Dense,
        |(w, d)| {
            bits.push(w);
            losses.push(d);
            Ok(())
        },
    )
    .expect("in-memory dense generation");
    tb.with_four(bits).with_distances(sliders, losses)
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
    let base = fs::read(base)?;
    let mut file = File::create_new(path)?;
    file.write_all(storage::MAGIC)?;
    file.write_all(&(base.len() as u32).to_le_bytes())?;
    file.write_all(&base)?;
    // The four-man file is also embedded in the archive. Reserve space
    // for both copies and any standalone three-man file in the data folder.
    let three = path
        .with_file_name("3man.wdl")
        .metadata()
        .map_or(0, |m| m.len());
    let smaller = base.len() as u64 + three;
    let mut size = 12 + base.len() as u64;

    generate_classes(
        &Material::<3>::classes(),
        &tb,
        jobs,
        Policy::for_material,
        |section| {
            size += section.len() as u64;
            if size + smaller >= 1_000_000_000 {
                return Err(io::Error::other("generated tables would reach 1 GB"));
            }
            // Extending first keeps APFS from reserving extra blocks
            // beyond the end of a large sequential write.
            file.set_len(size)?;
            file.write_all(&section)?;
            Ok(())
        },
    )
}
