use super::{Codec, cache::Cache, regions, slices, target};
use crate::config::Plan;
use std::{collections::BTreeMap, fs::File, io, path::Path};
use tablebase_probe::{
    Tablebase,
    format::{self, Kind},
    material::Material,
};

// An omitted DTZ stream may be needed to reconstruct WDL. Re-encode
// only classes whose distance policy changed, using the old, complete
// WDL oracle for captures and promotions.
fn update_base(tb: Tablebase, plan: &Plan) -> io::Result<Tablebase> {
    let mut changed = BTreeMap::new();
    for m in Material::<3>::classes() {
        let want = plan.distances(&m.name());
        let Some(has) = tb.has_dtz(m.key()) else {
            return Err(io::Error::other(format!(
                "missing five-piece base class {}",
                m.name()
            )));
        };
        if has != want {
            eprintln!("Rebuilding {} (DTZ {want})", m.name());
            changed.insert(m.key(), target::encode(m, &tb, Codec::Auto, want)?);
        }
    }
    if changed.is_empty() {
        return Ok(tb);
    }
    let mut result = Vec::new();
    for data in tb.streams() {
        for r in format::records(data) {
            let r = r?;
            if r.key >= format::first_key(4) {
                continue;
            }
            if let Some(v) = changed.get(&r.key) {
                if r.kind != Kind::Distances {
                    result.extend(v)
                }
            } else {
                result.extend(&data[r.whole])
            }
        }
    }
    Tablebase::from_records(result)
}

/// Retain the completed base, regenerate the configured partial layers.
/// Existing five-piece probes provide the capture oracle for all slices.
pub fn generate_family(
    base: &Path,
    path: &Path,
    jobs: usize,
    plan: &Plan,
    cache_dir: &Path,
    fresh: bool,
    max_men: usize,
) -> io::Result<()> {
    if jobs == 0 || !(6..=10).contains(&max_men) {
        return Err(io::Error::other("expected positive jobs and 6–10 pieces"));
    }

    let cache = Cache::new(cache_dir, fresh)?;
    let tb = update_base(Tablebase::load(base)?, plan)?;
    let mut out = format::Writer::new(File::create_new(path)?)?;
    // Repacking the flat intermediate adds a parent digest and envelope
    // for each extension. Include them when checking the installed size.
    let mut bytes = (format::OVERHEAD + (format::LAYERS.len() - 1) * format::LAYER_OVERHEAD) as u64;
    for stream in tb.streams() {
        for r in format::records(stream) {
            let r = r?;
            if r.key < format::first_key(4) {
                bytes += r.whole.len() as u64;
                out.append(&stream[r.whole])?;
            }
        }
    }
    slices::append(&tb, plan, &cache, jobs, &mut out, bytes)?;
    out.finish()?;
    drop(tb);
    let solved = Tablebase::load(path)?;
    regions::append(plan, max_men, &cache, &solved, path)
}
