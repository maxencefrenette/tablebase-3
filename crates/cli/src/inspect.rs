//! On-disk accounting. Dense records compress both streams together.
use crate::{Result, positions::material};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};
use tablebase_probe::{
    Tablebase,
    format::{self, Kind},
    material::Material,
    material_name,
};

#[derive(Default, Debug)]
struct Size {
    codec: Option<Kind>,
    wdl: usize,
    dtz: usize,
    headers: usize,
    placements: [usize; 2],
}
impl Size {
    fn total(&self) -> usize {
        self.wdl + self.dtz + self.headers
    }
    fn coverage(&self) -> String {
        if self.codec == Some(Kind::Slices) {
            format!(
                "partial {}/{} placements",
                self.placements[0], self.placements[1]
            )
        } else if self.codec == Some(Kind::Sparse) {
            format!("partial {} WDL", self.wdl / 8)
        } else if self.codec.is_none() {
            "rule".into()
        } else if self.dtz > 0 || self.codec == Some(Kind::Dense) {
            "WDL+DTZ".into()
        } else {
            "WDL".into()
        }
    }
}
type Sizes = BTreeMap<String, Size>;
fn names<const N: usize>(map: &mut BTreeMap<usize, String>) {
    for m in Material::<N>::classes() {
        map.insert(m.key(), m.name());
    }
}
fn read(path: &Path) -> Result<(Sizes, usize)> {
    let tb = Tablebase::load(path)?;
    let mut keys = BTreeMap::new();
    names::<1>(&mut keys);
    names::<2>(&mut keys);
    names::<3>(&mut keys);
    names::<4>(&mut keys);
    let mut sizes = Sizes::new();
    tb.visit_payloads(|name, _, _| {
        sizes.entry(name.to_owned()).or_default();
    });
    for stream in tb.streams() {
        for r in format::records(stream) {
            let r = r?;
            if r.kind == Kind::Sparse {
                keys.insert(
                    r.key,
                    material_name(&tablebase_probe::sparse::pieces(r.key)?),
                );
            }
            let name = keys.get(&r.key).ok_or("unknown archive key")?;
            let row = sizes.get_mut(name).ok_or("unexpected material")?;
            let n = r.payload.len();
            row.headers += r.whole.len() - n;
            match r.kind {
                Kind::Distances => row.dtz = n,
                kind => {
                    row.codec = Some(kind);
                    row.wdl += n;
                    if kind == Kind::Slider {
                        row.wdl = tablebase_probe::BYTES / 2;
                        row.dtz = n - row.wdl;
                    }
                }
            }
            if row.codec == Some(Kind::Slices) {
                row.placements[usize::from(r.kind == Kind::Distances)] +=
                    tablebase_probe::compression::slices::placement_count(&stream[r.payload])?;
            }
        }
    }
    let overhead = format::OVERHEAD + (tb.streams().count() - 1) * format::LAYER_OVERHEAD;
    let bytes = overhead + sizes.values().map(Size::total).sum::<usize>();
    if bytes as u64 != format::size(path)? {
        return Err("record sizes do not match archive".into());
    }
    Ok((sizes, bytes))
}
pub fn run(args: &[String], default: &Path) -> Result<()> {
    const HELP: &str =
        "usage: tablebase-3 inspect [--tier NAME | --tables FILE] [--table NAME] [--compare OLD_FILE]
Sizes are stored bytes. Total includes record headers. Dense shares one compressed stream.
Partial coverage counts canonical pawn placements with WDL / DTZ data.";
    let (mut file, mut old, mut filter) = (default, None, None);
    let mut args = args.iter();
    while let Some(a) = args.next() {
        match a.as_str() {
            "--tables" => file = Path::new(args.next().ok_or(HELP)?),
            "--compare" => old = Some(Path::new(args.next().ok_or(HELP)?)),
            "--table" => filter = Some(material_name(&material(args.next().ok_or(HELP)?)?)),
            "-h" | "--help" => {
                println!("{HELP}");
                return Ok(());
            }
            _ => return Err(HELP.into()),
        }
    }
    let (now, bytes) = read(file)?;
    let before = old.map(read).transpose()?;
    let keys: BTreeSet<_> = now
        .keys()
        .chain(before.iter().flat_map(|(b, _)| b.keys()))
        .collect();
    if filter.as_ref().is_some_and(|f| !keys.contains(f)) {
        return Err("material missing from both archives".into());
    }
    println!(
        "Material   Codec        WDL bytes   DTZ bytes   Total bytes    {}Coverage",
        if old.is_some() { "     Delta   " } else { "" }
    );
    for name in keys {
        if filter.as_ref().is_some_and(|f| f != name) {
            continue;
        }
        let missing = Size::default();
        let row = now.get(name).unwrap_or(&missing);
        let delta = before.as_ref().map_or(String::new(), |(s, _)| {
            format!(
                "{:+11}  ",
                row.total() as i64 - s.get(name).map_or(0, Size::total) as i64
            )
        });
        let codec = if now.contains_key(name) {
            row.codec.map_or("rule".into(), |k| format!("{k:?}"))
        } else {
            "-".into()
        };
        let dtz = if row.codec == Some(Kind::Dense) {
            "combined".into()
        } else {
            row.dtz.to_string()
        };
        println!(
            "{name:<10} {codec:<10} {:>11} {dtz:>11} {:>13}    {delta}{}",
            row.wdl,
            row.total(),
            if now.contains_key(name) {
                row.coverage()
            } else {
                "removed".into()
            }
        );
    }
    println!(
        "Archive {bytes} bytes including {} bytes of envelope overhead{}",
        bytes - now.values().map(Size::total).sum::<usize>(),
        before.as_ref().map_or(String::new(), |(_, b)| format!(
            " | delta {:+} bytes",
            bytes as i64 - *b as i64
        ))
    );
    println!(
        "Dense WDL bytes include DTZ. Slices count WDL/DTZ pawn placements. Sparse counts proven positions."
    );
    Ok(())
}
