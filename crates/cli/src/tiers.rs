//! Each class defaults to one layer with its full dependency closure.
//! A five-piece outcome can be useful before its distance stream.
use crate::{Result, workspace_root};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    path::{Path, PathBuf},
};
use tablebase_3::Target;
use tablebase_3::config::Plan;
use tablebase_probe::{
    Tablebase,
    format::{self, LAYERS, Writer},
};

pub const NAMES: [&str; 3] = ["small", "medium", "large"];

pub fn path(dir: &Path, name: &str) -> Result<PathBuf> {
    let i = NAMES
        .iter()
        .position(|n| *n == name)
        .ok_or("expected --tier small, medium or large")?;
    Ok(dir.join(LAYERS[i]))
}

fn classes(tb: &Tablebase) -> Result<BTreeMap<usize, Target>> {
    // The bare kings, lone minor and single pawn classes have no disk record.
    let mut classes = BTreeMap::new();
    let mut sparse = std::collections::BTreeSet::new();
    for stream in tb.streams() {
        for r in format::records(stream) {
            let r = r?;
            if r.kind == format::Kind::Sparse {
                sparse.insert(tablebase_probe::material_name(
                    &tablebase_probe::sparse::pieces(r.key)?,
                ));
            }
        }
    }
    for pieces in tb.material_classes() {
        if sparse.contains(&tablebase_probe::material_name(&pieces)) {
            continue;
        }
        if pieces.len() <= 3
            && !pieces
                .iter()
                .any(|p| matches!(p.role, shakmaty::Role::Queen | shakmaty::Role::Rook))
        {
            continue;
        }
        let target = Target::from_pieces(&pieces)?;
        classes.insert(target.key(), target);
    }
    Ok(classes)
}

#[derive(Debug, Clone, Copy)]
struct Placement {
    wdl: usize,
    dtz: Option<usize>,
}

/// Check the same dependency rules before starting a potentially long solve.
pub fn validate_generation(plan: &Plan) -> Result<()> {
    use tablebase_probe::material::Material;
    let mut targets = BTreeMap::new();
    for t in Material::<2>::classes()
        .into_iter()
        .map(Target::Pair)
        .chain(Material::<3>::classes().into_iter().map(Target::Triple))
    {
        targets.insert(t.key(), t);
    }
    for (name, c) in &plan.classes {
        if !c.slices.is_empty() {
            let t = Target::from_pieces(&crate::positions::material(name)?)?;
            targets.insert(t.key(), t);
        }
    }
    if plan.pieces.get(&3) != Some(&0) {
        return Err("small must include three-piece tables".into());
    }
    allocation(plan, &targets)?;
    Ok(())
}

fn allocation(
    plan: &Plan,
    classes: &BTreeMap<usize, Target>,
) -> Result<BTreeMap<usize, Placement>> {
    for (name, c) in &plan.classes {
        if c.regions.is_none() {
            let t = Target::from_pieces(&crate::positions::material(name)?)?;
            if !classes.contains_key(&t.key()) {
                return Err(format!("{name} is missing from the input archive").into());
            }
        }
    }
    let mut placements = BTreeMap::new();
    for (&key, &t) in classes {
        let name = t.name();
        let class = plan.classes.get(&name);
        let count = name.len() - 1;
        let wdl = class
            .and_then(|c| c.wdl)
            .or_else(|| plan.pieces.get(&count).copied())
            .ok_or_else(|| format!("no tier for {name} ({count} pieces)"))?;
        if count == 3 && wdl != 0 {
            return Err(format!("{name} is required in the base archive").into());
        }
        let dtz = class.and_then(|c| c.dtz);
        placements.insert(key, Placement { wdl, dtz });
    }

    // Five-piece WDL needs captures only. DTZ also follows quiet promotions.
    // Target::plan includes the transitive dependencies of each child.
    for (&key, &t) in classes {
        let placement = placements[&key];
        let mut order = Vec::new();
        t.plan(&mut order);
        order.pop();
        for dep in order {
            let required = if matches!((t, dep), (Target::Triple(_), Target::Triple(_))) {
                let Some(tier) = placement.dtz else { continue };
                tier
            } else {
                placement.wdl
            };
            let entry = placements
                .get(&dep.key())
                .ok_or_else(|| format!("{} requires {}", t.name(), dep.name()))?;
            if entry.wdl > required {
                return Err(format!(
                    "{} requires {} WDL in {} or earlier",
                    t.name(),
                    dep.name(),
                    NAMES[required]
                )
                .into());
            }
        }
    }
    Ok(placements)
}

fn write(tb: &Tablebase, dir: &Path, plan: &Plan) -> Result<()> {
    use tablebase_probe::compression::slices;
    let layers = plan.slice_layers(tb)?;
    let classes = classes(tb)?;
    let mut allocation = allocation(plan, &classes)?;
    // Use solver order, independent of the previous tier assignment. Moving
    // a class out and back must reproduce exactly the original layer hashes.
    enum Section<'a> {
        Record(&'a [u8]),
        Slices(Vec<([shakmaty::Square; 2], &'a [u8])>),
    }
    let mut sections: [BTreeMap<_, _>; 3] = Default::default();
    for data in tb.streams() {
        for record in format::records(data) {
            let r = record?;
            if r.kind == format::Kind::Sparse {
                let name = tablebase_probe::material_name(&tablebase_probe::sparse::pieces(r.key)?);
                let layer = plan
                    .classes
                    .get(&name)
                    .filter(|c| c.regions.is_some())
                    .and_then(|c| c.wdl)
                    .ok_or_else(|| format!("missing region allocation for {name}"))?;
                sections[layer].insert(((5, 0, r.key), false), Section::Record(&data[r.whole]));
                continue;
            }
            let order = match classes[&r.key] {
                Target::Slider(m) => (1, 0, !m.key()),
                Target::Pair(m) => (2, m.pawns(), m.key()),
                Target::Triple(m) => (3, m.pawns(), m.key()),
                Target::Quad(m) => (4, m.pawns(), m.key()),
            };
            let key = (order, r.kind == format::Kind::Distances);
            let placement = allocation.get_mut(&r.key).unwrap();
            let layer = if key.1 {
                placement.dtz.take().ok_or_else(|| {
                    format!(
                        "unassigned DTZ for {}, regenerate to change coverage",
                        classes[&r.key].name()
                    )
                })?
            } else {
                if r.kind == format::Kind::Dense
                    && placement
                        .dtz
                        .take()
                        .is_some_and(|tier| tier != placement.wdl)
                {
                    return Err("dense WDL and DTZ cannot be split".into());
                }
                placement.wdl
            };
            if r.kind == format::Kind::Slices {
                // Move complete file groups, including their shared codebooks.
                // Only the small placement directories need to be rebuilt.
                for (pair, bytes) in slices::segments(&data[r.payload]) {
                    let tier = layers.get(&(r.key, pair)).copied().unwrap_or(layer);
                    let Section::Slices(parts) = sections[tier]
                        .entry(key)
                        .or_insert_with(|| Section::Slices(Vec::new()))
                    else {
                        return Err("conflicting material record".into());
                    };
                    parts.push((pair, bytes));
                }
                continue;
            }
            if sections[layer]
                .insert(key, Section::Record(&data[r.whole]))
                .is_some()
            {
                return Err("duplicate material record".into());
            }
        }
    }
    if let Some((key, _)) = allocation.iter().find(|(_, p)| p.dtz.is_some()) {
        return Err(format!("no separate DTZ record for {}", classes[key].name()).into());
    }
    let mut parent = None;
    let mut size = 0;
    for (i, layer) in LAYERS.into_iter().enumerate() {
        let path = dir.join(layer);
        let file = File::create_new(&path)?;
        let mut writer = match parent {
            None => Writer::new(file)?,
            Some(digest) => Writer::extend(file, digest)?,
        };
        if sections[i].is_empty() {
            return Err(format!("{layer} is empty, adjust the allocation").into());
        }
        for (((_, _, key), _), section) in std::mem::take(&mut sections[i]) {
            match section {
                Section::Record(record) => writer.append(record)?,
                Section::Slices(parts) => {
                    let payload = slices::pack(parts)?;
                    writer.append(&format::record_header(
                        key,
                        format::Kind::Slices,
                        payload.len(),
                    ))?;
                    writer.append(&payload)?;
                }
            }
        }
        parent = Some(writer.digest());
        writer.finish()?;
        let delta = path.metadata()?.len();
        size += delta;
        if size > format::LIMIT {
            return Err(format!("family exceeds {} GB ({size} bytes)", format::LIMIT_GB).into());
        }
        Tablebase::load(&path)?;
        println!("{layer}: +{delta} bytes | {size} bytes cumulative");
    }
    Ok(())
}

/// Solvers can still stream a single ordinary archive. It is a temporary
/// intermediate, never another installed copy of the three tiers.
pub fn rebuild(
    dir: &Path,
    plan: &Plan,
    solve: impl FnOnce(&Path, &Path) -> Result<()>,
) -> Result<()> {
    let stage = dir.join(format!(".solve-{}", std::process::id()));
    fs::create_dir(&stage)?;
    let archive = stage.join("solved.wdl");
    let result = solve(&stage, &archive).and_then(|_| pack_plan(&archive, dir, plan));
    fs::remove_dir_all(stage)?;
    result
}

pub fn pack(input: &Path, dir: &Path, config: &Path) -> Result<()> {
    pack_plan(input, dir, &Plan::load(config)?)
}
fn pack_plan(input: &Path, dir: &Path, plan: &Plan) -> Result<()> {
    let tb = Tablebase::load(input)?;
    fs::create_dir_all(dir)?;
    // One publisher per installation. Keep hard links for rollback if
    // any destination cannot be replaced. Never edit a mapped file.
    let stage = dir.join(".pack");
    fs::create_dir(&stage)?;
    let result = (|| -> Result<()> {
        write(&tb, &stage, plan)?;
        let backup = stage.join("before");
        fs::create_dir(&backup)?;
        for name in LAYERS {
            let old = dir.join(name);
            if old.try_exists()? {
                fs::hard_link(old, backup.join(name))?;
            }
        }
        for (i, name) in LAYERS.iter().enumerate() {
            if let Err(e) = fs::rename(stage.join(name), dir.join(name)) {
                for prior in &LAYERS[..i] {
                    if backup.join(prior).exists() {
                        fs::rename(backup.join(prior), dir.join(prior))?;
                    } else {
                        fs::remove_file(dir.join(prior))?;
                    }
                }
                return Err(e.into());
            }
        }
        Ok(())
    })();
    fs::remove_dir_all(stage)?;
    result
}

pub fn run(args: &[String], default: &Path, dir: &Path) -> Result<()> {
    let help = format!(
        "Usage: tablebase-3 generate --tiers [--tables FILE] [--config FILE] [--out DIR]
Partition the active archive into nested layers without solving positions.
Each tier in config.yaml lists its additions. Use pieces for three and four men,
[wdl], [dtz] or [wdl, dtz] for five, and slices or regions for larger classes.
Six-piece WDL can span tiers if each pawn-file pair appears in just one tier.
Dependencies must already be available in the same tier or earlier.
The combined limit is {} GB.",
        format::LIMIT_GB
    );
    let mut input = default;
    let mut output = dir;
    let mut plan = workspace_root().join("config.yaml");
    if matches!(args,[a] if a=="--help"||a=="-h") {
        println!("{help}");
        return Ok(());
    }
    for pair in args.chunks(2) {
        let [flag, value] = pair else {
            return Err(help.into());
        };
        match flag.as_str() {
            "--tables" => input = Path::new(value),
            "--out" => output = Path::new(value),
            "--config" | "--plan" => plan = value.into(),
            _ => return Err(help.into()),
        }
    }
    pack(input, output, &plan)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn target(name: &str) -> Target {
        Target::from_pieces(&crate::positions::material(name).unwrap()).unwrap()
    }

    fn example(small: &str, medium: &str, large: &str) -> Result<Plan> {
        Ok(serde_yaml_ng::from_str(&format!(
            "small: {{pieces: [3, 4], classes: {small}}}\nmedium: {{classes: {medium}}}\nlarge: {{classes: {large}}}"
        ))?)
    }

    #[test]
    fn configured_layers_have_all_dependencies() -> Result<()> {
        validate_generation(&Plan::workspace()?)
    }

    #[test]
    fn reject_duplicate_missing_or_reversed_records() {
        for (small, medium) in [
            ("{KRPvKR: [wdl]}", "{KRPvKR: [wdl]}"),
            ("{KRPvKR: [wdl, dtz]}", "{KRPvKR: [dtz]}"),
            ("{KRPvKR: [dtz]}", "{KRPvKR: [wdl]}"),
            ("{KRPvKR: []}", "{}"),
            ("{KRPvKR: [wdl, wdl]}", "{}"),
            ("{KRvKRP: [wdl]}", "{}"),
        ] {
            assert!(example(small, medium, "{}").is_err());
        }
    }

    #[test]
    fn promotion_dependencies_must_arrive_by_dtz() -> Result<()> {
        let mut targets = Vec::new();
        target("KRPvKR").plan(&mut targets);
        let classes = targets.iter().map(|&t| (t.key(), t)).collect();
        let promotions = targets
            .iter()
            .filter(|t| matches!(t, Target::Triple(_)) && t.name() != "KRPvKR")
            .map(|t| format!("{}: [wdl]", t.name()))
            .collect::<Vec<_>>()
            .join(", ");
        let medium = format!("{{{promotions}}}");
        let early = example("{KRPvKR: [wdl, dtz]}", &medium, "{}")?;
        assert!(
            allocation(&early, &classes)
                .unwrap_err()
                .to_string()
                .contains("requires")
        );
        let split = example("{KRPvKR: [wdl]}", &medium, "{KRPvKR: [dtz]}")?;
        let placement = allocation(&split, &classes)?;
        let id = target("KRPvKR").key();
        assert_eq!(placement[&id].wdl, 0);
        assert_eq!(placement[&id].dtz, Some(2));
        assert_eq!(placement[&target("KQRvKR").key()].wdl, 1);
        assert!(allocation(&example("{KRPvKR: [wdl]}", "{}", "{}")?, &classes).is_err());
        Ok(())
    }

    #[test]
    fn piece_counts_come_from_the_plan() -> Result<()> {
        let mut plan: Plan =
            serde_yaml_ng::from_str("small: {pieces: [3]}\nmedium: {pieces: [4]}\nlarge: {}")?;
        let t = target("KRvKR");
        let classes = BTreeMap::from([(t.key(), t)]);
        assert_eq!(allocation(&plan, &classes)?[&t.key()].wdl, 1);
        plan.pieces.clear();
        assert!(allocation(&plan, &classes).is_err());
        Ok(())
    }

    #[test]
    fn selects_only_the_required_prefix() {
        let dir = Path::new("one");
        for (i, name) in NAMES.iter().enumerate() {
            assert_eq!(
                format::files(&path(dir, name).unwrap()),
                LAYERS[..=i].iter().map(|f| dir.join(f)).collect::<Vec<_>>()
            );
        }
        assert!(path(dir, "other").is_err());
    }

    #[test]
    #[ignore = "requires complete five-piece coverage or the installed family"]
    fn nested_payloads_and_repacking() -> Result<()> {
        fn fingerprints(path: &Path) -> Result<BTreeMap<(usize, u32, usize), blake3::Hash>> {
            let tb = Tablebase::load(path)?;
            let mut records = BTreeMap::new();
            for (layer, data) in tb.streams().enumerate() {
                for r in format::records(data) {
                    let r = r?;
                    let part = if r.kind == format::Kind::Slices {
                        layer
                    } else {
                        0
                    };
                    assert!(
                        records
                            .insert((r.key, r.kind as u32, part), blake3::hash(&data[r.whole]))
                            .is_none()
                    );
                }
            }
            Ok(records)
        }
        let input = crate::installed_archive(&workspace_root().join("data/tablebase"));
        let stage = std::env::temp_dir().join(format!("repack-{}", fastrand::u64(..)));
        fs::create_dir(&stage)?;
        let result = (|| -> Result<()> {
            let mut plan = Plan::workspace()?;
            let max = Tablebase::load(&input)?.max_pieces();
            plan.classes.retain(|name, _| name.len() <= max + 1);
            for (name, c) in &mut plan.classes {
                if name.len() == 6 {
                    c.wdl = Some(1);
                    if c.dtz.is_some() {
                        c.dtz = Some(2)
                    }
                }
            }
            plan.classes.get_mut("KQPvKQ").unwrap().wdl = Some(0);
            pack_plan(&input, &stage, &plan)?;
            let mut seen = BTreeMap::new();
            let mut size = 0;
            let hashes = || {
                LAYERS.map(|name| {
                    blake3::Hasher::new()
                        .update_reader(File::open(stage.join(name)).unwrap())
                        .unwrap()
                        .finalize()
                })
            };
            let expected = hashes();
            for name in LAYERS {
                let path = stage.join(name);
                size += path.metadata()?.len();
                assert_eq!(size, format::size(&path)?);
                assert!(size <= format::LIMIT);
                let records = fingerprints(&path)?;
                assert!(records.len() > seen.len());
                assert!(seen.iter().all(|(k, v)| records.get(k) == Some(v)));
                seen = records;
            }
            assert_eq!(seen, fingerprints(&input)?);
            let large = stage.join("large.wdl");
            // Split both direct rows and ordinary packets. The small
            // tier must answer WDL even when promotion tables are absent.
            plan.classes.get_mut("KQPvKQ").unwrap().wdl = Some(1);
            for name in ["KRPvKR", "KPPvKP", "KBPvKP"] {
                plan.classes.get_mut(name).unwrap().wdl = Some(0);
            }
            pack_plan(&large, &stage, &plan)?;
            for name in LAYERS {
                let tb = Tablebase::load(stage.join(name))?;
                let distance = name == "large.wdl";
                if name == "small.wdl" {
                    assert_eq!(tb.has_dtz(target("KQPvKP").key()), None);
                }
                for (material, fen, plies) in [
                    ("KRPvKR", "8/6k1/8/3R3p/8/8/1K6/7r b - - 0 81", 23),
                    ("KPPvKP", "8/3P4/5k2/p7/4P3/7K/8/8 w - - 0 95", 1),
                    ("KBPvKP", "8/3P4/5k2/p7/6B1/7K/8/8 w - - 0 95", 1),
                ] {
                    let pos = fen
                        .parse::<shakmaty::fen::Fen>()?
                        .into_position(shakmaty::CastlingMode::Standard)?;
                    assert_eq!(tb.has_dtz(target(material).key()), Some(distance));
                    assert_eq!(tb.probe_wdl(&pos), Ok(tablebase_probe::Wdl::Win));
                    assert_eq!(tb.probe_dtz(&pos), distance.then_some(plies));
                }
            }
            assert_eq!(fingerprints(&large)?, seen);
            assert_ne!(hashes(), expected);
            for name in ["KRPvKR", "KPPvKP", "KBPvKP"] {
                plan.classes.get_mut(name).unwrap().wdl = Some(1);
            }
            plan.classes.get_mut("KQPvKQ").unwrap().wdl = Some(0);
            pack_plan(&large, &stage, &plan)?;
            assert_eq!(hashes(), expected);
            Ok(())
        })();
        fs::remove_dir_all(stage)?;
        result
    }
}
