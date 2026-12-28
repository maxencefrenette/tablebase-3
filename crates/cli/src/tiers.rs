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

trait Allocation {
    fn allocation(&self, classes: &BTreeMap<usize, Target>) -> Result<BTreeMap<usize, usize>>;
    fn overrides(
        &self,
        allocation: &BTreeMap<usize, usize>,
    ) -> Result<BTreeMap<(usize, bool), usize>>;
}
impl Allocation for Plan {
    fn allocation(&self, classes: &BTreeMap<usize, Target>) -> Result<BTreeMap<usize, usize>> {
        let mut defaults = BTreeMap::new();
        let mut explicit = BTreeMap::new();
        for (i, tier) in [&self.small, &self.medium, &self.large]
            .into_iter()
            .enumerate()
        {
            for &count in &tier.pieces {
                if !(3..=10).contains(&count) {
                    return Err(format!("unsupported piece count {count}").into());
                }
                if defaults.insert(count, i).is_some() {
                    return Err(format!("{count} pieces listed more than once").into());
                }
            }
            for name in tier.classes.iter().chain(tier.slices.keys()) {
                let target = Target::from_pieces(&crate::positions::material(name)?)?;
                if !classes.contains_key(&target.key()) {
                    return Err(format!("{name} is missing from the input archive").into());
                }
                if explicit.insert(target.key(), i).is_some() {
                    return Err(format!("{name} listed more than once").into());
                }
            }
        }
        let mut allocation = BTreeMap::new();
        for (&key, &t) in classes {
            let count = match t {
                Target::Slider(_) => 3,
                Target::Pair(_) => 4,
                Target::Triple(_) => 5,
                Target::Quad(_) => 6,
            };
            let &tier = explicit
                .get(&key)
                .or_else(|| defaults.get(&count))
                .ok_or_else(|| format!("no tier for {} ({count} pieces)", t.name()))?;
            if count == 3 && tier != 0 {
                return Err(format!("{} is required in the base archive", t.name()).into());
            }
            allocation.insert(key, tier);
        }
        for (&key, &t) in classes {
            let tier = allocation[&key];
            let mut order = Vec::new();
            t.plan(&mut order);
            for dep in order {
                let entry = allocation
                    .get_mut(&dep.key())
                    .ok_or_else(|| format!("{} requires {}", t.name(), dep.name()))?;
                if *entry > tier
                    && (!self.move_dependencies_forward || explicit.contains_key(&dep.key()))
                {
                    return Err(format!(
                        "{} requires {} in {} or earlier",
                        t.name(),
                        dep.name(),
                        NAMES[tier]
                    )
                    .into());
                }
                *entry = (*entry).min(tier);
            }
        }
        Ok(allocation)
    }

    // Only a WDL probe can skip quiet promotions. Winning distances also
    // inspect the outcomes of promoted positions. Keep the original class
    // plan as the earliest point where all those answers are available.
    fn overrides(
        &self,
        allocation: &BTreeMap<usize, usize>,
    ) -> Result<BTreeMap<(usize, bool), usize>> {
        let mut changes = BTreeMap::new();
        for (i, tier) in [&self.small, &self.medium, &self.large]
            .into_iter()
            .enumerate()
        {
            for (distance, list) in [(false, &tier.wdl), (true, &tier.dtz)] {
                for name in list {
                    let t = Target::from_pieces(&crate::positions::material(name)?)?;
                    let key = t.key();
                    if !matches!(t, Target::Triple(_)) {
                        return Err(
                            format!("only five-piece records can move separately: {name}").into(),
                        );
                    }
                    let &full = allocation
                        .get(&key)
                        .ok_or_else(|| format!("{name} is missing from the input archive"))?;
                    if distance {
                        if i < full {
                            return Err(format!("place {name} DTZ with or after the class").into());
                        }
                    } else {
                        if i >= full {
                            return Err(format!("place {name} WDL before the class").into());
                        }
                        // Captures (including promotion captures) still need
                        // their four-piece outcomes in this prefix.
                        let mut deps = Vec::new();
                        t.plan(&mut deps);
                        for dep in deps {
                            if matches!(dep, Target::Pair(_)) && allocation[&dep.key()] > i {
                                return Err(format!(
                                    "{name} WDL requires {} in {} or earlier",
                                    dep.name(),
                                    NAMES[i]
                                )
                                .into());
                            }
                        }
                    }
                    if changes.insert((key, distance), i).is_some() {
                        return Err(format!("duplicate record override for {name}").into());
                    }
                }
            }
        }
        Ok(changes)
    }
}

fn write(tb: &Tablebase, dir: &Path, plan: &Plan) -> Result<()> {
    plan.check_slices(tb)?;
    let classes = classes(tb)?;
    let allocation = plan.allocation(&classes)?;
    let mut overrides = plan.overrides(&allocation)?;
    // Use solver order, independent of the previous tier assignment. Moving
    // a class out and back must reproduce exactly the original layer hashes.
    let mut sections: [BTreeMap<_, _>; 3] = Default::default();
    for data in tb.streams() {
        for record in format::records(data) {
            let r = record?;
            if r.kind == format::Kind::Sparse {
                let name = tablebase_probe::material_name(&tablebase_probe::sparse::pieces(r.key)?);
                let layer = plan
                    .tiers()
                    .iter()
                    .position(|t| t.regions.contains_key(&name))
                    .ok_or_else(|| format!("missing region allocation for {name}"))?;
                sections[layer].insert(((5, 0, r.key), false), &data[r.whole]);
                continue;
            }
            let order = match classes[&r.key] {
                Target::Slider(m) => (1, 0, !m.key()),
                Target::Pair(m) => (2, m.pawns(), m.key()),
                Target::Triple(m) => (3, m.pawns(), m.key()),
                Target::Quad(m) => (4, m.pawns(), m.key()),
            };
            let key = (order, r.kind == format::Kind::Distances);
            let layer = match overrides.remove(&(r.key, key.1)) {
                Some(_) if r.kind == format::Kind::Dense => {
                    return Err("dense WDL and DTZ cannot be split".into());
                }
                Some(layer) => layer,
                None => allocation[&r.key],
            };
            if sections[layer].insert(key, &data[r.whole]).is_some() {
                return Err("duplicate material record".into());
            }
        }
    }
    if let Some(((key, _), _)) = overrides.first_key_value() {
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
        for &section in sections[i].values() {
            writer.append(section)?;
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
Default plan: config.yaml. Each tier lists piece counts and optional classes.
Named classes override piece counts. Set move_dependencies_forward to false
to reject missing prerequisites in earlier tiers. For five-piece classes,
wdl lists outcomes to load earlier and dtz lists the distances included at that tier.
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

    #[test]
    fn moving_a_class_brings_its_dependencies_with_it() {
        let mut targets = Vec::new();
        target("KRPvKR").plan(&mut targets);
        target("KQPvKQ").plan(&mut targets);
        let classes = targets.into_iter().map(|t| (t.key(), t)).collect();
        let mut plan: Plan = serde_yaml_ng::from_str(
            "move_dependencies_forward: true\nsmall: {pieces: [3,4], classes: [KRPvKR]}\nmedium: {pieces: [5]}\nlarge: {pieces: [6]}"
        ).unwrap();
        let placement = plan.allocation(&classes).unwrap();
        for name in ["KRPvKR", "KQRvKR", "KRNvKR", "KRvKR"] {
            assert_eq!(placement[&target(name).key()], 0);
        }
        assert_eq!(placement[&target("KQPvKQ").key()], 1);
        plan.move_dependencies_forward = false;
        assert!(plan.allocation(&classes).is_err());
        plan.move_dependencies_forward = true;
        plan.large.classes.push("KRNvKR".into());
        assert!(plan.allocation(&classes).is_err());
        plan.large.classes = vec!["KRvKRP".into()];
        assert!(plan.allocation(&classes).is_err());
        plan.large.classes = vec!["KPPvKP".into()];
        assert!(plan.allocation(&classes).is_err());
    }

    #[test]
    fn separate_records_keep_capture_dependencies_and_layer_order() -> Result<()> {
        let mut targets = Vec::new();
        target("KPPvKP").plan(&mut targets);
        let classes = targets.into_iter().map(|t| (t.key(), t)).collect();
        let mut plan: Plan = serde_yaml_ng::from_str(
            "move_dependencies_forward: true
small: {pieces: [3,4], wdl: [KPPvKP]}
medium: {pieces: [5]}
large: {pieces: [6], dtz: [KPPvKP]}",
        )?;
        let mut allocation = plan.allocation(&classes)?;
        let changes = plan.overrides(&allocation)?;
        let id = target("KPPvKP").key();
        assert_eq!(changes[&(id, false)], 0);
        assert_eq!(changes[&(id, true)], 2);
        assert_eq!(allocation[&target("KQPvKP").key()], 1);
        plan.small.wdl.push("KPvKPP".into());
        assert!(plan.overrides(&allocation).is_err());
        plan.small.wdl.pop();
        plan.small.dtz.push("KPPvKP".into());
        assert!(plan.overrides(&allocation).is_err());
        plan.small.dtz.clear();
        allocation.insert(target("KPPvK").key(), 1);
        assert!(plan.overrides(&allocation).is_err());
        Ok(())
    }

    #[test]
    fn piece_counts_come_from_the_plan() -> Result<()> {
        let mut plan: Plan = serde_yaml_ng::from_str(
            "move_dependencies_forward: true\nsmall: {pieces: [3]}\nmedium: {pieces: [4]}\nlarge: {pieces: [5,6]}",
        )?;
        let t = target("KRvKR");
        let classes = BTreeMap::from([(t.key(), t)]);
        assert_eq!(plan.allocation(&classes)?[&t.key()], 1);
        plan.small.pieces.push(4);
        assert!(plan.allocation(&classes).is_err());
        plan.small.pieces.clear();
        plan.medium.pieces.clear();
        assert!(plan.allocation(&classes).is_err());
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
        fn fingerprints(path: &Path) -> Result<BTreeMap<(usize, u32), blake3::Hash>> {
            let tb = Tablebase::load(path)?;
            let mut records = BTreeMap::new();
            for data in tb.streams() {
                for r in format::records(data) {
                    let r = r?;
                    assert!(
                        records
                            .insert((r.key, r.kind as u32), blake3::hash(&data[r.whole]))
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
            // Keep one class in large even when using a five-piece fixture.
            let config = stage.join("alternative.yaml");
            let original = "move_dependencies_forward: true
small: {pieces: [3, 4], classes: [KQPvKQ]}
medium: {pieces: [5]}
large: {pieces: [6], classes: [KPPPvK]}
";
            fs::write(&config, original)?;
            pack(&input, &stage, &config)?;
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
            let split = "move_dependencies_forward: true
small: {pieces: [3,4], wdl: [KRPvKR, KPPvKP, KBPvKP]}
medium: {pieces: [5]}
large: {pieces: [6], dtz: [KRPvKR, KPPvKP, KBPvKP]}";
            fs::write(&config, split)?;
            pack(&large, &stage, &config)?;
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
            fs::write(&config, original.replace("KQPvKQ", "KRPvKR"))?;
            pack(&large, &stage, &config)?;
            assert_ne!(hashes(), expected);
            fs::write(&config, original)?;
            pack(&large, &stage, &config)?;
            assert_eq!(hashes(), expected);
            Ok(())
        })();
        fs::remove_dir_all(stage)?;
        result
    }
}
