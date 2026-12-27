//! A material class and its distances move together. Earlier layers must
//! include every capture and promotion dependency of their chosen classes.
use crate::{Result, workspace_root};
use serde::Deserialize;
use std::{
    collections::BTreeMap,
    fs::{self, File},
    path::{Path, PathBuf},
};
use tablebase_3::Target;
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

#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields, default)]
struct Plan {
    small: Vec<String>,
    medium: Vec<String>,
    large: Vec<String>,
}

fn classes(tb: &Tablebase) -> Result<BTreeMap<usize, Target>> {
    // The bare kings, lone minor and single pawn classes have no disk record.
    let mut classes = BTreeMap::new();
    for pieces in tb.material_classes() {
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

impl Plan {
    fn allocation(&self, classes: &BTreeMap<usize, Target>) -> Result<BTreeMap<usize, usize>> {
        let mut explicit = BTreeMap::new();
        for (i, names) in [&self.small, &self.medium, &self.large]
            .into_iter()
            .enumerate()
        {
            for name in names {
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
            let default = match t {
                Target::Slider(_) | Target::Pair(_) => 0,
                Target::Triple(_) => 1,
                Target::Quad(_) => 2,
            };
            let tier = explicit.get(&key).copied().unwrap_or(default);
            let mut order = Vec::new();
            t.plan(&mut order);
            for dep in order {
                if !classes.contains_key(&dep.key()) {
                    return Err(format!("{} requires {}", t.name(), dep.name()).into());
                }
                if explicit.get(&dep.key()).is_some_and(|&d| d > tier) {
                    return Err(format!(
                        "{} requires {} in {} or earlier",
                        t.name(),
                        dep.name(),
                        NAMES[tier]
                    )
                    .into());
                }
                let entry = allocation.entry(dep.key()).or_insert(tier);
                *entry = (*entry).min(tier);
            }
        }
        Ok(allocation)
    }
}

fn write(tb: &Tablebase, dir: &Path, plan: &Plan) -> Result<()> {
    let classes = classes(tb)?;
    let allocation = plan.allocation(&classes)?;
    // Use solver order, independent of the previous tier assignment. Moving
    // a class out and back must reproduce exactly the original layer hashes.
    let mut sections: [BTreeMap<_, _>; 3] = Default::default();
    for data in tb.streams() {
        for record in format::records(data) {
            let r = record?;
            let order = match classes[&r.key] {
                Target::Slider(m) => (1, 0, !m.key()),
                Target::Pair(m) => (2, m.pawns(), m.key()),
                Target::Triple(m) => (3, m.pawns(), m.key()),
                Target::Quad(m) => (4, m.pawns(), m.key()),
            };
            let key = (order, r.kind == format::Kind::Distances);
            if sections[allocation[&r.key]]
                .insert(key, &data[r.whole])
                .is_some()
            {
                return Err("duplicate material record".into());
            }
        }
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
            return Err(format!("family exceeds 1 GB ({size} bytes)").into());
        }
        Tablebase::load(&path)?;
        println!("{layer}: +{delta} bytes | {size} bytes cumulative");
    }
    Ok(())
}

/// Solvers can still stream a single ordinary archive. It is a temporary
/// intermediate, never another installed copy of the three tiers.
pub fn rebuild(dir: &Path, solve: impl FnOnce(&Path, &Path) -> Result<()>) -> Result<()> {
    let stage = dir.join(format!(".solve-{}", std::process::id()));
    fs::create_dir(&stage)?;
    let archive = stage.join("solved.wdl");
    let result = solve(&stage, &archive)
        .and_then(|_| pack(&archive, dir, &workspace_root().join("tiers.json")));
    fs::remove_dir_all(stage)?;
    result
}

pub fn pack(input: &Path, dir: &Path, config: &Path) -> Result<()> {
    let plan = serde_json::from_slice(&fs::read(config)?)?;
    let tb = Tablebase::load(input)?;
    fs::create_dir_all(dir)?;
    // One publisher per installation. Keep hard links for rollback if
    // any destination cannot be replaced. Never edit a mapped file.
    let stage = dir.join(".pack");
    fs::create_dir(&stage)?;
    let result = (|| -> Result<()> {
        write(&tb, &stage, &plan)?;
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
    const HELP: &str =
        "Usage: tablebase-3 generate --tiers [--tables FILE] [--plan FILE] [--out DIR]
Partition the active archive into nested layers without solving positions.
Default plan: tiers.json. Four pieces and below start in small, five in
medium, six in large. Named classes override these defaults, bringing all
dependencies forward. The only size limit is 1 GB across all three files.";
    let mut input = default;
    let mut output = dir;
    let mut plan = workspace_root().join("tiers.json");
    if matches!(args,[a] if a=="--help"||a=="-h") {
        println!("{HELP}");
        return Ok(());
    }
    for pair in args.chunks(2) {
        let [flag, value] = pair else {
            return Err(HELP.into());
        };
        match flag.as_str() {
            "--tables" => input = Path::new(value),
            "--out" => output = Path::new(value),
            "--plan" => plan = value.into(),
            _ => return Err(HELP.into()),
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
        let mut plan = Plan {
            small: vec!["KRPvKR".into()],
            ..Plan::default()
        };
        let placement = plan.allocation(&classes).unwrap();
        for name in ["KRPvKR", "KQRvKR", "KRNvKR", "KRvKR"] {
            assert_eq!(placement[&target(name).key()], 0);
        }
        assert_eq!(placement[&target("KQPvKQ").key()], 1);
        plan.large.push("KRNvKR".into());
        assert!(plan.allocation(&classes).is_err());
        plan.large = vec!["KRvKRP".into()];
        assert!(plan.allocation(&classes).is_err());
        plan.large = vec!["KPPvKP".into()];
        assert!(plan.allocation(&classes).is_err());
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
            let config = stage.join("alternative.json");
            let original = r#"{"small":["KQPvKQ"],"large":["KPPPvK"]}"#;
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
            fs::write(&config, r#"{"small":["KRPvKR"],"large":["KPPPvK"]}"#)?;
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
