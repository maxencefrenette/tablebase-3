//! Immutable benchmark records. Store sparse probe lists per game and
//! rebuild the reverse bitsets on load. Bit 2*i is candidate White.
use super::{Game, Result, material};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
};
use tablebase_probe::{Tablebase, format, material_name};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    pub pairs: usize,
    pub skip: usize,
    pub seed: u64,
    pub filter: Option<String>,
    pub captures_only: bool,
    #[serde(default)]
    pub no_underpromotions: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            pairs: 2500,
            skip: 0,
            seed: 42,
            filter: None,
            captures_only: false,
            no_underpromotions: false,
        }
    }
}

#[derive(Serialize, Deserialize)]
pub struct Cache {
    pub settings: Settings,
    pub engine: String,
    pub book: String,
    pub database: String,
    #[serde(default)]
    pub layers: usize,
    #[serde(default)]
    pub baseline: Option<String>,
    #[serde(default)]
    pub replay: Option<String>,
    pub bytes: u64,
    pub tables: BTreeMap<String, String>,
    #[serde(default)]
    pub measured: Option<Vec<usize>>,
    pub games: Vec<Game>,
}

pub fn directory() -> PathBuf {
    crate::workspace_root().join("data/elo/cache")
}

pub fn path(name: &str) -> Result<PathBuf> {
    if name.is_empty()
        || !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_-.".contains(&b))
    {
        return Err("use a cache name containing letters, digits, dash, dot or underscore".into());
    }
    Ok(directory().join(format!("{name}.json")))
}

pub fn hash(path: &Path) -> Result<String> {
    let mut h = blake3::Hasher::new();
    h.update_reader(File::open(path)?)?;
    Ok(h.finalize().to_hex().to_string())
}

/// Bind saved matches and checkpoints to all of the bytes used for play.
pub fn archive_hash(path: &Path) -> Result<String> {
    let mut h = blake3::Hasher::new();
    for part in format::files(path) {
        h.update_reader(File::open(part)?)?;
    }
    Ok(h.finalize().to_hex().to_string())
}

pub fn payloads(tb: &Tablebase) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    tb.visit_payloads(|name, wdl, dtz| {
        // A class can gain another WDL record in a later tier. Include
        // every layer so a change to an earlier group cannot be hidden.
        let key = format!("w:{name}");
        let mut hash = blake3::Hasher::new();
        if let Some(previous) = map.get(&key) {
            hash.update(String::as_bytes(previous));
        }
        map.insert(key, hash.update(wdl).finalize().to_hex().to_string());
        if let Some(d) = dtz {
            map.insert(format!("d:{name}"), blake3::hash(d).to_hex().to_string());
        }
    });
    map
}

// Version the match rules, clock, UCI settings and trace protocol together.
pub(super) const VERSION: &str = "tb3-v3/1000+10ms/hash4/threads1/max7";
impl Cache {
    pub fn load(name: &str) -> Result<Self> {
        let bytes = fs::read(path(name)?).map_err(|e| format!("cannot load {name}: {e}"))?;
        let pos = bytes
            .iter()
            .position(|&b| b == b'\n')
            .ok_or("invalid benchmark cache")?;
        let (header, data) = (&bytes[..pos], &bytes[pos + 1..]);
        if header != format!("{VERSION} {}", blake3::hash(data)).as_bytes() {
            return Err("incompatible or damaged cache, rebuild with --save".into());
        }
        let c: Self = serde_json::from_slice(data)?;
        if c.layers > format::LAYERS.len()
            || c.games.len() != 2 * c.settings.pairs
            || c.games.iter().any(|g| g.points > 2)
        {
            return Err("invalid cache game count or score".into());
        }
        Ok(c)
    }
    // Sparse screens also retain unplayed games for the coverage index.
    pub fn measured_games(self) -> impl Iterator<Item = (usize, Game)> {
        let offset = self.settings.skip * 2;
        self.games
            .into_iter()
            .enumerate()
            .filter(move |(i, _)| {
                self.measured
                    .as_ref()
                    .is_none_or(|v| v.binary_search(&(i / 2)).is_ok())
            })
            .map(move |(i, g)| (i + offset, g))
    }
    pub fn snapshot(&self) -> PathBuf {
        if self.layers > 1 {
            directory()
                .join(&self.database)
                .join(format::LAYERS[self.layers - 1])
        } else {
            directory().join(format!("{}.wdl", self.database))
        }
    }
    pub fn save(&self, name: &str, table: &Path) -> Result<()> {
        let file = path(name)?;
        fs::create_dir_all(directory())?;
        // Timed comparisons replay both versions. Share identical snapshots.
        let snapshot = self.snapshot();
        if !snapshot.exists() {
            fs::create_dir_all(snapshot.parent().unwrap())?;
            for (src, dst) in format::files(table).iter().zip(format::files(&snapshot)) {
                if dst.exists() {
                    continue;
                }
                // Immutable layers are published by rename. Linking them keeps
                // named benchmark snapshots from duplicating the entire family.
                if fs::hard_link(src, &dst).is_err() && !dst.exists() {
                    let tmp = dst.with_extension(format!("{}.tmp", std::process::id()));
                    fs::copy(src, &tmp)?;
                    fs::rename(tmp, dst)?;
                }
            }
        }
        if archive_hash(&snapshot)? != self.database {
            return Err("corrupt snapshot or tables changed during benchmark".into());
        }
        let data = serde_json::to_vec(self)?;
        // Leave no partial final cache if writing runs out of disk space.
        let tmp = file.with_extension(format!("{}.tmp", std::process::id()));
        let mut out = File::create_new(&tmp)?;
        let mut publish = || -> Result<()> {
            writeln!(out, "{VERSION} {}", blake3::hash(&data))?;
            out.write_all(&data)?;
            out.sync_all()?;
            fs::hard_link(&tmp, &file)?;
            Ok(())
        };
        let result = publish();
        fs::remove_file(tmp)?;
        result?;
        println!("Saved {}", file.display());
        Ok(())
    }

    pub fn validate(&self, settings: &Settings, engine: &str, book: &str) -> Result<()> {
        if self.engine != engine || self.book != book || &self.settings != settings {
            return Err("cache mismatch: engine, book, selection or time control changed".into());
        }
        Ok(())
    }

    pub fn changes(
        &self,
        declared: &str,
        new: &BTreeMap<String, String>,
    ) -> Result<BTreeSet<String>> {
        let mut keys = BTreeSet::new();
        for item in declared.split(',') {
            let (kind, raw) = item.split_once(':').unwrap_or(("", item));
            let pieces = material(raw)?;
            if pieces.len() > 10 {
                return Err("coverage is limited to ten pieces".into());
            }
            let name = material_name(&pieces);
            match kind {
                "dtz" => {
                    keys.insert(format!("d:{name}"));
                }
                "wdl" | "" => {
                    keys.insert(format!("w:{name}"));
                    if kind.is_empty() {
                        keys.insert(format!("d:{name}"));
                    }
                }
                _ => return Err("expected NAME, wdl:NAME or dtz:NAME".into()),
            }
        }
        // Never trust an incomplete declaration when payloads differ.
        for key in different(&self.tables, new) {
            if keys.insert(key.clone()) {
                println!("Including additional changed payload {key}");
            }
        }
        // A saved search cannot have attempted materials above its trace ceiling.
        let limit = self
            .tables
            .keys()
            .filter_map(|k| k.strip_prefix("w:"))
            .map(|n| n.len() - 1)
            .max()
            .unwrap_or(0)
            .max(7);
        if keys.iter().any(|k| k.len() > limit + 3) {
            return Err("change exceeds saved trace coverage, run a full benchmark".into());
        }
        Ok(keys)
    }
}

fn different(a: &BTreeMap<String, String>, b: &BTreeMap<String, String>) -> BTreeSet<String> {
    a.keys()
        .chain(b.keys())
        .filter(|k| a.get(*k) != b.get(*k))
        .cloned()
        .collect()
}

// A DTZ probe also reads WDL. "i" denotes internal WDL lookups.
fn probe_keys(keys: &BTreeSet<String>) -> BTreeSet<String> {
    let mut out = keys.clone();
    for key in keys {
        if let Some(name) = key.strip_prefix("w:") {
            out.insert(format!("d:{name}"));
            out.insert(format!("i:{name}"));
        }
    }
    out
}

#[derive(Default)]
pub struct Index(BTreeMap<String, Vec<u64>>);

impl Index {
    pub fn build(games: &[Game]) -> Self {
        let mut index = Self::default();
        for (i, g) in games.iter().enumerate() {
            for key in &g.coverage {
                let bits = index
                    .0
                    .entry(key.clone())
                    .or_insert_with(|| vec![0; games.len().div_ceil(64)]);
                bits[i / 64] |= 1 << (i % 64);
            }
        }
        index
    }
    pub fn affected(&self, keys: &BTreeSet<String>, n: usize) -> Vec<bool> {
        let mut union = vec![0u64; n.div_ceil(64)];
        for key in probe_keys(keys) {
            if let Some(bits) = self.0.get(&key) {
                for (dst, src) in union.iter_mut().zip(bits) {
                    *dst |= src;
                }
            }
        }
        (0..n)
            .map(|i| union[i / 64] & (1 << (i % 64)) != 0)
            .collect()
    }
    pub fn report(&self) {
        let mut rows: Vec<_> = self
            .0
            .iter()
            .map(|(k, bits)| (bits.iter().map(|b| b.count_ones()).sum::<u32>(), k))
            .collect();
        rows.sort_unstable_by(|a, b| b.cmp(a));
        println!("Games by attempted probe (w WDL, d DTZ, i internal WDL)");
        let mut out = std::io::stdout().lock();
        for (count, k) in rows {
            if writeln!(out, "{k}\t{count}").is_err() {
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> Cache {
        Cache {
            settings: Settings::default(),
            engine: "engine".into(),
            book: "book".into(),
            database: "hash".into(),
            layers: 1,
            baseline: None,
            replay: None,
            measured: None,
            bytes: 0,
            tables: BTreeMap::from([("d:KQvK".into(), "old".into())]),
            games: vec![],
        }
    }
    #[test]
    fn payload_and_declared_changes_are_unioned() -> Result<()> {
        let old = fixture();
        let new = BTreeMap::from([("w:KQvKR".into(), "new".into())]);
        let keys = old.changes("KRPvKrpp,dtz:krvkp", &new)?;
        assert_eq!(
            keys,
            BTreeSet::from(
                ["w:KQvKR", "d:KQvK", "w:KRPPvKRP", "d:KRPPvKRP", "d:KRvKP"].map(String::from)
            )
        );
        assert!(old.changes("KPPPPPPvK", &new).is_err());
        Ok(())
    }
    #[test]
    fn dependencies_and_bitset_boundaries() {
        let mut games = vec![Game::default(); 130];
        games[0].coverage = vec!["w:KQvK".into()];
        games[63].coverage = vec!["d:KQvK".into()];
        games[64].coverage = vec!["i:KQvK".into()];
        games[129].coverage = vec!["w:KQvKR".into(), "d:KQvK".into()];
        let index = Index::build(&games);
        let ids = |key: &str| {
            index
                .affected(&BTreeSet::from([key.to_owned()]), games.len())
                .iter()
                .enumerate()
                .filter_map(|(i, b)| b.then_some(i))
                .collect::<Vec<_>>()
        };
        assert_eq!(ids("d:KQvK"), [63, 129]);
        assert_eq!(ids("w:KQvK"), [0, 63, 64, 129]);
        assert!(ids("w:KQvKP").is_empty());
    }
    #[test]
    fn only_timed_settings_are_compatible() {
        let mut json = serde_json::to_value(Settings::default()).unwrap();
        assert!(json.get("nodes").is_none());
        assert!(serde_json::from_value::<Settings>(json.clone()).is_ok());
        json["nodes"] = 1000.into();
        assert!(serde_json::from_value::<Settings>(json).is_err());
    }
    #[test]
    fn reject_different_inputs() {
        let old = fixture();
        let mut cfg = old.settings.clone();
        assert!(old.validate(&cfg, "engine", "book").is_ok());
        assert!(old.validate(&cfg, "changed", "book").is_err());
        assert!(old.validate(&cfg, "engine", "changed").is_err());
        cfg.seed += 1;
        assert!(old.validate(&cfg, "engine", "book").is_err());
        assert!(path("../name").is_err());
    }
}
