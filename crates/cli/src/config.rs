use serde::Deserialize;
use shakmaty::{
    Color::*,
    Piece,
    Role::{self, King},
};
use std::{collections::BTreeMap, io, path::Path};

#[derive(Deserialize, Debug)]
#[serde(untagged)]
pub enum Slices {
    All(String),
    Files(BTreeMap<String, String>),
}

#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields, default)]
pub struct Distances {
    pub dark: String,
    pub light: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
enum Record {
    Wdl,
    Dtz,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Selection {
    Records(Vec<Record>),
    Partial(Partial),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Partial {
    wdl: Option<Slices>,
    dtz: Option<Distances>,
    regions: Option<Vec<Vec<String>>>,
}

#[derive(Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
struct Tier {
    pieces: Vec<usize>,
    classes: BTreeMap<String, Selection>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Family {
    small: Tier,
    medium: Tier,
    large: Tier,
}

#[derive(Default)]
pub struct Class {
    pub wdl: Option<usize>,
    pub dtz: Option<usize>,
    pub slices: BTreeMap<usize, Slices>,
    pub colors: Option<Distances>,
    pub regions: Option<Vec<Vec<String>>>,
}

/// Compile the incremental layers into one lookup per material for the solvers.
#[derive(Deserialize)]
#[serde(try_from = "Family")]
pub struct Plan {
    pub pieces: BTreeMap<usize, usize>,
    pub classes: BTreeMap<String, Class>,
}

impl TryFrom<Family> for Plan {
    type Error = String;
    fn try_from(f: Family) -> Result<Self, String> {
        let mut plan = Self {
            pieces: BTreeMap::new(),
            classes: BTreeMap::new(),
        };
        for (i, tier) in [f.small, f.medium, f.large].into_iter().enumerate() {
            for n in tier.pieces {
                if !matches!(n, 3 | 4) || plan.pieces.insert(n, i).is_some() {
                    return Err(format!("pieces accepts 3 and 4 once each, got {n}"));
                }
            }
            for (name, selection) in tier.classes {
                let pieces = material(&name)?;
                let n = pieces.len();
                if !(5..=10).contains(&n) || tablebase_probe::material_name(&pieces) != name {
                    return Err(format!("expected a canonical 5–10 piece class, got {name}"));
                }
                let c = plan.classes.entry(name.clone()).or_default();
                let mut add = |record| match record {
                    Record::Wdl if c.wdl.replace(i).is_some() => {
                        Err(format!("duplicate WDL for {name}"))
                    }
                    Record::Dtz if c.dtz.replace(i).is_some() => {
                        Err(format!("duplicate DTZ for {name}"))
                    }
                    _ => Ok(()),
                };
                match selection {
                    Selection::Records(records) if n == 5 && !records.is_empty() => {
                        for r in records {
                            add(r)?
                        }
                    }
                    Selection::Partial(p) if n >= 6 => {
                        if let Some(regions) = p.regions {
                            if regions.is_empty() || p.wdl.is_some() || p.dtz.is_some() {
                                return Err(format!("expected regions alone for {name}"));
                            }
                            add(Record::Wdl)?;
                            c.regions = Some(regions);
                        } else {
                            if n != 6 || (p.wdl.is_none() && p.dtz.is_none()) {
                                return Err(format!("expected pawn slices for {name}"));
                            }
                            if let Some(s) = p.wdl {
                                // Each tier can add disjoint pawn-file groups. Dependencies
                                // must be present when the first group becomes available.
                                if c.regions.is_some() {
                                    return Err(format!(
                                        "cannot mix regions with slices for {name}"
                                    ));
                                }
                                c.slices.insert(i, s);
                            }
                            if let Some(d) = p.dtz {
                                if d.dark.trim().is_empty() && d.light.trim().is_empty() {
                                    return Err(format!("empty DTZ selection for {name}"));
                                }
                                add(Record::Dtz)?;
                                c.colors = Some(d);
                            }
                            if !c.slices.is_empty() {
                                c.wdl.get_or_insert(i);
                            }
                        }
                    }
                    _ => {
                        return Err(format!(
                            "expected a record list for five pieces or partial coverage for larger classes, got {name}"
                        ));
                    }
                }
                if c.wdl.is_none() || (c.colors.is_some() && c.slices.is_empty()) {
                    return Err(format!("{name} DTZ needs WDL in this tier or earlier"));
                }
            }
        }
        Ok(plan)
    }
}

impl Plan {
    pub fn workspace() -> io::Result<Self> {
        Self::load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../config.yaml"))
    }
    pub fn distances(&self, name: &str) -> bool {
        self.classes.get(name).is_some_and(|c| c.dtz.is_some())
    }
    pub fn load(path: &Path) -> io::Result<Self> {
        serde_yaml_ng::from_slice(&std::fs::read(path)?).map_err(io::Error::other)
    }
}

pub fn material(name: &str) -> Result<Vec<Piece>, &'static str> {
    let invalid = "expected a table like KQvKR, KBNvK or KPvK";
    let name = name.to_ascii_uppercase();
    let (white, black) = name.split_once('V').ok_or(invalid)?;
    if white.len() > 16 || black.len() > 16 {
        return Err(invalid);
    }
    let mut pieces = Vec::new();
    for (side, color) in [(white, White), (black, Black)] {
        if side.matches('P').count() > 8 {
            return Err(invalid);
        }
        pieces.push(King.of(color));
        for c in side.strip_prefix('K').ok_or(invalid)?.chars() {
            let role = Role::from_char(c).filter(|&r| r != King).ok_or(invalid)?;
            pieces.push(role.of(color));
        }
    }
    Ok(pieces)
}
