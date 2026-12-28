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

#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields, default)]
pub struct Tier {
    pub pieces: Vec<usize>,
    pub classes: Vec<String>,
    pub wdl: Vec<String>,
    pub dtz: Vec<String>,
    pub slices: BTreeMap<String, Slices>,
    pub slice_dtz: BTreeMap<String, Distances>,
    pub regions: BTreeMap<String, Vec<Vec<String>>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    pub move_dependencies_forward: bool,
    pub small: Tier,
    pub medium: Tier,
    pub large: Tier,
}

impl Plan {
    pub fn workspace() -> io::Result<Self> {
        Self::load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../config.yaml"))
    }
    pub fn distances(&self, name: &str) -> bool {
        self.tiers().iter().any(|t| t.dtz.iter().any(|n| n == name))
    }
    pub fn load(path: &Path) -> io::Result<Self> {
        serde_yaml_ng::from_slice(&std::fs::read(path)?).map_err(io::Error::other)
    }
    pub fn tiers(&self) -> [&Tier; 3] {
        [&self.small, &self.medium, &self.large]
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
