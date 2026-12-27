//! Adapter for dense, two-bit tables. The file order and interleaved
//! side-to-move bit predate the common solver's plane layout.
use super::*;
use crate::{
    index::{Indexed, PLANE},
    material::Material,
};
use std::sync::LazyLock;

pub static CLASSES: LazyLock<Vec<Material<2>>> = LazyLock::new(|| {
    let mut classes = Material::<2>::classes();
    classes.sort_by_key(|m| {
        let [a, b] = m.0;
        (
            std::cmp::Reverse(a.role),
            std::cmp::Reverse(b.role),
            b.color == Black,
        )
    });
    classes
});

/// Translate a solver slot to the dense file order.
pub fn slot(i: usize) -> usize {
    i / PLANE * PLANE + (i % 4096) * 2 + (i / 4096) % 2
}

pub fn address(board: &Board, turn: Color) -> (usize, usize) {
    let (mat, i) = index::address::<2>(board, turn);
    static FILE_ORDER: LazyLock<[usize; Material::<2>::IDS]> = LazyLock::new(|| {
        let mut positions = [usize::MAX; Material::<2>::IDS];
        for (i, m) in CLASSES.iter().enumerate() {
            positions[m.id()] = i;
        }
        positions
    });
    (FILE_ORDER[mat.id()], slot(i))
}

#[derive(Default)]
pub(super) struct Dense(pub(super) Vec<Vec<u8>>);

/// Read a two-bit outcome, also used for transient promotion tables.
pub fn read(bits: &[u8], i: usize) -> Wdl {
    match (bits[i / 4] >> (2 * (i % 4))) & 3 {
        1 => Wdl::Win,
        2 => Wdl::Loss,
        _ => Wdl::Draw,
    }
}

impl Dense {
    pub(super) fn write(&self, dest: &mut Vec<u8>) {
        for table in &self.0 {
            dest.extend_from_slice(table);
        }
    }

    pub(super) fn load(mut bytes: &[u8]) -> io::Result<Self> {
        if bytes.len() != CLASSES.iter().map(|m| m.layout().len() / 4).sum::<usize>() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid four-man table size",
            ));
        }
        Ok(Self(
            CLASSES
                .iter()
                .map(|l| {
                    let (table, rest) = bytes.split_at(l.layout().len() / 4);
                    bytes = rest;
                    table.to_vec()
                })
                .collect(),
        ))
    }

    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl Tablebase {
    pub fn with_four(mut self, tables: Vec<Vec<u8>>) -> Self {
        assert_eq!(tables.len(), CLASSES.len());
        assert!(
            tables
                .iter()
                .zip(CLASSES.iter())
                .all(|(t, l)| t.len() == l.layout().len() / 4)
        );
        self.archive = None;
        self.four = Dense(tables);
        self.distances = None;
        self
    }

    pub(super) fn probe_four(&self, board: &Board, turn: Color) -> Result<Wdl, &'static str> {
        if self.four.0.is_empty() {
            return Err("four-man tablebase not loaded");
        }
        let (id, i) = address(board, turn);
        Ok(read(&self.four.0[id], i))
    }
}
