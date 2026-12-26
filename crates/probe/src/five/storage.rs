//! A four-man base plus individually selectable five-man sections.
//! Two bits per king row answer uniform rows without taking a lock.
//! Mixed rows and defender distances use independently compressed blocks.
//! Mapping the immutable file lets all match workers share its pages.
use super::{FRAME, IDS, Material, ROW, WDL_FRAME, coordinates};
use crate::{Tablebase, Wdl, distance};
use memmap2::Mmap;
use shakmaty::{Board, Color};
use std::{
    fs::File,
    io::{self, Write},
    ops::Range,
    path::Path,
    sync::Mutex,
};

pub const MAGIC: &[u8; 8] = b"TB5DTZ04";
const CACHE: usize = 16 * 1024 * 1024 / FRAME;

struct Section {
    material: Material,
    wdl: Range<usize>,
    rows: Vec<u8>,
    losses: Option<Range<usize>>,
}

struct Blocks {
    decoder: zstd::bulk::Decompressor<'static>,
    slots: Vec<(usize, Vec<u8>)>,
}

pub(crate) struct Archive {
    file: Mmap,
    sections: Vec<Option<Section>>,
    blocks: Mutex<Blocks>,
}

fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid five-man archive")
}

fn word(bytes: &[u8], i: usize) -> Option<usize> {
    Some(u32::from_le_bytes(bytes.get(i..i + 4)?.try_into().ok()?) as usize)
}

pub(crate) fn load(file: &File) -> io::Result<Tablebase> {
    // SAFETY: generated files are published by atomic rename. Like Stockfish's
    // other mapped data, the underlying file must remain immutable while in use.
    let data = unsafe { Mmap::map(file)? };
    let end = 12 + word(&data, 8).ok_or_else(invalid)?;
    let mut base = distance::load(
        data.get(12..end)
            .and_then(|b| b.strip_prefix(distance::MAGIC))
            .ok_or_else(invalid)?,
    )?;
    let classes = Material::classes();
    let mut sections: Vec<Option<Section>> = (0..IDS).map(|_| None).collect();
    let mut pos = end;
    while pos < data.len() {
        let id = word(&data, pos).ok_or_else(invalid)?;
        let Some(&material) = classes.iter().find(|m| m.id() == id) else {
            return Err(invalid());
        };
        let dtz = match word(&data, pos + 4) {
            Some(1) => true,
            Some(0) => false,
            _ => return Err(invalid()),
        };
        let len = word(&data, pos + 8).ok_or_else(invalid)?;
        pos += 12;
        let slots = material.layout().len();
        let blocks = slots.div_ceil(if dtz { FRAME } else { 4 * WDL_FRAME });
        let payload = data.get(pos..pos + len).ok_or_else(invalid)?;
        if word(payload, 0) != Some(4 * (blocks + 1)) {
            return Err(invalid());
        }
        // A damaged directory must not redirect probes into other frames.
        let mut prev = 4 * (blocks + 1);
        for i in 1..=blocks {
            let next = word(payload, 4 * i).ok_or_else(invalid)?;
            if next <= prev || next > len {
                return Err(invalid());
            }
            prev = next;
        }
        let range = pos..pos + len;
        if dtz {
            if prev != len {
                return Err(invalid());
            }
            let section = sections[id].as_mut().ok_or_else(invalid)?;
            if section.losses.replace(range).is_some() {
                return Err(invalid());
            }
        } else if sections[id].is_some() {
            return Err(invalid());
        } else {
            let n = slots / (4 * ROW) / 4;
            let rows = zstd::bulk::decompress(&payload[prev..], n)?;
            if rows.len() != n {
                return Err(invalid());
            }
            sections[id] = Some(Section {
                rows,
                material,
                wdl: range,
                losses: None,
            });
        }
        pos += len;
    }
    if pos == end {
        return Err(invalid());
    }
    base.archive = Some(Archive {
        file: data,
        sections,
        blocks: Mutex::new(Blocks {
            decoder: zstd::bulk::Decompressor::new()?,
            slots: (0..CACHE).map(|_| (usize::MAX, Vec::new())).collect(),
        }),
    });
    Ok(base)
}

#[derive(Debug, PartialEq)]
enum Row {
    Uniform(u8),
    Mixed(usize),
}

// A 3 marks a mixed row. Its rank within the block counts preceding
// pairs of set bits, so we need no per-row pointers or prefix table.
fn row(rows: &[u8], byte: usize) -> Row {
    let index = byte / ROW;
    let code = (rows[index / 4] >> (2 * (index % 4))) & 3;
    if code != 3 {
        return Row::Uniform(code);
    }
    let base = byte / WDL_FRAME * WDL_FRAME;
    let word = index / 32 * 8;
    let start = base / (4 * ROW);
    let mixed = |x: u64| (x & (x >> 1) & 0x5555_5555_5555_5555).count_ones();
    let prev: u32 = rows[start..word]
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&b| mixed(u64::from_le_bytes(b)))
        .sum();
    let mask = (1u64 << (2 * (index % 32))) - 1;
    let tail = u64::from_le_bytes(rows[word..word + 8].try_into().unwrap());
    let rank = prev + mixed(tail & mask);
    Row::Mixed(base + rank as usize * ROW + byte % ROW)
}

impl Archive {
    pub(crate) fn save(&self, path: &Path) -> io::Result<()> {
        let mut output = File::create_new(path)?;
        output.set_len(self.file.len() as u64)?;
        output.write_all(&self.file)
    }

    pub(crate) fn classes(&self) -> impl Iterator<Item = Material> + '_ {
        self.sections.iter().flatten().map(|s| s.material)
    }

    pub(crate) fn visit(&self, mut visit: impl FnMut(&str, &[u8], Option<&[u8]>)) {
        for s in self.sections.iter().flatten() {
            visit(
                &s.material.name(),
                &self.file[s.wdl.clone()],
                s.losses.clone().map(|r| &self.file[r]),
            );
        }
    }

    fn locate(&self, board: &Board, turn: Color) -> Option<(&Section, usize)> {
        let (mat, p, kings, side) = coordinates(board, turn);
        let section = self.sections.get(mat.id())?.as_ref()?;
        Some((section, mat.layout().index(p, kings, side)))
    }

    pub(crate) fn wdl(&self, board: &Board, turn: Color) -> Option<Wdl> {
        let (s, i) = self.locate(board, turn)?;
        let code = match row(&s.rows, i / 4) {
            Row::Uniform(value) => value,
            Row::Mixed(offset) => (self.byte(&s.wdl, offset, WDL_FRAME)? >> (2 * (i % 4))) & 3,
        };
        match code {
            0 => Some(Wdl::Draw),
            1 => Some(Wdl::Win),
            2 => Some(Wdl::Loss),
            _ => None,
        }
    }

    pub(crate) fn has_dtz(&self, board: &Board, turn: Color) -> bool {
        self.locate(board, turn)
            .is_some_and(|(s, _)| s.losses.is_some())
    }

    pub(crate) fn loss_plies(&self, board: &Board, turn: Color) -> Option<u8> {
        let (s, i) = self.locate(board, turn)?;
        self.byte(s.losses.as_ref()?, i, FRAME)
            .filter(|&d| d <= 100)
    }

    fn byte(&self, range: &Range<usize>, index: usize, width: usize) -> Option<u8> {
        let bytes = &self.file[range.clone()];
        let block = index / width;
        let start = word(bytes, 4 * block)?;
        let tag = range.start + start;
        let slot = tag.wrapping_mul(0x9E3779B1) >> (32 - CACHE.ilog2()) & (CACHE - 1);
        let mut lock = self.blocks.lock().unwrap();
        let Blocks { decoder, slots } = &mut *lock;
        let (last, buf) = &mut slots[slot];
        if *last != tag {
            let end = word(bytes, 4 * block + 4)?;
            *last = usize::MAX;
            buf.clear();
            buf.reserve_exact(width);
            let decoded = decoder
                .decompress_to_buffer(bytes.get(start..end)?, &mut *buf)
                .ok()?;
            if decoded > width
                || (width == FRAME && decoded != width)
                || !decoded.is_multiple_of(ROW)
            {
                return None;
            }
            *last = tag;
        }
        buf.get(index % width).copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixed_row_ranks_restart_in_each_frame() {
        let mut rows = vec![0u8; WDL_FRAME / ROW / 4 * 3];
        for i in 0..rows.len() * 4 {
            let code = if i % 5 < 2 { 3 } else { (i % 3) as u8 };
            rows[i / 4] |= code << (2 * (i % 4));
        }
        let mut next = 0;
        for i in 0..rows.len() * 4 {
            let pos = i * ROW;
            if pos.is_multiple_of(WDL_FRAME) {
                next = pos;
            }
            for byte in [0, ROW - 1] {
                let expected = if i % 5 < 2 {
                    Row::Mixed(next + byte)
                } else {
                    Row::Uniform((i % 3) as u8)
                };
                assert_eq!(row(&rows, pos + byte), expected);
            }
            if i % 5 < 2 {
                next += ROW;
            }
        }
    }
}
